"""Make per-document budget labels from cached training pairs and train BudgetPredictor.

Label for a pair (query q, positive doc d+): budget b is *sufficient* if truncating d+ to its
first b Meta Tokens keeps the rank d+ has with all 64 tokens, against competitors at full 64
tokens: q's own hard negative + a fixed pool of --pool other training positives of the same
subset. Scores are MaxSim, so they only grow with b and the labels are monotone. Pairs ranked
below top-5 even with 64 tokens are dropped (their budget does not change nDCG@5).

Usage:
    PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=4 .venv/bin/python scripts/budget/train_predictor.py \
        <emb_cache_dir (with train/shard_*.pt)> <out_dir> [--targets bank --bank-needs <pt>] [--features]
--targets bank trains on the soft multi-query targets of bank_needs.py instead of the one-query
labels; --features adds the pooled image-token states of cache_doc_features.py as input.
Writes <out_dir>/predictor.pt, labels.pt and label_stats.json / train_log.json.
"""

import argparse
import glob
import json
import os
import re

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from colpali_engine.models.budget_predictor import PRED_BUDGETS, BudgetPredictor, visual_extra
from colpali_engine.utils.offline_eval import BUDGETS, prefix_scores

TOP_K = 5


def load_shards(cache_dir):
    paths = sorted(glob.glob(os.path.join(cache_dir, "train", "shard_*.pt")),
                   key=lambda p: int(re.search(r"shard_(\d+)", p).group(1)))
    assert paths, f"no shards in {cache_dir}/train"
    shards = [torch.load(p) for p in paths]
    out = {k: sum((s[k] for s in shards), []) for k in ("subset", "row", "held_out")}
    for k in ("q_emb", "pos_emb", "neg_emb"):
        out[k] = torch.cat([s[k] for s in shards])
    return out


@torch.no_grad()
def paired_prefix_scores(q, d, device, chunk=512):
    """S_b(q_i, d_i) for row-aligned pairs -> [N, len(BUDGETS)] (fp32, same arithmetic as prefix_scores)."""
    idx = torch.tensor([b - 1 for b in BUDGETS], device=device)
    out = []
    for i in range(0, q.size(0), chunk):
        sim = torch.einsum("nid,njd->nij", q[i : i + chunk].to(device, torch.float32),
                           d[i : i + chunk].to(device, torch.float32))
        out.append(sim.cummax(dim=2).values.index_select(2, idx).sum(dim=1).cpu())
    return torch.cat(out)


@torch.no_grad()
def make_labels(data, pool_size, seed, device):
    n = len(data["subset"])
    subset = np.array(data["subset"])
    held = np.array(data["held_out"])
    s_pos = paired_prefix_scores(data["q_emb"], data["pos_emb"], device)  # [N, 5]
    s_neg = paired_prefix_scores(data["q_emb"], data["neg_emb"], device)[:, -1]  # [N] at 64
    y = torch.zeros(n, len(PRED_BUDGETS))
    rank64 = torch.zeros(n, dtype=torch.long)
    rng = np.random.default_rng(seed)
    for s in sorted(set(subset)):
        idx = np.where(subset == s)[0]
        pool = rng.choice(idx[~held[idx]], size=min(pool_size, int((~held[idx]).sum())), replace=False)
        comp = prefix_scores(data["q_emb"][idx], data["pos_emb"][pool], budgets=(64,), device=device)[0]
        comp[torch.from_numpy(idx[:, None] == pool[None, :])] = float("-inf")  # not its own positive
        comp = torch.cat([comp, s_neg[idx, None]], dim=1)  # + own hard negative
        r64 = 1 + (comp > s_pos[idx, -1:]).sum(dim=1)
        rank64[idx] = r64
        for k in range(len(PRED_BUDGETS)):
            rb = 1 + (comp > s_pos[idx, k : k + 1]).sum(dim=1)
            y[idx, k] = (rb == r64).float()
    keep = rank64 <= TOP_K
    return y, keep, rank64


def label_stats(y, keep, rank64, mask):
    m = torch.from_numpy(mask)
    kept = keep & m
    yk = y[kept]
    first = torch.where(yk.bool().any(1), yk.argmax(1), torch.full((yk.size(0),), len(PRED_BUDGETS)))
    return {
        "pairs": int(m.sum()),
        "kept_top5_at_64": int(kept.sum()),
        "rank1_at_64": float((rank64[m] == 1).float().mean()),
        "sufficient_rate": {str(b): float(yk[:, k].mean()) for k, b in enumerate(PRED_BUDGETS)},
        "min_budget_hist": {str(b): float((first == k).float().mean()) for k, b in enumerate(BUDGETS)},
    }


def auc_per_budget(probs, y):
    out = {}
    for k, b in enumerate(PRED_BUDGETS):
        t = y[:, k].numpy()
        out[str(b)] = float(roc_auc_score(t, probs[:, k].numpy())) if 0 < t.mean() < 1 else None
    return out


def load_train_features(cache_dir):
    paths = sorted(glob.glob(os.path.join(cache_dir, "train_feats", "shard_*.pt")),
                   key=lambda p: int(re.search(r"shard_(\d+)", p).group(1)))
    assert paths, f"no train_feats shards in {cache_dir} (run cache_doc_features.py)"
    parts = [torch.load(p) for p in paths]
    return visual_extra(torch.cat([x["feats"] for x in parts]), torch.cat([x["n_img"] for x in parts]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--targets", choices=("single", "bank"), default="single",
                    help="single: one-query labels; bank: soft labels from bank_needs.py")
    ap.add_argument("--bank-needs", default=None, help="bank_needs_train.pt (for --targets bank)")
    ap.add_argument("--features", action="store_true", help="also feed pooled image-token states")
    ap.add_argument("--pool", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=5)
    args = ap.parse_args()
    device = "cuda"
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)

    data = load_shards(args.cache_dir)
    y, keep, rank64 = make_labels(data, args.pool, args.seed, device)
    held = np.array(data["held_out"])
    subset = np.array(data["subset"])
    stats = {"all_train": label_stats(y, keep, rank64, ~held), "held_out": label_stats(y, keep, rank64, held)}
    for s in sorted(set(subset)):
        stats[f"train_{s}"] = label_stats(y, keep, rank64, (subset == s) & ~held)
    print(json.dumps(stats, indent=1), flush=True)
    torch.save({"y": y, "keep": keep, "rank64": rank64, "subset": data["subset"], "row": data["row"],
                "held_out": data["held_out"]}, os.path.join(args.out_dir, "labels.pt"))
    with open(os.path.join(args.out_dir, "label_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    if args.targets == "bank":
        targets = torch.load(args.bank_needs)["suff"].float()
        usable = np.ones(len(held), dtype=bool)  # every doc has bank-based targets
    else:
        targets = y
        usable = keep.numpy()
    extra = load_train_features(args.cache_dir) if args.features else None

    # train / val split over usable training docs; held-out rows are only evaluated
    perm = np.random.default_rng(args.seed).permutation(np.where(usable & ~held)[0])
    n_val = len(perm) // 10
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    # AUC is always measured against the single-query labels (kept pairs), so variants compare
    val_eval = val_idx[keep.numpy()[val_idx]]
    ho_idx = np.where(keep.numpy() & held)[0]
    X = data["pos_emb"]
    model = BudgetPredictor(dim=X.size(-1), num_tokens=X.size(1), extra_dim=extra.size(1) if extra is not None else 0).to(device)
    with torch.no_grad():
        model.center.copy_(X[tr_idx].float().mean(dim=(0, 1)).to(device))
    X_tr, T_tr = X[tr_idx].to(device), targets[tr_idx].to(device)
    E_tr = extra[tr_idx].to(device) if extra is not None else None
    sub = lambda idx: extra[idx] if extra is not None else None  # noqa: E731
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    lossf = torch.nn.BCEWithLogitsLoss()
    best, best_state, bad, log = float("inf"), None, 0, []
    for ep in range(args.epochs):
        model.train()
        order = torch.randperm(len(tr_idx), device=device)
        tot = 0.0
        for i in range(0, len(order), args.batch_size):
            b = order[i : i + args.batch_size]
            loss = lossf(model(X_tr[b], E_tr[b] if E_tr is not None else None), T_tr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        model.eval()
        pv = model.sufficiency(X[val_idx], sub(val_idx))
        with torch.no_grad():
            vloss = torch.nn.functional.binary_cross_entropy(pv.clamp(1e-6, 1 - 1e-6), targets[val_idx]).item()
        pe = model.sufficiency(X[val_eval], sub(val_eval))
        rec = {"epoch": ep, "train_loss": tot / len(tr_idx), "val_loss": vloss, "val_auc_single": auc_per_budget(pe, y[val_eval])}
        log.append(rec)
        print(json.dumps(rec), flush=True)
        if vloss < best - 1e-4:
            best, bad = vloss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    final = {"targets": args.targets, "features": args.features,
             "val_auc_single": auc_per_budget(model.sufficiency(X[val_eval], sub(val_eval)), y[val_eval]),
             "held_out_auc_single": auc_per_budget(model.sufficiency(X[ho_idx], sub(ho_idx)), y[ho_idx]) if len(ho_idx) else None,
             "n_train": len(tr_idx), "n_val": len(val_idx), "n_held_out": len(ho_idx)}
    print("final", json.dumps(final), flush=True)
    torch.save({"state_dict": best_state, "config": model.config, "final": final, "label_stats": stats},
               os.path.join(args.out_dir, "predictor.pt"))
    with open(os.path.join(args.out_dir, "train_log.json"), "w") as f:
        json.dump({"epochs": log, "final": final}, f, indent=2)


if __name__ == "__main__":
    main()
