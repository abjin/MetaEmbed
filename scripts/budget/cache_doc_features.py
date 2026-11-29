"""Cache extra inputs for the budget experiments (run after cache_embeddings.py).

  --vidore         pooled image-token hidden states of every ViDoRe corpus doc
                   -> <out>/vidore_feats/<name>.pt   {feats [N, 4, H], n_img [N]}
  --train-shards   the same for the positive docs of the training sample (same items and
                   shards as cache_embeddings.py) -> <out>/train_feats/shard_<k>.pt
  --bank N         a bank of N training queries (N/2 per subset), disjoint from the training
                   sample, used as pseudo-queries -> <out>/bank.pt {q_emb, subset, row}

feats = (last-layer mean, last-layer max, middle-layer mean, middle-layer max) over image tokens.
The Meta Token embeddings computed in the same pass are compared with the cached ones as a check.

Usage: same environment as cache_embeddings.py, e.g.
    ... scripts/budget/cache_doc_features.py <config> <checkpoint> <emb_cache_dir> --vidore --bank 4000
"""

import argparse
import glob
import os
import sys

import numpy as np
import torch
from datasets import load_dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cache_embeddings import HELD_OUT, SUBSETS, training_sample  # noqa: E402

from colpali_engine.utils.offline_eval import (  # noqa: E402
    VisualFeatureCapture,
    encode_passages,
    encode_queries,
    load_checkpoint_app,
    make_evaluator,
)


def check_same(new, cached_path, key, label):
    if os.path.exists(cached_path):
        old = torch.load(cached_path)[key]
        diff = (new.float() - old.float()).abs().max().item()
        print(f"  check {label}: max |meta emb - cached| = {diff:.2e}", flush=True)


def features_vidore(app, ev, out_dir):
    os.makedirs(os.path.join(out_dir, "vidore_feats"), exist_ok=True)
    loaders = dict(app.config.eval_dataset_loader or {})
    loaders.update(app.config.eval_dataset_loader_v2 or {})
    for name, load in loaders.items():
        path = os.path.join(out_dir, "vidore_feats", f"{name}.pt")
        if os.path.exists(path):
            continue
        corpus = load()["corpus"]
        with VisualFeatureCapture(app.model) as cap:
            p_emb = encode_passages(ev, corpus, app.config.vidore_eval_batch_size)
        feats, n_img = cap.result()
        assert feats.size(0) == p_emb.size(0), (feats.shape, p_emb.shape)
        check_same(p_emb, os.path.join(out_dir, "vidore", f"{name}.pt"), "p_emb", name)
        torch.save({"feats": feats, "n_img": n_img}, path)
        print(f"features {name}: {tuple(feats.shape)}", flush=True)


def features_train(app, ev, out_dir, shard, num_shards, per_subset, seed, batch_size):
    path = os.path.join(out_dir, "train_feats", f"shard_{shard}.pt")
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    items, tables = training_sample(per_subset, seed)
    lo, hi = shard * len(items) // num_shards, (shard + 1) * len(items) // num_shards
    part = items[lo:hi]
    feats, counts, embs = [], [], []
    for s in SUBSETS:
        rows = [r for (ss, r, _) in part if ss == s]
        if not rows:
            continue
        sub = tables[s].select(rows).select_columns(["pos_image"]).rename_column("pos_image", ev.passage_column)
        with VisualFeatureCapture(app.model) as cap:
            embs.append(encode_passages(ev, sub, batch_size))
        f, n = cap.result()
        feats.append(f)
        counts.append(n)
    p_emb = torch.cat(embs)
    check_same(p_emb, os.path.join(out_dir, "train", f"shard_{shard}.pt"), "pos_emb", f"train shard {shard}")
    torch.save({"feats": torch.cat(feats), "n_img": torch.cat(counts)}, path)
    print(f"train features shard {shard}: {p_emb.size(0)} docs", flush=True)


def bank(app, ev, out_dir, n, per_subset, seed):
    path = os.path.join(out_dir, "bank.pt")
    if os.path.exists(path):
        return
    data_dir = os.environ.get("DATA_DIR", "./data_dir/")
    q_embs, subs, rows_all = [], [], []
    for i, s in enumerate(SUBSETS):
        ds = load_dataset(data_dir + "MoCa_train_with_image", s, split="original")
        n_train = len(ds) - HELD_OUT
        used = set(np.random.default_rng(seed).choice(n_train, size=per_subset, replace=False).tolist())
        free = np.array([r for r in range(n_train) if r not in used])
        rows = sorted(np.random.default_rng(seed + 1 + i).choice(free, size=n // len(SUBSETS), replace=False).tolist())
        q = ds.select(rows).select_columns(["qry"]).rename_column("qry", ev.query_column)
        q_embs.append(encode_queries(ev, q, 64))
        subs += [s] * len(rows)
        rows_all += rows
    torch.save({"q_emb": torch.cat(q_embs), "subset": subs, "row": rows_all}, path)
    print(f"bank: {len(rows_all)} queries", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("checkpoint")
    ap.add_argument("out_dir", help="the emb_cache dir of this checkpoint")
    ap.add_argument("--vidore", action="store_true")
    ap.add_argument("--train-shards", default="")
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--per-subset", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-batch-size", type=int, default=16)
    ap.add_argument("--bank", type=int, default=0)
    args = ap.parse_args()

    app = load_checkpoint_app(args.config, args.checkpoint)
    ev = make_evaluator(app)
    if args.bank:
        bank(app, ev, args.out_dir, args.bank, args.per_subset, args.seed)
    if args.vidore:
        features_vidore(app, ev, args.out_dir)
    for k in [int(x) for x in args.train_shards.split(",") if x]:
        features_train(app, ev, args.out_dir, k, args.num_shards, args.per_subset, args.seed, args.train_batch_size)


if __name__ == "__main__":
    main()
