"""Per-document budget needs estimated with a bank of pseudo-queries (training queries).

For a document d in a pool P (training: the doc + a fixed pool of 1,000 positives of its subset,
like the single-query labels; ViDoRe: the corpus being indexed, no test queries used):
  Q_d  = bank queries that put d in the top-5 of P with all 64 tokens (its "likely queries");
         if fewer than --min-queries, the --min-queries bank queries scoring d highest
  suff_b(d) = share of q in Q_d for which d keeps its rank when truncated to b tokens
              (competitors at 64 tokens), b in {1, 4, 8, 16}
suff_b grows with b. It is a soft, multi-query version of the single-query label and is used
(a) directly as a training-free selector and (b) as a soft training target for the predictor.

Usage:
    PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=4 .venv/bin/python scripts/budget/bank_needs.py <emb_cache_dir> <out_dir>
Writes <out_dir>/bank_needs_train.pt {suff [N, 4], n_q [N], fallback [N]} (aligned with the
training shards) and <out_dir>/bank_needs_vidore/<name>.pt {suff [Np, 4], n_q, fallback}.
"""

import argparse
import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_predictor import load_shards  # noqa: E402

from colpali_engine.utils.offline_eval import BUDGETS, prefix_scores  # noqa: E402

TOP_K = 5


@torch.no_grad()
def needs_for_docs(bank_q, docs, pool_full, doc_in_pool, device, min_queries=3, doc_chunk=512):
    """bank_q [M, Lq, D]; docs [N, Lp, D]; pool_full: S_64(bank, P) [M, |P|];
    doc_in_pool[i] = column of doc i in the pool (or -1). Returns suff [N, 4], n_q [N], fallback [N]."""
    M = bank_q.size(0)
    pool_sorted = pool_full.to(device).sort(dim=1).values  # ascending, [M, |P|]
    n_pool = pool_sorted.size(1)
    suff, n_q, fallback = [], [], []
    for lo in range(0, docs.size(0), doc_chunk):
        S = prefix_scores(bank_q, docs[lo : lo + doc_chunk], device=device).to(device)  # [5, M, n]
        n = S.size(2)
        col = torch.as_tensor(doc_in_pool[lo : lo + n], device=device)

        def n_greater(v):  # number of pool docs with S_64 > v, per (query, doc): [M, n]
            return n_pool - torch.searchsorted(pool_sorted, v.contiguous(), right=True)

        s64 = S[-1]
        r64 = 1 + n_greater(s64)  # the doc itself is not counted (strict >)
        in_pool = (col >= 0).unsqueeze(0)  # [1, n]
        likely = r64 <= TOP_K  # [M, n]
        cnt = likely.sum(dim=0)
        fb = cnt < min_queries
        if fb.any():  # docs with too few likely queries: use their highest-scoring bank queries
            top = s64[:, fb].topk(min_queries, dim=0).indices
            extra = torch.zeros_like(likely[:, fb])
            extra.scatter_(0, top, True)
            likely[:, fb] = likely[:, fb] | extra
        keep = []
        for k in range(len(BUDGETS) - 1):
            sb = S[k]
            # rank at b against the pool at 64; if d is in the pool, its own full-budget score is
            # above sb whenever truncation lowered it -- do not count the doc against itself
            rb = 1 + n_greater(sb) - (in_pool & (s64 > sb)).long()
            keep.append(((rb == r64) & likely).sum(dim=0).float() / likely.sum(dim=0).float())
        suff.append(torch.stack(keep, dim=1).cpu())
        n_q.append(likely.sum(dim=0).cpu())
        fallback.append(fb.cpu())
    return torch.cat(suff), torch.cat(n_q), torch.cat(fallback)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--pool", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = "cuda"
    os.makedirs(os.path.join(args.out_dir, "bank_needs_vidore"), exist_ok=True)
    bank_q = torch.load(os.path.join(args.cache_dir, "bank.pt"))["q_emb"]

    # ViDoRe: the pool is the corpus itself
    for path in sorted(glob.glob(os.path.join(args.cache_dir, "vidore", "*.pt"))):
        d = torch.load(path)
        p_emb = d["p_emb"]
        pool_full = prefix_scores(bank_q, p_emb, budgets=(64,), device=device)[0]
        suff, n_q, fb = needs_for_docs(bank_q, p_emb, pool_full, list(range(p_emb.size(0))), device)
        torch.save({"suff": suff, "n_q": n_q, "fallback": fb},
                   os.path.join(args.out_dir, "bank_needs_vidore", f"{d['name']}.pt"))
        print(f"{d['name']}: mean suff {suff.mean(0).tolist()}, likely queries/doc {n_q.float().mean():.1f}, "
              f"fallback {fb.float().mean():.2f}", flush=True)

    # training docs: same pool construction as the single-query labels (train_predictor.make_labels)
    data = load_shards(args.cache_dir)
    subset = np.array(data["subset"])
    held = np.array(data["held_out"])
    n = len(subset)
    suff_all = torch.zeros(n, len(BUDGETS) - 1)
    nq_all = torch.zeros(n, dtype=torch.long)
    fb_all = torch.zeros(n, dtype=torch.bool)
    rng = np.random.default_rng(args.seed)
    for s in sorted(set(subset)):
        idx = np.where(subset == s)[0]
        pool = rng.choice(idx[~held[idx]], size=min(args.pool, int((~held[idx]).sum())), replace=False)
        pool_full = prefix_scores(bank_q, data["pos_emb"][pool], budgets=(64,), device=device)[0]
        pos_in_pool = {int(g): j for j, g in enumerate(pool)}
        col = [pos_in_pool.get(int(g), -1) for g in idx]
        suff, n_q, fb = needs_for_docs(bank_q, data["pos_emb"][idx], pool_full, col, device)
        suff_all[idx], nq_all[idx], fb_all[idx] = suff, n_q, fb
        print(f"train {s}: mean suff {suff.mean(0).tolist()}, likely queries/doc {n_q.float().mean():.1f}, "
              f"fallback {fb.float().mean():.2f}", flush=True)
    torch.save({"suff": suff_all, "n_q": nq_all, "fallback": fb_all}, os.path.join(args.out_dir, "bank_needs_train.pt"))


if __name__ == "__main__":
    main()
