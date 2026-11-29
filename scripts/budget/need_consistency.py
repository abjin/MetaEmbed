"""Is the token budget a document needs a property of the document, or of the query?

Uses only the real test queries of ViDoRe sets whose relevant docs have several queries.
need(q, d) = smallest b in {1,4,8,16,64} at which d (truncated to b tokens, all other docs at 64)
keeps the rank it has at 64 tokens for query q; pairs ranked outside the top-5 at 64 are dropped
(same rule as the oracle in eval_adaptive.py).

1) Agreement across queries of the same doc (docs with >= 2 kept queries):
   - icc_b: share of the variance of [need <= b] explained by the doc (one-way ANOVA ICC)
   - loo_auc_b: AUC of predicting [need(q, d) <= b] from the mean of [need(q', d) <= b] over the
     doc's other queries q' (within one dataset, so dataset-level differences do not help)
2) Split-half retrieval: queries are split at random into A and B. Docs with a kept query in both
   halves ("covered" docs) get a budget, every other doc keeps 1 token. nDCG@5 on the B queries that
   have a covered relevant doc, for covered-doc budgets set by
     a_to_b    max need over the doc's A queries   (doc-level knowledge from *other* real queries)
     shuffled  the a_to_b budgets permuted among covered docs (same histogram)
     b_oracle  max need over the doc's B queries   (ceiling: the evaluated queries themselves)
     fixed1 ... fixed64  every covered doc at the same budget
   (a_to_b - shuffled) / (b_oracle - shuffled) is the share of the oracle gain that survives when
   the budget must be chosen without seeing the evaluated queries.

Usage:
    PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=5 .venv/bin/python scripts/budget/need_consistency.py \
        <emb_cache_dir> <out_dir> [--splits 20]
"""

import argparse
import collections
import glob
import json
import os

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from colpali_engine.utils.offline_eval import BUDGETS, assigned_scores, prefix_scores, retrieval_metrics

TOP_K = 5


def pair_needs(S, query_ids, passage_ids, qrels):
    """-> list of (query index, doc index, need index into BUDGETS) for relevant pairs in the top-5 at 64."""
    pid2idx = {p: i for i, p in enumerate(passage_ids)}
    full = S[-1]
    out = []
    for qi, qid in enumerate(query_ids):
        row = full[qi]
        for pid, rel in qrels.get(qid, {}).items():
            if rel <= 0 or pid not in pid2idx:
                continue
            d = pid2idx[pid]
            r64 = 1 + int((row > row[d]).sum())
            if r64 > TOP_K:
                continue
            need = len(BUDGETS) - 1
            for k in range(len(BUDGETS) - 1):
                s = S[k, qi, d]
                if 1 + int((row > s).sum()) - int(row[d] > s) == r64:  # the doc is not its own competitor
                    need = k
                    break
            out.append((qi, d, need))
    return out


def icc(groups):
    """One-way ANOVA ICC(1) for a list of 1-D arrays (one per doc)."""
    groups = [g for g in groups if len(g) >= 2]
    n, N = len(groups), sum(len(g) for g in groups)
    if n < 2:
        return float("nan")
    grand = np.concatenate(groups).mean()
    msb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups) / (n - 1)
    msw = sum(((g - g.mean()) ** 2).sum() for g in groups) / (N - n)
    k0 = (N - sum(len(g) ** 2 for g in groups) / N) / (n - 1)
    den = msb + (k0 - 1) * msw
    return float((msb - msw) / den) if den > 0 else float("nan")


def agreement(pairs):
    by_doc = collections.defaultdict(list)
    for _, d, need in pairs:
        by_doc[d].append(need)
    multi = {d: np.array(v) for d, v in by_doc.items() if len(v) >= 2}
    res = {"docs_multi": len(multi), "pairs_multi": int(sum(len(v) for v in multi.values()))}
    for k, b in enumerate(BUDGETS[:-1]):
        ok = {d: (v <= k).astype(float) for d, v in multi.items()}
        res[f"suff_rate_{b}"] = float(np.concatenate(list(ok.values())).mean()) if ok else float("nan")
        res[f"icc_{b}"] = icc(list(ok.values()))
        y, p = [], []
        for v in ok.values():
            for i in range(len(v)):
                y.append(v[i])
                p.append((v.sum() - v[i]) / (len(v) - 1))
        res[f"loo_auc_{b}"] = float(roc_auc_score(y, p)) if len(set(y)) == 2 else float("nan")
    return res


def split_half(S, data, pairs, splits, perms=5):
    nq, nd = len(data["query_ids"]), S.size(2)
    acc = collections.defaultdict(list)
    for seed in range(splits):
        rng = np.random.default_rng(seed)
        in_a = rng.random(nq) < 0.5
        need_a, need_b = {}, {}
        for qi, d, need in pairs:
            tgt = need_a if in_a[qi] else need_b
            tgt[d] = max(tgt.get(d, 0), need)
        covered = sorted(set(need_a) & set(need_b))
        if len(covered) < 5:
            continue
        cov = set(covered)
        pid2idx = {p: i for i, p in enumerate(data["passage_ids"])}
        rows = [qi for qi, qid in enumerate(data["query_ids"]) if not in_a[qi]
                and any(r > 0 and pid2idx.get(pid) in cov for pid, r in data["qrels"].get(qid, {}).items())]
        if not rows:
            continue
        qids = [data["query_ids"][i] for i in rows]
        qrels = {q: data["qrels"][q] for q in qids}
        Sb = S[:, rows]

        def ndcg(cov_budget_idx):
            idx = torch.zeros(nd, dtype=torch.long)  # every other doc: 1 token
            idx[covered] = torch.as_tensor(cov_budget_idx, dtype=torch.long)
            return retrieval_metrics(assigned_scores(Sb, idx), qids, data["passage_ids"], qrels)["ndcg_at_5"]

        a = np.array([need_a[d] for d in covered])
        b = np.array([need_b[d] for d in covered])
        acc["a_to_b"].append(ndcg(a))
        acc["shuffled"].append(float(np.mean([ndcg(rng.permutation(a)) for _ in range(perms)])))
        acc["b_oracle"].append(ndcg(b))
        for k, bud in enumerate(BUDGETS):
            acc[f"fixed{bud}"].append(ndcg(np.full_like(a, k)))
        acc["tok_a"].append(float(np.array(BUDGETS)[a].mean()))
        acc["tok_b"].append(float(np.array(BUDGETS)[b].mean()))
        acc["n_covered"].append(len(covered))
        acc["n_queries_b"].append(len(rows))
        acc["same_need"].append(float((a == b).mean()))
    return {k: float(np.mean(v)) for k, v in acc.items()} | {"splits_used": len(acc["a_to_b"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--min-multi-docs", type=int, default=20)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    out = {}
    for path in sorted(glob.glob(os.path.join(args.cache_dir, "vidore", "*.pt"))):
        data = torch.load(path)
        S = prefix_scores(data["q_emb"], data["p_emb"], device="cuda")
        pairs = pair_needs(S, data["query_ids"], data["passage_ids"], data["qrels"])
        res = {"group": data["group"], "pairs_kept": len(pairs)} | agreement(pairs)
        if res["docs_multi"] >= args.min_multi_docs:
            res["split_half"] = split_half(S, data, pairs, args.splits)
        out[data["name"]] = res
        print(data["name"], json.dumps(res), flush=True)
    with open(os.path.join(args.out_dir, "need_consistency.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
