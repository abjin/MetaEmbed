"""Evaluate per-document token budgets on cached ViDoRe embeddings.

For each model (cached embeddings + trained BudgetPredictor) and each ViDoRe set:
  fixed      every doc keeps b tokens, b in {1,4,8,16,64}
  uniform    each doc draws b uniformly (fixed seed 0; same draw as the mrl_16_mixed eval)
  predictor  each doc keeps the smallest b whose sufficiency >= tau (sweep tau); sufficiency comes
             from a trained predictor or from bank_needs.py (training-free, pseudo-queries)
  matched    the predictor's budgets shuffled across docs (same budget histogram), mean of
             --seeds shuffles: isolates the value of choosing *which* docs get more tokens
  oracle     approximate reference that uses the test qrels: each relevant doc gets the
             smallest b that keeps its rank for its queries (others at 64), other docs get 1
Queries always keep 16 tokens. Writes <out>/adaptive_results.json and adaptive_summary.csv.

Usage:
    PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=4 .venv/bin/python scripts/budget/eval_adaptive.py <out_dir> \
        --model w0.2=<emb_cache_dir>:<predictor.pt>[:<eval_checkpoints dir for sanity check>] \
        --model w0=...
"""

import argparse
import csv
import glob
import json
import os

import numpy as np
import torch

from sklearn.metrics import roc_auc_score

from colpali_engine.models.budget_predictor import PRED_BUDGETS, BudgetPredictor, choose_budgets, visual_extra
from colpali_engine.utils.offline_eval import (
    BUDGETS,
    assigned_scores,
    budget_index,
    prefix_scores,
    retrieval_metrics,
)

TOP_K = 5
METRICS = ("ndcg_at_5", "recall_at_1", "recall_at_5")
DEFAULT_TAUS = sorted(set(np.round(np.linspace(0, 1, 21), 4).tolist() + (1 - np.logspace(-4, -1.3, 10)).round(5).tolist() + [1.01]))


def load_predictor(path, device):
    ck = torch.load(path, map_location="cpu")
    model = BudgetPredictor(**ck["config"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval()


def oracle_budgets(S, query_ids, passage_ids, qrels):
    """Per doc: smallest budget that keeps its rank (vs all other docs at 64) for every query it is
    relevant to (only queries where it is in the top-5 at 64 matter); docs with no relevant query: 1."""
    pid2idx = {p: i for i, p in enumerate(passage_ids)}
    need = torch.zeros(S.size(2), dtype=torch.long)  # index into BUDGETS
    full = S[-1]
    for qi, qid in enumerate(query_ids):
        for pid, rel in qrels.get(qid, {}).items():
            if rel <= 0 or pid not in pid2idx:
                continue
            d = pid2idx[pid]
            others = torch.cat([full[qi, :d], full[qi, d + 1 :]])
            r64 = 1 + (others > full[qi, d]).sum()
            if r64 > TOP_K:
                continue
            k_ok = len(BUDGETS) - 1
            for k in range(len(BUDGETS) - 1):
                if 1 + (others > S[k, qi, d]).sum() == r64:
                    k_ok = k
                    break
            need[d] = max(need[d], k_ok)
    return torch.tensor(BUDGETS)[need]


def evaluate(S, doc_budgets, data):
    m = retrieval_metrics(assigned_scores(S, budget_index(doc_budgets)), data["query_ids"], data["passage_ids"], data["qrels"])
    return {k: m[k] for k in METRICS} | {"avg_tokens": float(doc_budgets.float().mean())}


def relevant_mask(data):
    pid2idx = {p: i for i, p in enumerate(data["passage_ids"])}
    rel = torch.zeros(len(pid2idx), dtype=torch.bool)
    for m in data["qrels"].values():
        for pid, r in m.items():
            if r > 0 and pid in pid2idx:
                rel[pid2idx[pid]] = True
    return rel


def doc_probs(source, pred, data, cache_dir, device):
    """[Np, 4] sufficiency probabilities for one ViDoRe corpus, from a trained predictor or from
    precomputed bank-based needs (bank_needs.py)."""
    if pred is None:
        suff = torch.load(os.path.join(source, "bank_needs_vidore", f"{data['name']}.pt"))["suff"].float()
        return suff.cummax(dim=1).values
    extra = None
    if pred.config.get("extra_dim", 0):
        f = torch.load(os.path.join(cache_dir, "vidore_feats", f"{data['name']}.pt"))
        extra = visual_extra(f["feats"], f["n_img"])
    return pred.sufficiency(data["p_emb"], extra)


def run_model(tag, cache_dir, source, ref_dir, taus, seeds, device):
    """source: a predictor.pt, or a directory with bank_needs_vidore/ (training-free selector)."""
    pred = load_predictor(source, device) if source.endswith(".pt") else None
    auc_probs, auc_need = [], []
    ref = {}
    if ref_dir:
        for v in ("v1", "v2"):
            p = os.path.join(ref_dir, f"vidore_{v}_dist.json")
            if os.path.exists(p):
                ref.update(json.load(open(p)))
    out = {}
    for path in sorted(glob.glob(os.path.join(cache_dir, "vidore", "*.pt"))):
        data = torch.load(path)
        name, n_docs = data["name"], data["p_emb"].size(0)
        S = prefix_scores(data["q_emb"], data["p_emb"], device=device)
        probs = doc_probs(source, pred, data, cache_dir, device)
        res = {"group": data["group"], "n_docs": n_docs, "n_queries": len(data["query_ids"]),
               "pred_prob_mean": {str(b): float(probs[:, k].mean()) for k, b in enumerate(PRED_BUDGETS)}}
        res["fixed"] = {str(b): evaluate(S, torch.full((n_docs,), b), data) for b in BUDGETS}
        gen = torch.Generator().manual_seed(0)  # same draw as vidore_evaluator_beir.mixed_budget_passages
        uni = torch.tensor(BUDGETS)[torch.randint(len(BUDGETS), (n_docs,), generator=gen)]
        res["uniform"] = evaluate(S, uni, data)
        if name in ref:  # sanity check against the evaluator's own numbers
            res["ref_check"] = {
                **{str(b): [res["fixed"][str(b)]["ndcg_at_5"], ref[name].get(f"mrl_16_{b}_ndcg_at_5")] for b in BUDGETS},
                "uniform": [res["uniform"]["ndcg_at_5"], ref[name].get("mrl_16_mixed_ndcg_at_5")],
            }
        res["predictor"], res["matched"] = [], []
        for tau in taus:
            bud = choose_budgets(probs, tau)
            r = evaluate(S, bud, data) | {"tau": tau, "hist": {str(b): float((bud == b).float().mean()) for b in BUDGETS}}
            res["predictor"].append(r)
            shuffled = [evaluate(S, bud[torch.randperm(n_docs, generator=torch.Generator().manual_seed(s))], data)
                        for s in range(seeds)]
            res["matched"].append({k: float(np.mean([x[k] for x in shuffled])) for k in shuffled[0]} | {"tau": tau})
        orc = oracle_budgets(S, data["query_ids"], data["passage_ids"], data["qrels"])
        res["oracle"] = evaluate(S, orc, data) | {"hist": {str(b): float((orc == b).float().mean()) for b in BUDGETS}}
        rel = relevant_mask(data)
        auc_probs.append(probs[rel])
        auc_need.append(orc[rel])
        out[name] = res
        chk = res.get("ref_check", {})
        print(f"[{tag}] {name}: fixed64 {res['fixed']['64']['ndcg_at_5']:.4f} uniform {res['uniform']['ndcg_at_5']:.4f} "
              f"oracle {res['oracle']['ndcg_at_5']:.4f}@{res['oracle']['avg_tokens']:.1f}tok "
              f"| ref {json.dumps(chk)}", flush=True)
    # how well the per-doc probabilities rank docs by their oracle need, pooled over all test docs
    # that have relevant queries (label: oracle need <= b)
    P, N = torch.cat(auc_probs), torch.cat(auc_need)
    auc = {str(b): float(roc_auc_score((N <= b).numpy(), P[:, k].numpy())) for k, b in enumerate(PRED_BUDGETS)}
    print(f"[{tag}] AUC vs oracle need on relevant test docs: {auc}", flush=True)
    return out, auc


def macro(results, group, getter):
    vals = [getter(r) for r in results.values() if r["group"] == group]
    return float(np.mean(vals)) if vals else float("nan")


def summarize(all_results, taus):
    rows = []
    for tag, res in all_results.items():
        for g in ("v1", "v2"):
            for b in BUDGETS:
                rows.append([tag, g, "fixed", b, macro(res, g, lambda r: r["fixed"][str(b)]["avg_tokens"]),
                             macro(res, g, lambda r: r["fixed"][str(b)]["ndcg_at_5"])])
            rows.append([tag, g, "uniform", "", macro(res, g, lambda r: r["uniform"]["avg_tokens"]),
                         macro(res, g, lambda r: r["uniform"]["ndcg_at_5"])])
            rows.append([tag, g, "oracle", "", macro(res, g, lambda r: r["oracle"]["avg_tokens"]),
                         macro(res, g, lambda r: r["oracle"]["ndcg_at_5"])])
            for i, tau in enumerate(taus):
                for strat in ("predictor", "matched"):
                    rows.append([tag, g, strat, tau, macro(res, g, lambda r: r[strat][i]["avg_tokens"]),
                                 macro(res, g, lambda r: r[strat][i]["ndcg_at_5"])])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--model", action="append", required=True,
                    help="tag=<emb_cache_dir>:<predictor.pt | bank-needs dir>[:<eval_checkpoints dir>]")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    device = "cuda"
    os.makedirs(args.out_dir, exist_ok=True)
    taus = DEFAULT_TAUS
    all_results, aucs = {}, {}
    for spec in args.model:
        tag, rest = spec.split("=", 1)
        parts = rest.split(":")
        all_results[tag], aucs[tag] = run_model(tag, parts[0], parts[1], parts[2] if len(parts) > 2 else None,
                                                taus, args.seeds, device)
    with open(os.path.join(args.out_dir, "adaptive_results.json"), "w") as f:
        json.dump({"taus": taus, "results": all_results, "auc_vs_oracle": aucs}, f, indent=1)
    rows = summarize(all_results, taus)
    with open(os.path.join(args.out_dir, "adaptive_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "group", "strategy", "param", "avg_tokens", "ndcg_at_5"])
        w.writerows(rows)
    for r in rows:
        if r[2] in ("fixed", "uniform", "oracle"):
            print(f"{r[0]:6s} {r[1]} {r[2]:9s} {str(r[3]):>5s} tok {r[4]:6.2f} nDCG@5 {r[5]:.4f}")


if __name__ == "__main__":
    main()
