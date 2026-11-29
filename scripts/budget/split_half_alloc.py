"""Split-half checks of document-level budget rules on cached ViDoRe embeddings (no training).

Real test queries are split at random into A and B (20 splits). A rule looks only at the A queries
to give every corpus doc a budget; nDCG@5 is measured on the B queries. This asks whether
*document-level* knowledge (what other real queries did with a doc) can beat fixed budgets.

Per-doc evidence from the A queries is the change of an InfoNCE loss (T = 0.03, the training
temperature) when doc d alone moves to budget b, all other docs at a base allocation. It splits into
  pos   A queries for which d is relevant      (doc as the answer: does it need more tokens?)
  neg   A queries for which d is not relevant  (doc as a competitor: does it crowd out answers?)

Two-level allocations at target mean tokens T between adjacent budgets (b_lo, b_hi): n_hi docs keep
b_hi, the rest b_lo (base for the evidence: every doc at b_hi). Docs kept at b_hi are ranked by
  pos        cost of cutting on A positives (gain-per-token rule; replaces the max-need rule)
  neg        smallest competitor benefit of cutting (hubs, i.e. docs that crowd out A answers, are cut)
  hubcount   fewest A queries where the doc is a top-5 non-relevant doc (simple hub count)
  both       net A loss increase from cutting (pos + neg)
  oracle     `both` computed on the B queries themselves (in-sample ceiling, not achievable)
  random     the same number of docs at b_hi chosen at random (mean of 5 draws)
  fixed      linear interpolation of fixed b_lo and b_hi (the envelope to beat)
Multi-level: `knap` gives each doc argmin_b [A loss change (pos + neg) + lam * b], 2 rounds of
re-basing, lam swept; its curve is interpolated at the same targets and compared to the same
histogram shuffled across docs.

tatdqa only (`old_setup`): the earlier need_consistency.py setting (only docs with relevant queries
in both halves change budget, other docs 1 token, B queries with such a doc), comparing its max-need
rule (a_to_b) with `knap` restricted to positives at the same mean tokens.

Multilingual v2 sets hold translations of the same question; queries with the same relevant-doc set
are kept in the same half.

Usage:
    PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=4 .venv/bin/python scripts/budget/split_half_alloc.py \
        <emb_cache_dir> <out_json> [--splits 20]
"""

import argparse
import collections
import glob
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from need_consistency import pair_needs  # noqa: E402

from colpali_engine.utils.offline_eval import BUDGETS, assigned_scores, prefix_scores, retrieval_metrics  # noqa: E402

TEMP = 0.03
TARGETS = (2.5, 6.0, 12.0, 40.0)  # midpoints of (1,4), (4,8), (8,16), (16,64)
RANKERS = ("pos", "neg", "hubcount", "both", "oracle")
LAMS = [0.0] + np.logspace(-7, 1, 41).tolist()
SHUFFLES = 5
DEV = "cuda"
COST = torch.tensor(BUDGETS, dtype=torch.float64, device=DEV)


# ------------------------------------------------------------------------------------------------
# metrics
# ------------------------------------------------------------------------------------------------
class Qrels:
    """Dense gains for a fixed query subset: gain [Q, N] (qrels value), idcg@5 [Q]."""

    def __init__(self, data, rows):
        pid2idx = {p: i for i, p in enumerate(data["passage_ids"])}
        n = len(pid2idx)
        self.rows = rows
        self.gain = torch.zeros(len(rows), n, dtype=torch.float64)
        idcg = []
        for i, qi in enumerate(rows):
            rels = data["qrels"].get(data["query_ids"][qi], {})
            for pid, r in rels.items():
                if r > 0 and pid in pid2idx:
                    self.gain[i, pid2idx[pid]] = float(r)
            g = sorted((float(r) for r in rels.values() if r > 0), reverse=True)[:5]
            idcg.append(sum(x / math.log2(k + 2) for k, x in enumerate(g)))
        self.gain = self.gain.to(DEV)
        self.rel = self.gain > 0
        self.idcg = torch.tensor(idcg, dtype=torch.float64, device=DEV)
        self.disc = 1.0 / torch.log2(torch.arange(2, 7, device=DEV, dtype=torch.float64))

    def ndcg5(self, scores):
        """scores [Q, N] -> mean nDCG@5 (trec_eval definition: linear gain, ideal from the qrels)."""
        top = scores.topk(5, dim=1).indices
        dcg = (self.gain.gather(1, top) * self.disc).sum(1)
        return float((dcg / self.idcg).mean())


def alloc_scores(S, idx):
    """S [K, Q, N] (cuda), idx [N] budget index per doc -> [Q, N]."""
    return S[idx, :, torch.arange(S.size(2), device=S.device)].T


# ------------------------------------------------------------------------------------------------
# per-doc evidence: InfoNCE change when one doc moves to budget k, others at `base`
# ------------------------------------------------------------------------------------------------
def ce_deltas(S, base, rel):
    """S [K, Q, N] float64 cuda (queries of one half), base [N], rel [Q, N] bool (every query has
    >= 1 relevant doc). Returns pos, neg [K, N]: summed loss change over queries for which the doc is
    relevant / not relevant."""
    K, Q, N = S.shape
    ar = torch.arange(Q, device=DEV)
    m = S.amax(dim=(0, 2), keepdim=True)  # row max over every budget -> all exponents <= 0
    Ek = torch.exp((S - m) / TEMP)  # [K, Q, N]
    E = alloc_scores(Ek, base)  # [Q, N]  exp of the base scores
    Z = E.sum(1, keepdim=True)
    Zrest = Z - E
    amax = E.argmax(1)
    E2 = E.clone()
    E2[ar, amax] = 0
    Zrest[ar, amax] = E2.sum(1)  # exact where the doc dominates the row (avoid cancellation)
    Erel = E * rel
    P = Erel.sum(1, keepdim=True)
    Prest = P - Erel
    amr = Erel.argmax(1)
    E3 = Erel.clone()
    E3[ar, amr] = 0
    Prest[ar, amr] = E3.sum(1)
    dlogZ = torch.log(Zrest[None] + Ek) - torch.log(Z)[None]
    dlogP = torch.where(rel[None], torch.log(Prest[None] + Ek) - torch.log(P)[None], torch.zeros_like(Ek))
    dl = dlogZ - dlogP
    pos = (dl * rel[None]).sum(1)
    neg = (dl * (~rel)[None]).sum(1)
    return pos, neg


def hub_count(S, base, rel):
    """Number of queries for which the doc is in the top-5 without being relevant (all docs at base)."""
    sc = alloc_scores(S, base)
    top = sc.topk(5, dim=1).indices
    hit = torch.zeros_like(rel)
    hit.scatter_(1, top, True)
    return (hit & ~rel).sum(0).double()


def knapsack(S, rel, lam, start, free=None, side="both", rounds=2):
    idx = start.clone()
    for _ in range(rounds):
        pos, neg = ce_deltas(S, idx, rel)
        L = {"pos": pos, "both": pos + neg}[side]
        new = (L + (lam + 1e-12) * COST[:, None]).argmin(0)  # ties -> cheaper budget
        idx = new if free is None else torch.where(free, new, idx)
    return idx


def keep_top(score, n_hi, k_lo, k_hi, gen):
    """Docs with the highest score keep k_hi (random tie-breaks), the rest k_lo."""
    noise = torch.rand(score.numel(), generator=gen, dtype=torch.float64).to(DEV) * 1e-9
    order = torch.argsort(score + noise * (1 + score.abs()), descending=True)
    idx = torch.full((score.numel(),), k_lo, dtype=torch.long, device=DEV)
    idx[order[:n_hi]] = k_hi
    return idx


def shuffled(idx, gen, n=SHUFFLES):
    return [idx[torch.randperm(idx.numel(), generator=gen).to(DEV)] for _ in range(n)]


def interp_curve(points, targets):
    """points: list of (tokens, value) -> value at each target by linear interpolation (nan outside);
    points with the same mean tokens are averaged."""
    by_tok = collections.defaultdict(list)
    for x, y in points:
        by_tok[round(x, 6)].append(y)
    xs = sorted(by_tok)
    ys = [float(np.mean(by_tok[x])) for x in xs]
    return [float(np.interp(t, xs, ys, left=np.nan, right=np.nan)) for t in targets]


# ------------------------------------------------------------------------------------------------
def query_units(data, valid):
    """Units that must stay in the same half: translations (same relevant-doc set) on multilingual sets."""
    if "multilingual" not in data["name"]:
        return [[qi] for qi in valid]
    groups = collections.defaultdict(list)
    for qi in valid:
        rels = data["qrels"].get(data["query_ids"][qi], {})
        groups[frozenset(p for p, r in rels.items() if r > 0)].append(qi)
    return list(groups.values())


def run_split(S, data, units, seed):
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    in_a = rng.random(len(units)) < 0.5
    A = sorted(q for u, a in zip(units, in_a) if a for q in u)
    B = sorted(q for u, a in zip(units, in_a) if not a for q in u)
    qa, qb = Qrels(data, A), Qrels(data, B)
    SA, SB = S[:, A], S[:, B]
    N = S.size(2)
    out = {"n_a": len(A), "n_b": len(B)}

    out["fixed"] = [qb.ndcg5(SB[k]) for k in range(len(BUDGETS))]
    fixed_curve = list(zip(BUDGETS, out["fixed"]))

    # two-level allocations
    two = collections.defaultdict(list)
    for t in TARGETS:
        k_hi = next(k for k, b in enumerate(BUDGETS) if b > t)
        k_lo = k_hi - 1
        b_lo, b_hi = BUDGETS[k_lo], BUDGETS[k_hi]
        n_hi = int(round(N * (t - b_lo) / (b_hi - b_lo)))
        base = torch.full((N,), k_hi, dtype=torch.long, device=DEV)
        posA, negA = ce_deltas(SA, base, qa.rel)
        posB, negB = ce_deltas(SB, base, qb.rel)
        scores = {
            "pos": posA[k_lo],  # loss increase on A positives when cut: keep the largest
            "neg": negA[k_lo],  # (<= 0) competitor benefit of cutting is -neg: keep the least negative
            "hubcount": -hub_count(SA, base, qa.rel),
            "both": posA[k_lo] + negA[k_lo],
            "oracle": posB[k_lo] + negB[k_lo],
        }
        for name, sc in scores.items():
            two[name].append(qb.ndcg5(alloc_scores(SB, keep_top(sc, n_hi, k_lo, k_hi, gen))))
        rnd = keep_top(torch.zeros(N, dtype=torch.float64, device=DEV), n_hi, k_lo, k_hi, gen)
        two["random"].append(float(np.mean([qb.ndcg5(alloc_scores(SB, i)) for i in shuffled(rnd, gen)])))
        two["fixed"].append(float(np.interp(t, BUDGETS, out["fixed"])))
    out["two_level"] = dict(two)

    # multi-level knapsack (both sides), lam sweep
    start = torch.full((N,), BUDGETS.index(16), dtype=torch.long, device=DEV)
    pts, rpts = [], []
    for lam in LAMS:
        idx = knapsack(SA, qa.rel, lam, start)
        tok = float(COST[idx].mean())
        pts.append((tok, qb.ndcg5(alloc_scores(SB, idx))))
        rpts.append((tok, float(np.mean([qb.ndcg5(alloc_scores(SB, i)) for i in shuffled(idx, gen)]))))
    out["knap"] = interp_curve(pts, TARGETS)
    out["knap_random"] = interp_curve(rpts, TARGETS)
    out["knap_tokens_range"] = [min(p[0] for p in pts), max(p[0] for p in pts)]
    out["fixed_at_targets"] = [float(np.interp(t, BUDGETS, out["fixed"])) for t in TARGETS]
    return out


def old_setup(S, data, splits, perms=5):
    """need_consistency.py split-half setting + a gain-per-token (knapsack, positives only) rule."""
    Scpu = S.float().cpu()
    pairs = pair_needs(Scpu, data["query_ids"], data["passage_ids"], data["qrels"])
    nq, nd = len(data["query_ids"]), S.size(2)
    pid2idx = {p: i for i, p in enumerate(data["passage_ids"])}
    acc = collections.defaultdict(list)
    for seed in range(splits):
        rng = np.random.default_rng(seed)  # same splits as need_consistency.py
        in_a = rng.random(nq) < 0.5
        need_a, need_b = {}, {}
        for qi, d, need in pairs:
            tgt = need_a if in_a[qi] else need_b
            tgt[d] = max(tgt.get(d, 0), need)
        covered = sorted(set(need_a) & set(need_b))
        cov = set(covered)
        rows_b = [qi for qi, qid in enumerate(data["query_ids"]) if not in_a[qi]
                  and any(r > 0 and pid2idx.get(p) in cov for p, r in data["qrels"].get(qid, {}).items())]
        rows_a = [qi for qi in range(nq) if in_a[qi]]
        qb, qa = Qrels(data, rows_b), Qrels(data, rows_a)
        SB, SA = S[:, rows_b], S[:, rows_a]
        cov_t = torch.tensor(covered, device=DEV)
        free = torch.zeros(nd, dtype=torch.bool, device=DEV)
        free[cov_t] = True

        def ev(cov_idx):
            idx = torch.zeros(nd, dtype=torch.long, device=DEV)
            idx[cov_t] = cov_idx
            return qb.ndcg5(alloc_scores(SB, idx)), float(COST[cov_idx].mean())

        a = torch.tensor([need_a[d] for d in covered], device=DEV)
        acc["a_to_b"].append(ev(a)[0])
        acc["tok_a"].append(float(COST[a].mean()))
        acc["shuffled"].append(float(np.mean([ev(a[torch.randperm(len(a), generator=torch.Generator().manual_seed(seed * 10 + p)).to(DEV)])[0] for p in range(perms)])))
        b = torch.tensor([need_b[d] for d in covered], device=DEV)
        acc["b_oracle"].append(ev(b)[0])
        for k, bud in enumerate(BUDGETS):
            acc[f"fixed{bud}"].append(ev(torch.full_like(a, k))[0])
        start = torch.zeros(nd, dtype=torch.long, device=DEV)
        start[cov_t] = BUDGETS.index(16)
        pts = []
        for lam in LAMS:
            idx = knapsack(SA, qa.rel, lam, start, free=free, side="pos")
            pts.append((float(COST[idx[cov_t]].mean()), ev(idx[cov_t])[0]))
        acc["knap_pos_at_tok_a"].append(interp_curve(pts, [acc["tok_a"][-1]])[0])
        for t in (8, 16):
            acc[f"knap_pos_at_{t}"].append(interp_curve(pts, [t])[0])
        acc["fixed_at_tok_a"].append(float(np.interp(acc["tok_a"][-1], BUDGETS, [acc[f"fixed{x}"][-1] for x in BUDGETS])))
    return {k: float(np.nanmean(v)) for k, v in acc.items()}


def summarize(splits):
    def mean(key, sub=None):
        vals = [s[key] if sub is None else s[key][sub] for s in splits]
        return np.nanmean(np.array(vals, dtype=float), axis=0).tolist()

    res = {"targets": list(TARGETS), "fixed": mean("fixed"), "fixed_at_targets": mean("fixed_at_targets")}
    for name in list(RANKERS) + ["random"]:
        res[f"two_{name}"] = mean("two_level", name)
    res["knap"] = mean("knap")
    res["knap_random"] = mean("knap_random")
    # split-level std of the gain over the envelope (noise reference)
    for name in ("both", "neg", "pos"):
        g = np.array([np.array(s["two_level"][name]) - np.array(s["two_level"]["fixed"]) for s in splits])
        res[f"two_{name}_gain_std"] = g.std(axis=0).tolist()
    res["n_a"], res["n_b"] = mean("n_a"), mean("n_b")
    return res


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache_dir")
    ap.add_argument("out_json")
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--only", default=None, help="comma-separated dataset names")
    args = ap.parse_args()
    out = {}
    for path in sorted(glob.glob(os.path.join(args.cache_dir, "vidore", "*.pt"))):
        data = torch.load(path)
        if args.only and data["name"] not in args.only.split(","):
            continue
        S = prefix_scores(data["q_emb"], data["p_emb"], device=DEV).to(DEV, torch.float64)
        pid2idx = {p: i for i, p in enumerate(data["passage_ids"])}
        valid = [qi for qi, qid in enumerate(data["query_ids"])
                 if any(r > 0 and p in pid2idx for p, r in data["qrels"].get(qid, {}).items())]

        # the fast nDCG must match the evaluator's metric code
        q_all = Qrels(data, valid)
        qids = [data["query_ids"][i] for i in valid]
        qrels = {q: data["qrels"][q] for q in qids}
        for k in (0, len(BUDGETS) - 1):
            ref = retrieval_metrics(S[k, valid].float().cpu(), qids, data["passage_ids"], qrels)["ndcg_at_5"]
            mine = q_all.ndcg5(S[k, valid])
            assert abs(ref - mine) < 1e-4, (data["name"], k, ref, mine)

        units = query_units(data, valid)
        splits = [run_split(S, data, units, seed) for seed in range(args.splits)]
        res = {"group": data["group"], "n_queries": len(valid), "n_docs": S.size(2), "n_units": len(units)}
        res |= summarize(splits)
        if data["name"] == "tatdqa":
            res["old_setup"] = old_setup(S, data, args.splits)
        out[data["name"]] = res
        print(data["name"], json.dumps({k: (np.round(v, 4).tolist() if isinstance(v, list) else v)
                                        for k, v in res.items() if k != "old_setup"}), flush=True)
        if "old_setup" in res:
            print("  old_setup", json.dumps({k: round(v, 4) for k, v in res["old_setup"].items()}), flush=True)
        del S
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
