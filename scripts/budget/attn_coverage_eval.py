"""Attention-coverage check: can where the doc Meta Tokens look on the page pick per-doc token budgets
without any query and without training? Uses the w=0.2 checkpoint's cached embeddings
(<emb_cache>/vidore) and Meta Token attention (<emb_cache>/vidore_attn, cache_attention.py).

Per-doc "need" scores (higher = more tokens needed), no learned parameters:
  gap_b      1 - sum_p min(M_b(p), M_64(p)), M_b = mean image attention of the first b Meta Tokens
             (renormalised over image tokens): share of what all 64 tokens look at that the first b miss
  tgap_b     same on regions: 1 - |R_b & R_64| / |R_64|, R = smallest patch set holding 50% of the mass
  spread     entropy of M_64 / log(#image tokens)
  diversity  1 - mean pairwise overlap sum_p min(A_k, A_k') between the 64 tokens' attention maps
  controls   vgap_b / cvgap_b: 1 - mean_j max_{k<b} <e_j, e_k> on the Meta Token vectors (raw / doc-centred),
             i.e. the vector self-coverage the earlier BudgetPredictor used

(a) Diagnosis: AUC of each score for [need(q, d) <= b] on the test pairs (need as in need_consistency.py:
    smallest b keeping the relevant doc's rank at 64; pairs outside the top-5 at 64 dropped), per dataset.
(b) Query-free allocation, all test queries of each set, nDCG@5:
    two-level  at mean tokens 2.5 / 6 / 12 / 40, docs with the highest score get b_hi, the rest b_lo
               (score = gap_{b_lo} / vgap_{b_lo}; spread and diversity use their single value)
    threshold  b = smallest of 1/4/8/16 with gap_b <= tau (else 64), tau swept; interpolated at 2/4/8/16
    compared with the fixed-budget envelope (per-query linear interpolation) and the same budget
    histogram shuffled across docs (5 seeds); 95% bootstrap intervals over queries (stratified by set).
(c) Optional --merged: the same on one corpus made of the 10 ViDoRe v1 corpora (every v1 query against
    every v1 doc), metric = mean over the 10 sets.

Usage:
    PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=4 .venv/bin/python scripts/budget/attn_coverage_eval.py \
        <emb_cache_dir> <out_json> [--layers 17,26,35] [--merged]
"""

import argparse
import glob
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from need_consistency import pair_needs  # noqa: E402

from colpali_engine.utils.offline_eval import BUDGETS, prefix_scores, retrieval_metrics  # noqa: E402

DEV = "cuda"
TWO_TARGETS = (2.5, 6.0, 12.0, 40.0)
THR_TARGETS = (2.0, 4.0, 8.0, 16.0)
SEEDS = 5
BOOT = 1000
COST = np.array(BUDGETS, dtype=float)
DISC = 1.0 / torch.log2(torch.arange(2, 7, dtype=torch.float32))


# ------------------------------------------------------------------------------------------------
# features
# ------------------------------------------------------------------------------------------------
@torch.no_grad()
def attention_features(att, layer, chunk=16):
    A = att["img"][layer].to(DEV).float()  # [N, 64, P]
    A = A / A.sum(-1, keepdim=True).clamp_min(1e-12)
    n_img = att["n_img"].to(DEV).float()
    M = {b: A[:, :b].mean(1) for b in BUDGETS}
    f = {}
    for b in BUDGETS[:-1]:
        f[f"gap_{b}"] = 1 - torch.minimum(M[b], M[64]).sum(-1)

    def region(m, frac=0.5):
        v, idx = m.sort(-1, descending=True)
        keep = (v.cumsum(-1) - v) < frac  # patches until the mass reaches frac
        r = torch.zeros_like(m, dtype=torch.bool)
        r.scatter_(1, idx, keep)
        return r

    r64 = region(M[64])
    for b in BUDGETS[:-1]:
        f[f"tgap_{b}"] = 1 - (region(M[b]) & r64).sum(-1) / r64.sum(-1)
    m64 = M[64].clamp_min(1e-12)
    f["spread"] = -(m64 * m64.log()).sum(-1) / n_img.log()
    ov = []
    for s in range(0, A.size(0), chunk):
        a = A[s : s + chunk]
        o = torch.minimum(a[:, :, None, :], a[:, None, :, :]).sum(-1)  # [c, 64, 64]
        ov.append((o.sum((1, 2)) - o.diagonal(dim1=1, dim2=2).sum(-1)) / (64 * 63))
    f["diversity"] = 1 - torch.cat(ov)
    return {k: v.cpu().double() for k, v in f.items()}


@torch.no_grad()
def vector_features(p_emb):
    e = F.normalize(p_emb.to(DEV).float(), dim=-1)
    c = F.normalize(e - e.mean(1, keepdim=True), dim=-1)
    f = {}
    for name, x in (("vgap", e), ("cvgap", c)):
        sim = x @ x.transpose(1, 2)  # [N, 64, 64]
        for b in BUDGETS[:-1]:
            f[f"{name}_{b}"] = (1 - sim[:, :, :b].amax(-1).mean(-1)).cpu().double()
    return f


# ------------------------------------------------------------------------------------------------
# metrics
# ------------------------------------------------------------------------------------------------
class Eval:
    """Per-query nDCG@5 for budget allocations on one corpus (queries of one or several sets)."""

    def __init__(self, S, gain, idcg, qset):
        self.S, self.gain, self.idcg = S, gain, idcg  # S [K, Q, N] cuda, gain [Q, N] cuda, idcg [Q]
        self.qset = qset  # [Q] set index of each query (for set-averaged metrics)
        self.N = S.size(2)
        self.disc = DISC.to(DEV)
        self.fixed = [self.ndcg(torch.full((self.N,), k, dtype=torch.long, device=DEV)) for k in range(len(BUDGETS))]

    def ndcg(self, idx):
        idx = torch.as_tensor(idx, device=DEV)
        sc = self.S[idx, :, torch.arange(self.N, device=DEV)].T
        top = sc.topk(5, dim=1).indices
        return ((self.gain.gather(1, top) * self.disc).sum(1) / self.idcg).cpu().numpy()

    def envelope(self, tokens):
        """Per-query linear interpolation of the fixed-budget nDCG at mean tokens `tokens`."""
        k = int(np.searchsorted(COST, tokens, side="right")) - 1
        k = min(max(k, 0), len(BUDGETS) - 2)
        a = (tokens - COST[k]) / (COST[k + 1] - COST[k])
        return (1 - a) * self.fixed[k] + a * self.fixed[k + 1]

    def shuffled(self, idx, seeds=SEEDS):
        g = torch.Generator().manual_seed(12345)
        idx = torch.as_tensor(idx)
        return np.mean([self.ndcg(idx[torch.randperm(len(idx), generator=g)]) for _ in range(seeds)], axis=0)


def two_level(ev, score_for, targets=TWO_TARGETS):
    """score_for(k_lo) -> doc need score. Returns per target: (method, random, envelope) per-query arrays."""
    out = []
    for t in targets:
        k_hi = int(np.searchsorted(COST, t, side="right"))
        k_lo = k_hi - 1
        n_hi = int(round(ev.N * (t - COST[k_lo]) / (COST[k_hi] - COST[k_lo])))
        s = score_for(k_lo)
        order = torch.argsort(s + 1e-12 * torch.rand(len(s), generator=torch.Generator().manual_seed(0), dtype=s.dtype), descending=True)
        idx = torch.full((ev.N,), k_lo, dtype=torch.long)
        idx[order[:n_hi]] = k_hi
        out.append((ev.ndcg(idx), ev.shuffled(idx), ev.envelope(t)))
    return out


def threshold_curve(ev, gaps, targets=THR_TARGETS, n_tau=80):
    """gaps: dict b -> [N] need score per budget; b = smallest of 1/4/8/16 with gap_b <= tau, else 64."""
    G = torch.stack([gaps[b] for b in BUDGETS[:-1]], 1)  # [N, 4]
    taus = np.quantile(G.numpy().ravel(), np.linspace(0, 1, n_tau))
    pts = []
    for tau in list(taus) + [float(G.max()) + 1]:
        ok = G <= tau
        k = torch.where(ok.any(1), ok.float().argmax(1), torch.full((ev.N,), len(BUDGETS) - 1))
        pts.append((float(COST[k.numpy()].mean()), k))
    pts.sort(key=lambda x: x[0])
    toks = np.array([p[0] for p in pts])
    out = []
    for t in targets:
        if t < toks.min() or t > toks.max():
            out.append(None)
            continue
        j = int(np.searchsorted(toks, t))
        j = min(max(j, 1), len(toks) - 1)
        lo, hi = pts[j - 1], pts[j]
        a = 0.0 if hi[0] == lo[0] else (t - lo[0]) / (hi[0] - lo[0])
        m = (1 - a) * ev.ndcg(lo[1]) + a * ev.ndcg(hi[1])
        r = (1 - a) * ev.shuffled(lo[1]) + a * ev.shuffled(hi[1])
        out.append((m, r, ev.envelope(t)))
    return out


def summarize(per_set, boot=BOOT, seed=0):
    """per_set: list of (method, random, envelope) per-query arrays (one per set) for one target.
    Returns set-averaged gains vs envelope / random with stratified 95% bootstrap intervals."""
    rng = np.random.default_rng(seed)
    ge = [m - e for m, _, e in per_set]
    gr = [m - r for m, r, _ in per_set]
    res = {"gain_env": float(np.mean([g.mean() for g in ge])), "gain_rand": float(np.mean([g.mean() for g in gr])),
           "ndcg": float(np.mean([m.mean() for m, _, _ in per_set])), "env": float(np.mean([e.mean() for _, _, e in per_set])),
           "sets_above_env": int(sum(g.mean() > 0 for g in ge))}
    for key, gs in (("env", ge), ("rand", gr)):
        bs = np.zeros(boot)
        for g in gs:
            bs += g[rng.integers(0, len(g), size=(boot, len(g)))].mean(1)
        bs /= len(gs)
        res[f"ci_{key}"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    return res


# ------------------------------------------------------------------------------------------------
def load_set(cache, name):
    data = torch.load(os.path.join(cache, "vidore", f"{name}.pt"))
    att = torch.load(os.path.join(cache, "vidore_attn", f"{name}.pt"))
    assert att["n_img"].numel() == data["p_emb"].size(0)
    return data, att


def make_eval(data_list):
    """One corpus from one or several sets: queries of all sets vs docs of all sets."""
    q = torch.cat([d["q_emb"] for d in data_list])
    p = torch.cat([d["p_emb"] for d in data_list])
    S = prefix_scores(q, p, device=DEV).to(DEV)
    offs = np.cumsum([0] + [d["p_emb"].size(0) for d in data_list])
    gain = torch.zeros(q.size(0), p.size(0))
    idcg, qset, row, keep = [], [], 0, []
    for si, d in enumerate(data_list):
        pid2idx = {pid: i + offs[si] for i, pid in enumerate(d["passage_ids"])}
        for qid in d["query_ids"]:
            rels = d["qrels"].get(qid, {})
            hit = False
            for pid, r in rels.items():
                if r > 0 and pid in pid2idx:
                    gain[row, pid2idx[pid]] = float(r)
                    hit = True
            g = sorted((float(r) for r in rels.values() if r > 0), reverse=True)[:5]
            idcg.append(sum(x / math.log2(k + 2) for k, x in enumerate(g)))
            qset.append(si)
            keep.append(hit)
            row += 1
    keep = torch.tensor(keep)
    ev = Eval(S[:, keep], gain[keep].to(DEV), torch.tensor(idcg)[keep].to(DEV), np.array(qset)[keep.numpy()])
    return ev, keep


def check_metric(ev, data, keep):
    qids = [q for q, k in zip(data["query_ids"], keep.tolist()) if k]
    qrels = {q: data["qrels"][q] for q in qids}
    for k in (0, len(BUDGETS) - 1):
        ref = retrieval_metrics(ev.S[k].float().cpu(), qids, data["passage_ids"], qrels)["ndcg_at_5"]
        assert abs(ref - float(ev.fixed[k].mean())) < 1e-4, (data["name"], k, ref, ev.fixed[k].mean())


def auc_table(S_cpu, data, feats):
    pairs = pair_needs(S_cpu, data["query_ids"], data["passage_ids"], data["qrels"])
    if not pairs:
        return {}
    d_idx = np.array([p[1] for p in pairs])
    need = np.array([p[2] for p in pairs])
    out = {"n_pairs": len(pairs)}
    for name, v in feats.items():
        base, _, suffix = name.rpartition("_")
        per_b = suffix.isdigit()
        aucs = []
        for k, b in enumerate(BUDGETS[:-1]):
            if per_b and int(suffix) != b:
                continue
            y = (need <= k).astype(int)
            if 0 < y.sum() < len(y):
                aucs.append((b, float(roc_auc_score(y, -v.numpy()[d_idx]))))
        if aucs:
            out[name] = aucs if not per_b else aucs[0][1]
    return out


def allocation(ev, feats, layer_tag):
    res = {}
    for fam in ("gap", "tgap", "vgap", "cvgap"):
        key = fam if fam in ("vgap", "cvgap") else f"{fam}@{layer_tag}"
        res[f"two:{key}"] = two_level(ev, lambda k, fam=fam: feats[f"{fam}_{BUDGETS[k]}"])
        res[f"thr:{key}"] = threshold_curve(ev, {b: feats[f"{fam}_{b}"] for b in BUDGETS[:-1]})
        res[f"rev:{key}"] = two_level(ev, lambda k, fam=fam: -feats[f"{fam}_{BUDGETS[k]}"])
    for name in ("spread", "diversity"):
        res[f"two:{name}@{layer_tag}"] = two_level(ev, lambda k, name=name: feats[name])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("out_json")
    ap.add_argument("--layers", default="17,26,35")
    ap.add_argument("--merged", action="store_true")
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",")]
    names = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(args.cache, "vidore_attn", "*.pt")))
    out = {"layers": layers, "sets": {}, "alloc": {}}
    alloc_raw = {}  # method -> target index -> list over sets of (m, r, e)
    groups = {}
    for name in names:
        data, att = load_set(args.cache, name)
        groups[name] = data["group"]
        ev, keep = make_eval([data])
        check_metric(ev, data, keep)
        vf = vector_features(data["p_emb"])
        S_cpu = ev.S.float().cpu() if bool(keep.all()) else prefix_scores(data["q_emb"], data["p_emb"], device=DEV)
        rec = {"group": data["group"], "n_docs": ev.N, "n_queries": int(keep.sum()),
               "fixed": [float(f.mean()) for f in ev.fixed], "auc": {}}
        rec["auc"]["vector"] = auc_table(S_cpu, data, vf)
        for l in layers:
            af = attention_features(att, l)
            rec["auc"][f"L{l}"] = auc_table(S_cpu, data, af)
            rec[f"img_mass_L{l}"] = float(att["other"][l][:, :, 0].mean())
            for meth, res in allocation(ev, af | vf, f"L{l}").items():
                if meth.endswith(("vgap", "cvgap")) and l != layers[0]:
                    continue  # vector controls do not depend on the layer
                alloc_raw.setdefault(meth, {}).setdefault(name, res)
        out["sets"][name] = rec
        print(f"{name}: fixed {np.round(rec['fixed'], 4).tolist()} | tatdqa-style AUC gap_1 "
              + " ".join(f"L{l}={rec['auc'][f'L{l}'].get('gap_1', float('nan')):.3f}" for l in layers)
              + f" vgap_1={rec['auc']['vector'].get('vgap_1', float('nan')):.3f}", flush=True)
        del ev
        torch.cuda.empty_cache()

    set_groups = {"all14": names, "v1": [n for n in names if groups[n] == "v1"],
                  "v2": [n for n in names if groups[n] == "v2"], "tatdqa": ["tatdqa"]}
    for meth, by_set in alloc_raw.items():
        targets = THR_TARGETS if meth.startswith("thr:") else TWO_TARGETS
        out["alloc"][meth] = {}
        for g, members in set_groups.items():
            row = []
            for ti in range(len(targets)):
                per = [by_set[n][ti] for n in members if n in by_set and by_set[n][ti] is not None]
                row.append(summarize(per) | {"n_sets": len(per)} if per else None)
            out["alloc"][meth][g] = row

    if args.merged:
        v1 = [n for n in names if groups[n] == "v1"]
        loaded = [load_set(args.cache, n) for n in v1]
        ev, keep = make_eval([d for d, _ in loaded])
        qset = ev.qset
        out["merged"] = {"sets": v1, "n_docs": ev.N, "n_queries": int(keep.sum()), "fixed": [], "alloc": {}}
        out["merged"]["fixed"] = [float(np.mean([f[qset == s].mean() for s in range(len(v1))])) for f in ev.fixed]
        vf = vector_features(torch.cat([d["p_emb"] for d, _ in loaded]))
        for l in layers:
            P = max(a["img"][l].size(2) for _, a in loaded)
            att = {"img": {l: torch.cat([F.pad(a["img"][l], (0, P - a["img"][l].size(2))) for _, a in loaded])},
                   "n_img": torch.cat([a["n_img"] for _, a in loaded])}
            af = attention_features(att, l)
            for meth, res in allocation(ev, af | vf, f"L{l}").items():
                if meth.endswith(("vgap", "cvgap")) and l != layers[0]:
                    continue
                targets = THR_TARGETS if meth.startswith("thr:") else TWO_TARGETS
                row = []
                for ti in range(len(targets)):
                    if res[ti] is None:
                        row.append(None)
                        continue
                    m, r, e = res[ti]
                    per = [(m[qset == s], r[qset == s], e[qset == s]) for s in range(len(v1))]
                    row.append(summarize(per))
                out["merged"]["alloc"][meth] = row
        print("merged:", ev.N, "docs", int(keep.sum()), "queries, fixed", np.round(out["merged"]["fixed"], 4).tolist(), flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
