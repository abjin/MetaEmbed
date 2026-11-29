"""Tables from attn_coverage_eval.py output.

Usage: .venv/bin/python scripts/budget/summarize_attn_coverage.py scripts/budget/results/attn_coverage_w0.2.json
"""

import json
import sys

import numpy as np

BS = (1, 4, 8, 16)


def auc_of(rec, src, feat, b):
    v = rec["auc"].get(src, {}).get(feat if feat in ("spread", "diversity") else f"{feat}_{b}")
    if v is None:
        return np.nan
    if isinstance(v, list):
        d = dict((int(x), y) for x, y in v)
        return d.get(b, np.nan)
    return v


def main():
    d = json.load(open(sys.argv[1]))
    sets, layers = d["sets"], d["layers"]
    feats = [(f"L{l}", f) for l in layers for f in ("gap", "tgap", "spread", "diversity")] + [("vector", "vgap"), ("vector", "cvgap")]

    print("## (a) AUC for [need(q, d) <= b], b = 1 / 4 / 8 / 16")
    print("| feature | tatdqa | mean v1 (10) | mean all (14) |\n|---|---|---|---|")
    for src, f in feats:
        cells = []
        for members in (["tatdqa"], [n for n in sets if sets[n]["group"] == "v1"], list(sets)):
            vals = [np.nanmean([auc_of(sets[n], src, f, b) for n in members]) for b in BS]
            cells.append(" / ".join(f"{v:.2f}" for v in vals))
        print(f"| {f} ({src}) | " + " | ".join(cells) + " |")

    def fmt(r):
        if r is None:
            return "–"
        lo, hi = r["ci_env"]
        star = "*" if lo > 0 else ("−" if hi < 0 else "")
        return f"{r['gain_env']:+.4f}{star} [{r['gain_rand']:+.4f}]"

    print("\n## (b) gain over fixed envelope (* = 95% CI above 0, − = below 0) [gain over same-histogram random]")
    for g in ("all14", "v1", "v2", "tatdqa"):
        print(f"\n### {g}")
        print("| rule | targets | values |\n|---|---|---|")
        for meth, by_g in sorted(d["alloc"].items()):
            row = by_g.get(g)
            if not row:
                continue
            tg = "2/4/8/16" if meth.startswith("thr:") else "2.5/6/12/40"
            print(f"| {meth} | {tg} | " + " · ".join(fmt(r) for r in row) + " |")
        env = d["alloc"]["two:vgap"][g]
        print(f"| (envelope nDCG, two-level targets) | | " + " · ".join(f"{r['env']:.4f}" for r in env if r) + " |")

    if "merged" in d:
        m = d["merged"]
        print(f"\n## (c) merged v1 corpus: {m['n_docs']} docs, {m['n_queries']} queries; fixed "
              + " / ".join(f"{x:.4f}" for x in m["fixed"]) + "  (per-set: " + ", ".join(
                  f"{n} {sets[n]['fixed'][0]:.3f}->{sets[n]['fixed'][-1]:.3f}" for n in m["sets"]) + ")")
        print("| rule | targets | values |\n|---|---|---|")
        for meth, row in sorted(m["alloc"].items()):
            tg = "2/4/8/16" if meth.startswith("thr:") else "2.5/6/12/40"
            print(f"| {meth} | {tg} | " + " · ".join(fmt(r) for r in row) + " |")

    print("\n## image attention mass (share of Meta Token attention on image tokens), mean over sets")
    for l in layers:
        print(f"L{l}: {np.mean([sets[n][f'img_mass_L{l}'] for n in sets]):.3f}")


if __name__ == "__main__":
    main()
