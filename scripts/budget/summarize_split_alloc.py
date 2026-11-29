"""Tables from split_half_alloc.py results: B-query nDCG@5 gain over the fixed-budget envelope and over
random allocation (same histogram), averaged over datasets in a group.

Usage: .venv/bin/python scripts/budget/summarize_split_alloc.py <split_alloc_*.json> [...]
"""

import json
import sys

import numpy as np

GROUPS = {
    "all14": None,
    "v1": "v1",
    "v2": "v2",
    "tatdqa": ["tatdqa"],
}
RANKERS = ("pos", "neg", "hubcount", "both", "oracle", "random")


def table(res, names, label):
    t = res[names[0]]["targets"]
    print(f"\n### {label} ({len(names)} sets) - gain over fixed envelope [vs random], mean tokens {t}")
    print("| rule | " + " | ".join(f"{x:g}" for x in t) + " | sets > envelope |")
    print("|---|" + "---|" * (len(t) + 1))
    env = np.array([res[n]["fixed_at_targets"] for n in names])
    rnd = np.array([res[n]["two_random"] for n in names])
    for r in RANKERS:
        v = np.array([res[n][f"two_{r}"] for n in names])
        g, gr = (v - env).mean(0), (v - rnd).mean(0)
        wins = (v - env > 0).sum(0)
        cells = [f"{a:+.4f} [{b:+.4f}]" for a, b in zip(g, gr)]
        print(f"| {r} | " + " | ".join(cells) + " | " + "/".join(str(w) for w in wins) + " |")
    print("| (envelope nDCG) | " + " | ".join(f"{x:.4f}" for x in env.mean(0)) + " | |")


def main():
    for path in sys.argv[1:]:
        res = json.load(open(path))
        print(f"\n## {path}")
        for label, sel in GROUPS.items():
            if sel is None:
                names = sorted(res)
            elif isinstance(sel, str):
                names = sorted(n for n in res if res[n]["group"] == sel)
            else:
                names = [n for n in sel if n in res]
            if names:
                table(res, names, label)
        print("\n### per dataset: gain of `both` / `neg` / `pos` over envelope at each target; oracle")
        for n in sorted(res):
            r = res[n]
            env = np.array(r["fixed_at_targets"])
            f = lambda k: " ".join(f"{x:+.3f}" for x in np.array(r[f"two_{k}"]) - env)  # noqa: E731
            print(f"- {n} ({r['group']}, q={r['n_queries']}, d={r['n_docs']}, 1->64 {r['fixed'][-1] - r['fixed'][0]:+.3f}):"
                  f" both {f('both')} | neg {f('neg')} | pos {f('pos')} | oracle {f('oracle')}")
        if "tatdqa" in res and "old_setup" in res["tatdqa"]:
            print("\n### tatdqa, earlier setting (need_consistency.py)")
            print(json.dumps({k: round(v, 4) for k, v in res["tatdqa"]["old_setup"].items()}))


if __name__ == "__main__":
    main()
