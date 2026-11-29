"""Cache multi-vector embeddings of a checkpoint for the per-document budget experiments.

  --vidore           every ViDoRe set in the config's eval loaders (v1 + v2), encoded exactly
                     like evaluation (same batch size and order) -> <out>/vidore/<name>.pt
  --train-shards     a fixed sample of training pairs (query, positive doc, hard-negative doc)
                     plus the rows held out from training -> <out>/train/shard_<k>.pt

Training sample: --per-subset random rows (seed --seed) from each subset's training part, i.e.
excluding the last `eval_size` (100) rows that InterleavedDataset holds out; those held-out
rows are added with held_out=True to check how optimistic labels on seen pairs are.

Usage (one GPU per process; shards can run in parallel processes):
    PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=4 DATA_DIR=.../data_dir/ MAIN_PROCESS_PORT=29521 \
      .venv/bin/python scripts/budget/cache_embeddings.py <config.yaml> <checkpoint_dir> <out_dir> \
      [--vidore] [--train-shards 0,1 --num-shards 4]
"""

import argparse
import os

import numpy as np
import torch
from datasets import load_dataset

from colpali_engine.utils.offline_eval import (
    encode_beir,
    encode_passages,
    encode_queries,
    load_checkpoint_app,
    make_evaluator,
)

SUBSETS = ("tevatron_colpali", "visrag_ind")
HELD_OUT = 100  # InterleavedDataset(eval_size=100): last rows of each subset are not trained on


def cache_vidore(app, ev, out_dir, batch_size):
    loaders = [("v1", n, f) for n, f in (app.config.eval_dataset_loader or {}).items()]
    loaders += [("v2", n, f) for n, f in (app.config.eval_dataset_loader_v2 or {}).items()]
    os.makedirs(os.path.join(out_dir, "vidore"), exist_ok=True)
    for group, name, load in loaders:
        path = os.path.join(out_dir, "vidore", f"{name}.pt")
        if os.path.exists(path):
            print(f"skip {name} (cached)", flush=True)
            continue
        data = encode_beir(ev, load(), batch_size)
        data.update(group=group, name=name)
        torch.save(data, path + ".tmp")
        os.replace(path + ".tmp", path)
        print(f"cached {name}: {tuple(data['q_emb'].shape)} queries, {tuple(data['p_emb'].shape)} docs", flush=True)


def training_sample(per_subset, seed):
    """[(subset, row, held_out)] in a fixed order."""
    data_dir = os.environ.get("DATA_DIR", "./data_dir/")
    items, tables = [], {}
    for s in SUBSETS:
        ds = load_dataset(data_dir + "MoCa_train_with_image", s, split="original")
        tables[s] = ds
        n_train = len(ds) - HELD_OUT
        rows = np.random.default_rng(seed).choice(n_train, size=per_subset, replace=False)
        items += [(s, int(r), False) for r in sorted(rows)]
        items += [(s, r, True) for r in range(n_train, len(ds))]
    return items, tables


def cache_train_shard(ev, items, tables, shard, num_shards, out_dir, batch_size):
    path = os.path.join(out_dir, "train", f"shard_{shard}.pt")
    if os.path.exists(path):
        print(f"skip train shard {shard} (cached)", flush=True)
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lo, hi = shard * len(items) // num_shards, (shard + 1) * len(items) // num_shards
    part = items[lo:hi]
    q_embs, pos_embs, neg_embs = [], [], []
    for s in SUBSETS:  # encode per subset (rows of one table at a time), keep item order
        rows = [r for (ss, r, _) in part if ss == s]
        if not rows:
            continue
        sub = tables[s].select(rows)
        q_embs.append(encode_queries(ev, sub.select_columns(["qry"]).rename_column("qry", ev.query_column), batch_size))
        pos_embs.append(encode_passages(ev, sub.select_columns(["pos_image"]).rename_column("pos_image", ev.passage_column), batch_size))
        neg_embs.append(encode_passages(ev, sub.select_columns(["neg_image_0"]).rename_column("neg_image_0", ev.passage_column), batch_size))
        print(f"shard {shard}: encoded {len(rows)} {s} pairs", flush=True)
    order = [(ss, r, h) for s in SUBSETS for (ss, r, h) in part if ss == s]
    data = {
        "subset": [x[0] for x in order],
        "row": [x[1] for x in order],
        "held_out": [x[2] for x in order],
        "q_emb": torch.cat(q_embs),
        "pos_emb": torch.cat(pos_embs),
        "neg_emb": torch.cat(neg_embs),
    }
    torch.save(data, path + ".tmp")
    os.replace(path + ".tmp", path)
    print(f"cached train shard {shard}: {len(order)} pairs", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("checkpoint")
    ap.add_argument("out_dir")
    ap.add_argument("--vidore", action="store_true")
    ap.add_argument("--train-shards", default="", help="comma-separated shard ids")
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--per-subset", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-batch-size", type=int, default=16)
    args = ap.parse_args()

    app = load_checkpoint_app(args.config, args.checkpoint)
    ev = make_evaluator(app)
    if args.vidore:
        cache_vidore(app, ev, args.out_dir, app.config.vidore_eval_batch_size)
    if args.train_shards:
        items, tables = training_sample(args.per_subset, args.seed)
        for k in [int(x) for x in args.train_shards.split(",")]:
            cache_train_shard(ev, items, tables, k, args.num_shards, args.out_dir, args.train_batch_size)


if __name__ == "__main__":
    main()
