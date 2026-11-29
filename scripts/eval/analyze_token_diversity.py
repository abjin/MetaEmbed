"""Measure whether a checkpoint's Meta Token vectors stay diverse or collapse.

For each eval dataset, the doc (64 tokens) and query (16 tokens) multi-vector embeddings are
computed the same way as in evaluation, and per doc:
  - mean pairwise cosine among the first k doc tokens (k = 4, 16, 64); 1.0 = all identical
  - effective rank of the doc token matrix: exp(entropy of normalised singular values),
    over the first 16 and all 64 tokens (max 16 / 64)
  - novelty of token j: 1 - max_{i<j} cos(t_j, t_i), averaged within index buckets
  - cross-doc cosine: mean cosine between the same token index of different docs
    (high = every doc maps to the same vectors)
  - the per-doc stats again after subtracting the dataset-wide mean token vector (c_ prefix)
and per query over its relevant docs (qrels), with all 64 doc tokens:
  - which doc token index wins MaxSim for each query token, as a share per index bucket
Writes <out_dir>/<checkpoint name>.json.

Usage (one GPU):
    PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=4 DATA_DIR=.../data_dir/ MAIN_PROCESS_PORT=29515 \
      .venv/bin/python scripts/eval/analyze_token_diversity.py <config.yaml> <out_dir> <checkpoint_dir> \
      [dataset names from the config's eval loaders...]
"""

import json
import os
import sys
from collections import defaultdict

import configue
import torch
import torch.distributed as dist
import torch.nn.functional as F
from accelerate import PartialState
from peft import set_peft_model_state_dict
from safetensors.torch import load_file

from colpali_engine.trainer.colmodel_training import ColModelTraining, ColModelTrainingConfig
from vidore_benchmark.evaluation.vidore_evaluators.vidore_evaluator_beir import ViDoReEvaluatorBEIR
from vidore_benchmark.retrievers import DistributedVisionRetrieverV2

BUCKETS = [(0, 1), (1, 4), (4, 8), (8, 16), (16, 64)]  # doc token index ranges [lo, hi)


def bucket_name(lo, hi):
    return f"{lo + 1}" if hi - lo == 1 else f"{lo + 1}-{hi}"


def effective_rank(m):
    s = torch.linalg.svdvals(m.float())
    p = s / s.sum()
    return torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item()


def mean_offdiag_cos(m):
    m = F.normalize(m.float(), dim=-1)
    sim = m @ m.T
    n = sim.size(0)
    return ((sim.sum() - sim.diagonal().sum()) / (n * (n - 1))).item()


def _per_doc(passages, prefix, out):
    for p in passages:
        p = F.normalize(p.float(), dim=-1)
        for k in (4, 16, 64):
            out[f"{prefix}intra_cos_first{k}"].append(mean_offdiag_cos(p[:k]))
        out[f"{prefix}eff_rank_first16"].append(effective_rank(p[:16]))
        out[f"{prefix}eff_rank_all64"].append(effective_rank(p))
        sim = p @ p.T
        for lo, hi in BUCKETS[1:]:
            nov = [1 - sim[j, :j].max().item() for j in range(lo, hi)]
            out[f"{prefix}novelty_tok{bucket_name(lo, hi)}"].append(sum(nov) / len(nov))


def doc_stats(passages):
    """Raw stats, then the same stats after removing the dataset-wide mean token vector
    ("c_" prefix): embeddings share a large common component (cross-doc cosine ~0.97),
    so raw cosines mostly measure that offset rather than how tokens differ."""
    out = defaultdict(list)
    stack = F.normalize(torch.stack([p.float() for p in passages]), dim=-1)  # [N, 64, D]
    _per_doc(list(stack), "", out)
    mean = stack.reshape(-1, stack.size(-1)).mean(dim=0)
    _per_doc(list(stack - mean), "c_", out)
    res = {k: sum(v) / len(v) for k, v in out.items()}
    n = stack.size(0)
    for j in (0, 15, 63):
        t = stack[:, j]
        sim = t @ t.T
        res[f"cross_doc_cos_tok{j + 1}"] = ((sim.sum() - sim.diagonal().sum()) / (n * (n - 1))).item()
    # share of token-vector energy in the common mean direction
    res["common_component_share"] = (mean.norm() ** 2).item()
    return res


def maxsim_usage(queries, passages, query_ids, passage_ids, qrels):
    pid2idx = {p: i for i, p in enumerate(passage_ids)}
    counts = torch.zeros(64)
    for qi, qid in enumerate(query_ids):
        q = queries[qi].float()
        for pid, rel in qrels.get(qid, {}).items():
            if rel <= 0 or pid not in pid2idx:
                continue
            d = passages[pid2idx[pid]].float()
            counts += torch.bincount((q @ d.T).argmax(dim=1).cpu(), minlength=64)[:64].float()
    total = counts.sum().item()
    return {
        f"maxsim_share_tok{bucket_name(lo, hi)}": counts[lo:hi].sum().item() / total for lo, hi in BUCKETS
    } | {"maxsim_pairs_tokens": total}


def main(config_file, out_dir, ckpt, names):
    state = PartialState()
    if not dist.is_initialized():
        port = os.environ.get("MAIN_PROCESS_PORT", "29511")
        dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    config = configue.load(config_file, sub_path="config")
    assert isinstance(config, ColModelTrainingConfig)
    app = ColModelTraining(config, config_file)
    model = app.model.to(state.device)
    result = set_peft_model_state_dict(model, load_file(os.path.join(ckpt, "adapter_model.safetensors")))
    assert not result.unexpected_keys
    model.eval()

    retriever = DistributedVisionRetrieverV2(
        model=model, processor=config.processor, num_workers=config.eval_num_workers,
        is_last_model=config.is_last_model, do_padding=config.do_padding,
    )
    ev = ViDoReEvaluatorBEIR(retriever)
    loaders = dict(config.eval_dataset_loader or {})
    loaders.update(config.eval_dataset_loader_v2 or {})
    names = names or list(loaders)
    report = {}
    for name in names:
        ds = loaders[name]()
        corpus, queries, qrels_ds = ds["corpus"], ds["queries"], ds["qrels"]
        passage_ids = [str(x) for x in corpus[ev.corpus_id_column]]
        query_ids = [str(x) for x in queries[ev.query_id_column]]
        qrels = defaultdict(dict)
        for r in qrels_ds:
            qrels[str(r[ev.query_id_column])][str(r[ev.corpus_id_column])] = r[ev.score_column]
        queries = queries.add_column(ev.mp_query_id_column, list(range(len(queries))))
        corpus = corpus.add_column(ev.mp_passage_id_column, list(range(len(corpus))))
        bs = config.vidore_eval_batch_size
        with torch.no_grad():
            q_emb = ev._get_query_embeddings(ds=queries, query_column=ev.query_column, batch_query=bs,
                                             dataloader_prebatch_size=None)
            p_emb = ev._get_passage_embeddings(ds=corpus, passage_column=ev.passage_column, batch_passage=bs,
                                               dataloader_prebatch_size=None)
        stats = doc_stats(p_emb)
        stats["query_intra_cos_16"] = sum(mean_offdiag_cos(q[:16]) for q in q_emb) / len(q_emb)
        stats.update(maxsim_usage(q_emb, p_emb, query_ids, passage_ids, qrels))
        stats["num_docs"], stats["num_queries"] = len(p_emb), len(q_emb)
        report[name] = stats
        print(name, json.dumps(stats), flush=True)

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, os.path.basename(os.path.normpath(ckpt)) + ".json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
