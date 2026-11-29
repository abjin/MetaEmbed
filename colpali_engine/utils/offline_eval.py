"""Offline evaluation helpers for per-document token budgets.

Encode queries/documents once with a trained checkpoint (same code path as ViDoRe evaluation),
cache the multi-vector embeddings, then score any per-document budget assignment without
re-encoding: `prefix_scores` gives the MaxSim score of every (query, doc) pair for each doc
budget b (doc truncated to its first b Meta Tokens), and `assignment_metrics` turns a
per-document budget choice into retrieval metrics with the evaluator's own metric code.
"""

import os
from collections import defaultdict
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence

import torch
import torch.distributed as dist

BUDGETS = (1, 4, 8, 16, 64)


# ---------------------------------------------------------------------------------------------
# model loading / encoding (needs a GPU)
# ---------------------------------------------------------------------------------------------
def load_checkpoint_app(config_file: str, ckpt: Optional[str] = None):
    """Build ColModelTraining from a training config (base model + fresh LoRA) and load the
    adapter weights of `ckpt` (a checkpoint dir with adapter_model.safetensors)."""
    import configue
    from accelerate import PartialState

    from colpali_engine.trainer.colmodel_training import ColModelTraining, ColModelTrainingConfig

    state = PartialState()
    if not dist.is_initialized():
        # one-process group: the dist-aware retriever and dataset loader call torch.distributed
        port = os.environ.get("MAIN_PROCESS_PORT", "29511")
        dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    config = configue.load(config_file, sub_path="config")
    assert isinstance(config, ColModelTrainingConfig)
    app = ColModelTraining(config, config_file)
    app.model.to(state.device)
    if ckpt is not None:
        load_adapter(app.model, ckpt)
    app.model.eval()
    # eval() and friends read a few trainer fields only to write results
    app.trainer = SimpleNamespace(
        accelerator=SimpleNamespace(is_main_process=state.is_main_process),
        callback_handler=SimpleNamespace(callbacks=[]),
        state=SimpleNamespace(global_step=0),
    )
    return app


def load_adapter(model, ckpt: str) -> None:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    result = set_peft_model_state_dict(model, load_file(os.path.join(ckpt, "adapter_model.safetensors")))
    missing = [k for k in result.missing_keys if "lora_" in k]
    assert not result.unexpected_keys and not missing, (result.unexpected_keys, missing)


def make_evaluator(app):
    from vidore_benchmark.evaluation.vidore_evaluators import ViDoReEvaluatorBEIR
    from vidore_benchmark.retrievers import DistributedVisionRetrieverV2

    cfg = app.config
    retriever = DistributedVisionRetrieverV2(
        model=app.model,
        processor=cfg.processor,
        num_workers=cfg.eval_num_workers,
        is_last_model=cfg.is_last_model,
        do_padding=cfg.do_padding,
    )
    return ViDoReEvaluatorBEIR(retriever)


# The model's L2 normalisation runs in fp32 under bf16 autocast, so evaluation embeddings (and
# scores) are fp32. Caching them as bf16 creates many exact score ties and lowers nDCG by
# ~0.02-0.03 on ViDoRe; fp16 keeps 10 mantissa bits (scores within ~1e-3) at half the fp32 size.
CACHE_DTYPE = torch.float16


def _stack(embs: List[torch.Tensor]) -> torch.Tensor:
    shapes = {tuple(e.shape) for e in embs}
    assert len(shapes) == 1, f"expected fixed-length multi-vectors, got shapes {shapes}"
    return torch.stack([e.to("cpu", CACHE_DTYPE) for e in embs])


@torch.no_grad()
def encode_queries(ev, queries, batch_size: int) -> torch.Tensor:
    """queries: HF Dataset with ev.query_column. Returns [Nq, Lq, D] (CACHE_DTYPE) on CPU."""
    queries = queries.add_column(ev.mp_query_id_column, list(range(len(queries))))
    embs = ev._get_query_embeddings(
        ds=queries, query_column=ev.query_column, batch_query=batch_size, dataloader_prebatch_size=None
    )
    return _stack(embs)


@torch.no_grad()
def encode_passages(ev, corpus, batch_size: int) -> torch.Tensor:
    """corpus: HF Dataset with ev.passage_column (images). Returns [Np, Lp, D] (CACHE_DTYPE) on CPU."""
    corpus = corpus.add_column(ev.mp_passage_id_column, list(range(len(corpus))))
    embs = ev._get_passage_embeddings(
        ds=corpus, passage_column=ev.passage_column, batch_passage=batch_size, dataloader_prebatch_size=None
    )
    return _stack(embs)


def encode_beir(ev, ds, batch_size: int) -> Dict:
    """Encode a BEIR dataset ({corpus, queries, qrels}) the way ViDoReEvaluatorBEIR does."""
    corpus, queries, qrels_ds = ds["corpus"], ds["queries"], ds["qrels"]
    qrels: Dict[str, Dict[str, int]] = defaultdict(dict)
    for r in qrels_ds:
        qrels[str(r[ev.query_id_column])][str(r[ev.corpus_id_column])] = r[ev.score_column]
    return {
        "query_ids": [str(x) for x in queries[ev.query_id_column]],
        "passage_ids": [str(x) for x in corpus[ev.corpus_id_column]],
        "qrels": dict(qrels),
        "q_emb": encode_queries(ev, queries, batch_size),
        "p_emb": encode_passages(ev, corpus, batch_size),
    }


def _unwrap_lastqwen(model):
    # check the class, not the instance: PEFT wrappers forward unknown attributes to the
    # wrapped model, so hasattr(wrapper, "inner_forward") is True on them too
    m = model
    for _ in range(5):
        if hasattr(type(m), "inner_forward"):
            return m
        m = m.base_model if hasattr(type(m), "get_base_model") else m.model
    raise ValueError("no LastQwen2_5 (inner_forward) inside the given model")


class VisualFeatureCapture:
    """While active, every doc forward of the LastQwen2_5 inside `model` also records pooled hidden
    states of the page's image tokens: mean and max over image tokens at the last layer (after the
    final norm) and at a middle decoder layer, plus the number of image tokens. Forwards are recorded
    in call order, which is dataset order for a one-process DataLoader without shuffling.

        with VisualFeatureCapture(app.model) as cap:
            p_emb = encode_passages(ev, corpus, batch_size)
        feats, n_img = cap.result()   # [N, 4, H] (last_mean, last_max, mid_mean, mid_max), [N]
    """

    def __init__(self, model, mid_layer: Optional[int] = None):
        self.lm = _unwrap_lastqwen(model)
        self.mid = mid_layer if mid_layer is not None else len(self.lm.model.layers) // 2
        self.feats, self.counts = [], []
        self._ids = None

    def __enter__(self):
        lm, cap = self.lm, self
        orig = lm.inner_forward

        def inner_forward(*args, **kwargs):
            cap._ids = kwargs.get("input_ids")
            return orig(*args, **kwargs)

        def hook(module, args, kwargs, output):
            hs = getattr(output, "hidden_states", None)
            if hs is None or cap._ids is None:
                return
            mask = cap._ids == lm.config.image_token_id  # [B, T]
            n = mask.sum(dim=1)
            if not bool((n > 0).all()):
                return  # query forwards (no image) are not recorded
            m = mask.unsqueeze(-1)
            pooled = []
            for h in (hs[-1], hs[self.mid]):
                h = h.float()
                pooled.append((h * m).sum(dim=1) / n.unsqueeze(-1))
                pooled.append(h.masked_fill(~m, float("-inf")).amax(dim=1))
            cap.feats.append(torch.stack(pooled, dim=1).to("cpu", CACHE_DTYPE))
            cap.counts.append(n.cpu())

        lm.inner_forward = inner_forward
        self._hook = lm.model.register_forward_hook(hook, with_kwargs=True)
        return self

    def __exit__(self, *exc):
        self._hook.remove()
        del self.lm.inner_forward  # back to the class method
        return False

    def result(self):
        return torch.cat(self.feats), torch.cat(self.counts)


# ---------------------------------------------------------------------------------------------
# scoring (GPU optional)
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def prefix_scores(
    q_emb: torch.Tensor,
    p_emb: torch.Tensor,
    budgets: Sequence[int] = BUDGETS,
    device: Optional[str] = None,
    q_chunk: int = 64,
    p_chunk: int = 128,
) -> torch.Tensor:
    """S[k, q, d] = sum_i max_{j < budgets[k]} <q_i, p_dj>, i.e. MaxSim with doc d truncated to its
    first budgets[k] tokens, for every budget at once (running max over doc tokens).

    Mirrors the evaluator's scorer (fp32 einsum, max over doc tokens, sum over query tokens), so
    fixed-budget metrics reproduce the evaluation. Returns float32 CPU [len(budgets), Nq, Np]."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    nq, npass = q_emb.size(0), p_emb.size(0)
    idx = torch.tensor([b - 1 for b in budgets], device=device)
    out = torch.empty(len(budgets), nq, npass)
    for qs in range(0, nq, q_chunk):
        q = q_emb[qs : qs + q_chunk].to(device, torch.float32)
        for ps in range(0, npass, p_chunk):
            p = p_emb[ps : ps + p_chunk].to(device, torch.float32)
            sim = torch.einsum("bnd,csd->bcns", q, p)  # [q, p, Lq, Lp]
            run_max = sim.cummax(dim=3).values.index_select(3, idx)  # [q, p, Lq, K]
            out[:, qs : qs + q_chunk, ps : ps + p_chunk] = run_max.sum(dim=2).permute(2, 0, 1).cpu()
    return out


def budget_index(budgets_per_doc: torch.Tensor, budgets: Sequence[int] = BUDGETS) -> torch.Tensor:
    """Map per-doc budgets (values in `budgets`) to their index in `budgets`."""
    lut = {b: i for i, b in enumerate(budgets)}
    return torch.tensor([lut[int(b)] for b in budgets_per_doc.tolist()], dtype=torch.long)


def assigned_scores(S: torch.Tensor, doc_budget_idx: torch.Tensor) -> torch.Tensor:
    """S [K, Nq, Np], doc_budget_idx [Np] -> scores [Nq, Np] with doc d at budget index doc_budget_idx[d]."""
    npass = S.size(2)
    return S[doc_budget_idx, :, torch.arange(npass)].T


def retrieval_metrics(
    scores: torch.Tensor,
    query_ids: List[str],
    passage_ids: List[str],
    qrels: Dict[str, Dict[str, int]],
    top_k: int = 100,
) -> Dict[str, float]:
    """Metrics with the evaluator's metric code; only each query's top_k passages are passed on
    (enough for every metric up to @top_k, much faster than the full score dict)."""
    from vidore_benchmark.evaluation.vidore_evaluators.base_vidore_evaluator import BaseViDoReEvaluator

    k = min(top_k, scores.size(1))
    vals, idx = scores.topk(k, dim=1)
    results: Dict[str, Dict[str, float]] = {}
    for qi, qid in enumerate(query_ids):
        row = results.setdefault(qid, {})
        for v, j in zip(vals[qi].tolist(), idx[qi].tolist()):
            pid = passage_ids[j]
            row[pid] = max(row.get(pid, float("-inf")), v)
    return BaseViDoReEvaluator.compute_retrieval_scores(qrels=qrels, results=results, ignore_identical_ids=False)
