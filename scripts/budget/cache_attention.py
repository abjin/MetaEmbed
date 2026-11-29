"""Cache where the 64 doc Meta Tokens attend on the page (ViDoRe corpora), for the attention-coverage check.

Training and evaluation run flash_attention_2, which returns no attention weights. For the chosen decoder
layers a forward hook on self_attn recomputes the attention rows of the 64 doc Meta Tokens from the layer's
own inputs, exactly as the flash path does: LoRA-wrapped q/k projections, the (liger-patched) multimodal
rotary embedding with the same cos/sin, GQA repeat, causal + padding mask, softmax in fp32.
Every batch is checked: the recomputed rows give an attention output (softmax @ V -> o_proj) that must
match the module's own output for those rows, and the Meta Token embeddings captured at the final norm
must match the cached p_emb (same order as <emb_cache>/vidore/<name>.pt).

Stored per corpus doc and layer (head-averaged):
  img   [N, 64, P] fp16  attention probability of each Meta Token on each image token (P = max #image
                         tokens in the set, zero-padded; image tokens in row-major merged-patch order)
  other [N, 64, 4] fp32  attention mass on: image tokens, other doc tokens (prompt text, vision
                         start/end), the 16 query-prompt tokens, earlier doc Meta Tokens (sums to 1)
plus n_img [N], grid [N, 2] (merged-patch rows, cols).
-> <emb_cache>/vidore_attn/<name>.pt

Usage (one GPU per process; split the sets across processes with --only):
    PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=4 MAIN_PROCESS_PORT=29531 DATA_DIR=.../data_dir/ \
      .venv/bin/python scripts/budget/cache_attention.py <config.yaml> <checkpoint> <emb_cache_dir> \
      [--layers 17,26,35] [--only name1,name2]
"""

import argparse
import math
import os

import torch
import torch.nn.functional as F
import transformers.models.qwen2_5_vl.modeling_qwen2_5_vl as qwen_mod

from colpali_engine.utils.offline_eval import _unwrap_lastqwen, encode_passages, load_checkpoint_app, make_evaluator

N_META = 64


class AttentionCapture:
    def __init__(self, model, layers):
        self.lm = _unwrap_lastqwen(model)
        assert self.lm.num_doc_prompt_tokens == N_META
        self.n_added = self.lm.num_added_tokens  # 16 query-prompt + 64 doc-prompt tokens
        self.n_qprompt = self.n_added - N_META
        self.layers = layers
        self.img, self.other, self.n_img, self.grid, self.meta = {l: [] for l in layers}, {l: [] for l in layers}, [], [], []
        self.max_rel_err = {l: 0.0 for l in layers}
        self._ids = self._grid = None
        self._hooks = []

    def __enter__(self):
        lm, cap = self.lm, self
        orig = lm.inner_forward

        def inner_forward(*args, **kwargs):
            cap._ids = kwargs.get("input_ids")
            cap._grid = kwargs.get("image_grid_thw")
            return orig(*args, **kwargs)

        lm.inner_forward = inner_forward
        for l in self.layers:
            attn = lm.model.layers[l].self_attn
            self._hooks.append(attn.register_forward_hook(self._make_hook(l), with_kwargs=True))
        self._hooks.append(lm.model.norm.register_forward_hook(self._norm_hook))
        return self

    def __exit__(self, *exc):
        for h in self._hooks:
            h.remove()
        del self.lm.inner_forward
        return False

    def _is_doc_batch(self):
        return self._ids is not None and bool((self._ids == self.lm.config.image_token_id).any(dim=1).all())

    @torch.no_grad()
    def _make_hook(self, layer):
        def hook(module, args, kwargs, output):
            if not self._is_doc_batch():
                return
            hs = kwargs["hidden_states"]
            cos, sin = kwargs["position_embeddings"]
            mask = kwargs.get("attention_mask")  # 2D [B, L] (flash path) or None when nothing is padded
            B, L, _ = hs.shape
            hd = module.head_dim
            q = module.q_proj(hs).view(B, L, -1, hd).transpose(1, 2)
            k = module.k_proj(hs).view(B, L, -1, hd).transpose(1, 2)
            v = module.v_proj(hs).view(B, L, -1, hd).transpose(1, 2)
            q, k = qwen_mod.apply_multimodal_rotary_pos_emb(q, k, cos, sin, module.rope_scaling["mrope_section"])
            k = qwen_mod.repeat_kv(k, module.num_key_value_groups)
            v = qwen_mod.repeat_kv(v, module.num_key_value_groups)
            qr = q[:, :, -N_META:].float()  # [B, H, 64, d]
            logits = torch.einsum("bhqd,bhkd->bhqk", qr, k.float()) / math.sqrt(hd)  # [B, H, 64, L]
            keep = torch.ones(B, L, dtype=torch.bool, device=hs.device) if mask is None else mask.bool()
            rows = torch.arange(L - N_META, L, device=hs.device)
            causal = torch.arange(L, device=hs.device)[None, :] <= rows[:, None]  # [64, L]
            allowed = keep[:, None, None, :] & causal[None, None]
            p = torch.softmax(logits.masked_fill(~allowed, float("-inf")), dim=-1)

            # check against the module's own output for these rows
            out = torch.einsum("bhqk,bhkd->bhqd", p, v.float()).transpose(1, 2).reshape(B, N_META, -1)
            mine = module.o_proj(out.to(hs.dtype)).float()
            ref = output[0][:, -N_META:].float()
            rel = ((mine - ref).norm() / ref.norm()).item()
            self.max_rel_err[layer] = max(self.max_rel_err[layer], rel)

            pm = p.mean(dim=1)  # head average [B, 64, L]
            ids = self._ids
            is_img = ids == self.lm.config.image_token_id
            is_q = torch.zeros_like(is_img)
            is_q[:, L - self.n_added : L - N_META] = True
            is_meta = torch.zeros_like(is_img)
            is_meta[:, L - N_META :] = True
            is_doc = keep & ~is_img & ~is_q & ~is_meta
            other = torch.stack([(pm * m[:, None].float()).sum(-1) for m in (is_img, is_doc, is_q, is_meta)], dim=-1)
            self.other[layer].append(other.cpu())
            for b in range(B):
                self.img[layer].append(pm[b][:, is_img[b]].to("cpu", torch.float16))
            if layer == self.layers[0]:
                g = self._grid  # [B, 3] (t, h, w) in vision patches; merged grid is h/2 x w/2
                m = self.lm.visual.config.spatial_merge_size
                for b in range(B):
                    n = int(is_img[b].sum())
                    t, h, w = (int(x) for x in g[b])
                    assert t * (h // m) * (w // m) == n, (g[b], n)
                    self.n_img.append(n)
                    self.grid.append((h // m, w // m))

        return hook

    @torch.no_grad()
    def _norm_hook(self, module, args, output):
        if self._is_doc_batch():
            self.meta.append(F.normalize(output[:, -N_META:].float(), dim=-1).cpu())

    def result(self):
        P = max(self.n_img)
        res = {"n_img": torch.tensor(self.n_img), "grid": torch.tensor(self.grid), "layers": self.layers,
               "img": {}, "other": {}, "max_rel_err": self.max_rel_err}
        for l in self.layers:
            out = torch.zeros(len(self.img[l]), N_META, P, dtype=torch.float16)
            for i, a in enumerate(self.img[l]):
                out[i, :, : a.size(1)] = a
            res["img"][l] = out
            res["other"][l] = torch.cat(self.other[l])
        return res, torch.cat(self.meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("checkpoint")
    ap.add_argument("emb_cache")
    ap.add_argument("--layers", default="17,26,35")
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",")]

    app = load_checkpoint_app(args.config, args.checkpoint)
    ev = make_evaluator(app)
    loaders = dict(app.config.eval_dataset_loader or {})
    loaders.update(app.config.eval_dataset_loader_v2 or {})
    names = args.only.split(",") if args.only else list(loaders)
    os.makedirs(os.path.join(args.emb_cache, "vidore_attn"), exist_ok=True)
    for name in names:
        path = os.path.join(args.emb_cache, "vidore_attn", f"{name}.pt")
        if os.path.exists(path):
            print(f"skip {name} (cached)", flush=True)
            continue
        corpus = loaders[name]()["corpus"]
        with AttentionCapture(app.model, layers) as cap:
            p_emb = encode_passages(ev, corpus, app.config.vidore_eval_batch_size)
        res, meta = cap.result()
        cached = torch.load(os.path.join(args.emb_cache, "vidore", f"{name}.pt"))["p_emb"].float()
        assert meta.shape == cached.shape == p_emb.shape, (meta.shape, cached.shape, p_emb.shape)
        d_cache = (p_emb.float() - cached).abs().max().item()
        d_order = (meta - p_emb.float()).abs().max().item()  # captured rows are in dataset order
        errs = {l: round(e, 5) for l, e in res["max_rel_err"].items()}
        print(f"{name}: {tuple(res['img'][layers[0]].shape)} | max |p_emb - cache| {d_cache:.2e} | "
              f"max |captured - p_emb| {d_order:.2e} | recompute rel err {errs}", flush=True)
        assert d_cache < 2e-2 and d_order < 2e-2, "order / embedding mismatch"
        assert max(errs.values()) < 5e-2, "recomputed attention does not reproduce the module output"
        torch.save(res, path + ".tmp")
        os.replace(path + ".tmp", path)


if __name__ == "__main__":
    main()
