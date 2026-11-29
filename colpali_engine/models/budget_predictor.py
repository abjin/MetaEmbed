"""Per-document token budget predictor.

Given a document's Meta Token embeddings (all 64 vectors, computed at index time), predict for
each candidate budget b in {1, 4, 8, 16} the probability that keeping only the first b vectors
is enough (the document keeps the rank it would have with all 64). The index then keeps the
smallest budget whose probability clears a threshold tau, or all 64.
"""

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

PRED_BUDGETS = (1, 4, 8, 16)  # budgets with a "sufficient?" output; 64 is the fallback
ALL_BUDGETS = PRED_BUDGETS + (64,)


def coverage_features(doc: torch.Tensor, center: torch.Tensor, budgets: Sequence[int] = PRED_BUDGETS) -> torch.Tensor:
    """How well the first r tokens stand in for all tokens: for each r, the mean over all tokens j
    of max_{i<r} cos(t_j, t_i). Computed on the raw vectors and after removing the corpus mean
    (embeddings share a large common component). doc: [B, L, D] -> [B, 2 * len(budgets)]."""
    feats = []
    for x in (doc.float(), doc.float() - center):
        x = F.normalize(x, dim=-1)
        sim = x @ x.transpose(1, 2)  # [B, L, L]
        for r in budgets:
            feats.append(sim[:, :, :r].amax(dim=2).mean(dim=1))
    return torch.stack(feats, dim=1)


def visual_extra(feats: torch.Tensor, n_img: torch.Tensor) -> torch.Tensor:
    """Page-level inputs from the image tokens: pooled hidden states [N, 4, H] (last-layer mean/max,
    middle-layer mean/max) and the number of image tokens -> [N, 4 * H + 1]."""
    return torch.cat([feats.float().flatten(1), torch.log(n_img.float()).unsqueeze(1)], dim=1)


class BudgetPredictor(nn.Module):
    def __init__(
        self,
        dim: int = 2048,
        hidden: int = 256,
        num_tokens: int = 64,
        nhead: int = 4,
        num_layers: int = 1,
        dropout: float = 0.1,
        extra_dim: int = 0,
    ):
        super().__init__()
        self.config = dict(dim=dim, hidden=hidden, num_tokens=num_tokens, nhead=nhead,
                           num_layers=num_layers, dropout=dropout, extra_dim=extra_dim)
        self.register_buffer("center", torch.zeros(dim))  # corpus-mean token vector (set from data)
        self.inp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden))
        self.pos = nn.Parameter(torch.zeros(num_tokens, hidden))
        layer = nn.TransformerEncoderLayer(hidden, nhead, 4 * hidden, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.pool_query = nn.Parameter(torch.randn(hidden) * 0.02)
        # optional page-level inputs (visual_extra): their own normalisation + projection
        self.extra_proj = (
            nn.Sequential(nn.LayerNorm(extra_dim), nn.Linear(extra_dim, hidden), nn.GELU(), nn.Dropout(dropout))
            if extra_dim else None
        )
        n_in = hidden + 2 * len(PRED_BUDGETS) + (hidden if extra_dim else 0)
        self.head = nn.Sequential(
            nn.LayerNorm(n_in),
            nn.Linear(n_in, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, len(PRED_BUDGETS)),
        )

    def forward(self, doc: torch.Tensor, extra: torch.Tensor = None) -> torch.Tensor:
        """doc: [B, 64, D] Meta Token embeddings (+ extra: [B, extra_dim] page-level inputs when the
        model was built with extra_dim) -> [B, 4] logits of P(budget b is sufficient)."""
        cov = coverage_features(doc, self.center)
        h = self.encoder(self.inp(doc.float() - self.center) + self.pos)
        attn = torch.softmax(h @ self.pool_query / math.sqrt(h.size(-1)), dim=1)
        parts = [(attn.unsqueeze(-1) * h).sum(dim=1), cov]
        if self.extra_proj is not None:
            parts.append(self.extra_proj(extra.float()))
        return self.head(torch.cat(parts, dim=-1))

    @torch.no_grad()
    def sufficiency(self, doc: torch.Tensor, extra: torch.Tensor = None, batch_size: int = 512) -> torch.Tensor:
        """[N, 64, D] (+ [N, extra_dim]) -> [N, 4] probabilities, made non-decreasing in b (a budget
        that suffices keeps sufficing when more tokens are kept)."""
        dev = self.center.device
        out = []
        for i in range(0, doc.size(0), batch_size):
            e = extra[i : i + batch_size].to(dev) if extra is not None else None
            out.append(torch.sigmoid(self(doc[i : i + batch_size].to(dev), e)).cpu())
        return torch.cat(out).cummax(dim=1).values


def choose_budgets(probs: torch.Tensor, tau: float) -> torch.Tensor:
    """Smallest budget whose sufficiency probability is >= tau, else 64. probs: [N, 4] -> [N]."""
    ok = probs >= tau
    first = torch.where(ok.any(dim=1), ok.float().argmax(dim=1), torch.full((probs.size(0),), len(PRED_BUDGETS)))
    return torch.tensor(ALL_BUDGETS)[first]
