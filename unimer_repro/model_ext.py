"""Poolings supplémentaires (ajouts rétrocompatibles ; model.py reste inchangé).

- PrototypePoolingT10 : éq. 3-6 avec la configuration du tableau 10 (proj_dim, goulot du MLP, Xavier).
- MultiHeadAttentionPooling : pooling multi-têtes « standard » (H têtes libres, sorties moyennées),
  c'est-à-dire l'ablation « w/o Proto Pool » la plus plausible.
- AnchoredPrototypePooling : la tête k ne produit QUE le logit de la classe k (ancrage réel).

Remarque : une variante multi-têtes à capacité strictement égale (H=K têtes libres, sorties
concaténées, même MLP) est mathématiquement IDENTIQUE à PrototypePoolingT10 : rien dans les
éq. 3-6 ne lie la tête k à la classe k. C'est pourquoi l'ablation utilise la moyenne des têtes.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import NEG, MeanPooling


def _xavier(module: nn.Module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)


class _HeadAttention(nn.Module):
    """Énergies e_t^(h) = q_h · tanh(W_h h_t + b_h), puis softmax sur les tokens non masqués."""

    def __init__(self, hidden_dim: int, n_heads: int, proj_dim: int):
        super().__init__()
        self.W_h = nn.Linear(hidden_dim, proj_dim)
        self.queries = nn.Parameter(torch.randn(n_heads, proj_dim) * 0.02)

    def forward(self, H, mask):
        proj = torch.tanh(self.W_h(H))                                        # (B, T, p)
        energy = torch.einsum("btp,hp->bht", proj, self.queries)              # (B, H, T)
        energy = energy.masked_fill(mask.unsqueeze(1) == 0, NEG)
        alpha = F.softmax(energy, dim=-1)
        return torch.einsum("bht,btd->bhd", alpha, H), alpha                  # (B, H, d)


class PrototypePoolingT10(nn.Module):
    """UniMER : K têtes (prototypes), concaténation, MLP K·d -> mlp_hidden -> d."""

    def __init__(self, hidden_dim, num_classes, proj_dim=256, mlp_hidden=256, dropout=0.3, xavier=True, **_):
        super().__init__()
        self.att = _HeadAttention(hidden_dim, num_classes, proj_dim)
        self.mlp = nn.Sequential(nn.Linear(num_classes * hidden_dim, mlp_hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(mlp_hidden, hidden_dim))
        self.out_dim = hidden_dim
        if xavier:
            _xavier(self)

    @property
    def prototypes(self):
        return self.att.queries

    def forward(self, H, mask):
        ctx, alpha = self.att(H, mask)
        return self.mlp(ctx.flatten(1)), alpha


class MultiHeadAttentionPooling(nn.Module):
    """Ablation : H têtes libres, sorties MOYENNÉES, MLP d -> mlp_hidden -> d."""

    def __init__(self, hidden_dim, num_classes, n_heads=None, proj_dim=256, mlp_hidden=256, dropout=0.3,
                 xavier=True, **_):
        super().__init__()
        self.att = _HeadAttention(hidden_dim, n_heads or num_classes, proj_dim)
        self.mlp = nn.Sequential(nn.Linear(hidden_dim, mlp_hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(mlp_hidden, hidden_dim))
        self.out_dim = hidden_dim
        if xavier:
            _xavier(self)

    def forward(self, H, mask):
        ctx, alpha = self.att(H, mask)
        return self.mlp(ctx.mean(1)), alpha


class AnchoredPrototypePooling(nn.Module):
    """Ancrage réel : logit_k = u_k · GELU(W c_k + b) ; renvoie directement les logits."""

    returns_logits = True

    def __init__(self, hidden_dim, num_classes, proj_dim=256, mlp_hidden=256, dropout=0.3, xavier=True, **_):
        super().__init__()
        self.att = _HeadAttention(hidden_dim, num_classes, proj_dim)
        self.shared = nn.Sequential(nn.Linear(hidden_dim, mlp_hidden), nn.GELU(), nn.Dropout(dropout))
        self.u = nn.Parameter(torch.randn(num_classes, mlp_hidden) * 0.02)
        self.b = nn.Parameter(torch.zeros(num_classes))
        self.out_dim = num_classes
        if xavier:
            _xavier(self)

    def forward(self, H, mask):
        ctx, alpha = self.att(H, mask)                                        # (B, K, d)
        z = self.shared(ctx)                                                  # (B, K, m)
        return (z * self.u).sum(-1) + self.b, alpha                           # (B, K)


EXT_POOLINGS = {"mean": MeanPooling, "prototype": PrototypePoolingT10,
                "multihead": MultiHeadAttentionPooling, "anchored": AnchoredPrototypePooling}


class EmotionClassifierExt(nn.Module):
    def __init__(self, backbone, hidden, num_classes=7, pooling="prototype", **pool_kw):
        super().__init__()
        self.backbone = backbone
        self.pool = EXT_POOLINGS[pooling](hidden_dim=hidden, num_classes=num_classes, **pool_kw)
        self.direct = getattr(self.pool, "returns_logits", False)
        self.head = nn.Identity() if self.direct else nn.Linear(self.pool.out_dim, num_classes)

    def forward(self, input_ids, attention_mask):
        H = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.float()
        pooled, alpha = self.pool(H, attention_mask)
        return self.head(pooled), alpha
