"""Poolings (moyenne, une tête, prototypes de classe) et classifieur complet."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e4  # valeur de masquage du remplissage (sûre en float16/float32)


class MeanPooling(nn.Module):
    """Moyenne des états cachés sur les vrais tokens."""

    def __init__(self, hidden_dim: int, **_):
        super().__init__()
        self.out_dim = hidden_dim

    def forward(self, H, mask):
        m = mask.unsqueeze(-1).to(H.dtype)
        pooled = (H * m).sum(1) / m.sum(1).clamp_min(1.0)
        alpha = (m.squeeze(-1) / m.sum(1).clamp_min(1.0)).unsqueeze(1)
        return pooled, alpha


class SingleHeadAttentionPooling(nn.Module):
    """Référence « w/o Proto Pool » : une seule requête d'attention partagée."""

    def __init__(self, hidden_dim: int, proj_dim: int = 64, **_):
        super().__init__()
        self.W_h = nn.Linear(hidden_dim, proj_dim)
        self.query = nn.Parameter(torch.randn(proj_dim) * 0.02)
        self.out_dim = hidden_dim

    def forward(self, H, mask):
        proj = torch.tanh(self.W_h(H))                       # (B, T, p)
        energy = (proj @ self.query).masked_fill(mask == 0, NEG)
        alpha = F.softmax(energy, dim=-1).unsqueeze(1)       # (B, 1, T)
        return torch.einsum("bkt,btd->bkd", alpha, H).squeeze(1), alpha


class PrototypeAttentionPooling(nn.Module):
    """Éq. 3-6 : une tête d'attention par classe, pilotée par un prototype appris p_k."""

    def __init__(self, hidden_dim: int, num_classes: int, proj_dim: int = 64, dropout: float = 0.3, **_):
        super().__init__()
        self.W_h = nn.Linear(hidden_dim, proj_dim)                                   # éq. 3
        self.prototypes = nn.Parameter(torch.randn(num_classes, proj_dim) * 0.02)    # p_k
        self.mlp = nn.Sequential(                                                    # éq. 6
            nn.Linear(num_classes * hidden_dim, hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim),
        )
        self.out_dim = hidden_dim

    def forward(self, H, mask):
        proj = torch.tanh(self.W_h(H))                                               # (B, T, p)
        energy = torch.einsum("btp,kp->bkt", proj, self.prototypes)                  # (B, K, T)
        energy = energy.masked_fill(mask.unsqueeze(1) == 0, NEG)
        alpha = F.softmax(energy, dim=-1)                                            # éq. 4
        context = torch.einsum("bkt,btd->bkd", alpha, H)                             # éq. 5
        return self.mlp(context.flatten(1)), alpha                                   # éq. 6


POOLINGS = {"mean": MeanPooling, "single": SingleHeadAttentionPooling, "prototype": PrototypeAttentionPooling}


class EmotionClassifier(nn.Module):
    def __init__(self, backbone, hidden: int, num_classes: int = 7, pooling: str = "prototype", proj_dim: int = 64):
        super().__init__()
        self.backbone = backbone
        self.pool = POOLINGS[pooling](hidden_dim=hidden, num_classes=num_classes, proj_dim=proj_dim)
        self.head = nn.Linear(self.pool.out_dim, num_classes)                        # W_c s + b_c

    def forward(self, input_ids, attention_mask):
        H = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.float()
        pooled, alpha = self.pool(H, attention_mask)
        return self.head(pooled), alpha
