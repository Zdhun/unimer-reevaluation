"""Perte UniMER (éq. 7) et métriques, y compris IC bootstrap et test de permutation apparié."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score


def effective_number_weights(counts, beta: float = 0.9999) -> np.ndarray:
    """Cui et al. (2019) : w_k = (1-β)/(1-β^n_k), normalisés pour une moyenne de 1.

    Une classe absente (n_k = 0) reçoit le poids maximal observé, pour éviter une division par zéro.
    """
    counts = np.asarray(counts, dtype=float)
    w = np.where(counts > 0, (1 - beta) / (1 - beta ** np.maximum(counts, 1)), np.nan)
    w = np.where(np.isnan(w), np.nanmax(w), w)
    return w / w.mean()


class UniMERLoss(nn.Module):
    """L = CE pondérée avec lissage + λ · KL(p || Uniforme)."""

    def __init__(self, class_weights=None, smoothing: float = 0.15, lambda_kl: float = 0.02):
        super().__init__()
        w = None if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float32)
        self.ce = nn.CrossEntropyLoss(weight=w, label_smoothing=smoothing)
        self.lambda_kl = lambda_kl

    def forward(self, logits, targets):
        loss = self.ce(logits, targets)
        if self.lambda_kl:
            logp = F.log_softmax(logits, dim=-1)
            kl = (logp.exp() * (logp + math.log(logits.size(-1)))).sum(-1).mean()
            loss = loss + self.lambda_kl * kl
        return loss


def scores(y_true, y_pred, n_classes: int = 7) -> dict:
    labels = list(range(n_classes))
    return {
        "acc": accuracy_score(y_true, y_pred),
        "wf1": f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0),
        "mf1": f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "per_class_f1": f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0).tolist(),
    }


def bootstrap_ci(y_true, y_pred, metric: str = "mf1", n: int = 1000, seed: int = 0, alpha: float = 0.05):
    """IC bootstrap percentile sur le jeu de test."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    vals = [scores(y_true[idx], y_pred[idx])[metric]
            for idx in (rng.integers(0, len(y_true), len(y_true)) for _ in range(n))]
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def paired_permutation_test(y_true, pred_a, pred_b, metric: str = "mf1", n: int = 2000, seed: int = 0) -> float:
    """p-valeur bilatérale : on échange au hasard les prédictions de A et B exemple par exemple."""
    rng = np.random.default_rng(seed)
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    obs = abs(scores(y_true, pred_a)[metric] - scores(y_true, pred_b)[metric])
    hits = 0
    for _ in range(n):
        swap = rng.random(len(y_true)) < 0.5
        a = np.where(swap, pred_b, pred_a)
        b = np.where(swap, pred_a, pred_b)
        hits += abs(scores(y_true, a)[metric] - scores(y_true, b)[metric]) >= obs
    return (hits + 1) / (n + 1)
