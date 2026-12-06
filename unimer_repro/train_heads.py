"""Niveau A : entraîne une tête de pooling + classifieur sur des états cachés gelés (cache_features.py).

Grille visée : modèles (Q1) × jeux (Q2) × groupes démographiques (Q3) × poolings × pertes × graines.

Pertes :
  unimer : CE pondérée (nombre effectif, β=0,9999) + lissage 0,15 + λ·KL(p‖U), λ=0,02 (article, éq. 7)
  ce     : entropie croisée simple
  wce    : CE pondérée seule
  la     : logit adjustment (Menon et al., 2021) : CE sur z + τ·log π pendant l'entraînement, z seul au test

Exemple :
    python -m unimer_repro.train_heads --model gemma-3-1b-it --dataset meld --pooling prototype --loss unimer
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cache_features import CACHE
from .data import LABELS, ROOT
from .loss_metrics import UniMERLoss, effective_number_weights, scores
from .model_ext import EXT_POOLINGS, MultiHeadAttentionPooling
from .train import pick_device, set_seed

K = len(LABELS)


class LastToken(nn.Module):
    """Dernier token non masqué (résumé naturel d'un modèle causal)."""

    def __init__(self, hidden_dim, **_):
        super().__init__()
        self.out_dim = hidden_dim

    def forward(self, H, mask):
        last = mask.sum(1).long() - 1
        return H[torch.arange(H.size(0), device=H.device), last], None


class SingleHead(MultiHeadAttentionPooling):
    def __init__(self, hidden_dim, num_classes, **kw):
        super().__init__(hidden_dim, num_classes, n_heads=1, **kw)


class MeanMLP(nn.Module):
    """Moyenne + le même MLP d -> 256 -> d que les poolings à attention (contrôle de capacité)."""

    def __init__(self, hidden_dim, mlp_hidden=256, dropout=0.3, **_):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(hidden_dim, mlp_hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(mlp_hidden, hidden_dim))
        self.out_dim = hidden_dim

    def forward(self, H, mask):
        m = mask.unsqueeze(-1).to(H.dtype)
        return self.mlp((H * m).sum(1) / m.sum(1).clamp_min(1.0)), None


POOLINGS = {**EXT_POOLINGS, "last": LastToken, "single": SingleHead, "meanmlp": MeanMLP}


class Head(nn.Module):
    def __init__(self, hidden, pooling, proj_dim=256, mlp_hidden=256, dropout=0.3):
        super().__init__()
        self.pool = POOLINGS[pooling](hidden_dim=hidden, num_classes=K, proj_dim=proj_dim,
                                      mlp_hidden=mlp_hidden, dropout=dropout)
        self.direct = getattr(self.pool, "returns_logits", False)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Identity() if self.direct else nn.Linear(self.pool.out_dim, K)

    def forward(self, H, mask):
        z, _ = self.pool(H, mask)
        return z if self.direct else self.out(self.drop(z))


def meld_gender() -> dict:
    import csv
    with open(ROOT / "data" / "demographics" / "meld_speaker_gender.csv", encoding="utf-8") as f:
        return {r["speaker"]: r["gender"] for r in csv.DictReader(f) if r["gender"] in ("male", "female")}


class Split:
    """Un split en cache, gardé sur le périphérique ; les lots sont reconstitués par indexation."""

    def __init__(self, model, dataset, split, device, stats=None):
        d = CACHE / model / dataset / split
        self.meta = [json.loads(line) for line in open(d / "meta.jsonl", encoding="utf-8")]
        if dataset == "meld":   # genre annoté à part (data/demographics), joint par nom de locuteur
            g = meld_gender()
            for r in self.meta:
                r["speaker_gender"] = g.get(r.get("speaker"))
        self.y = np.load(d / "labels.npy")
        self.off = np.load(d / "offsets.npy")
        feats = torch.from_numpy(np.load(d / "feats.npy"))
        if stats is None:   # standardisation par dimension, estimée sur les tokens du train
            f = feats[torch.randperm(len(feats), generator=torch.Generator().manual_seed(0))[:200_000]].float()   # tirage fixe : indépendant de l'ordre des runs
            stats = (f.mean(0), f.std(0).clamp_min(1e-3))
        self.stats = stats
        self.feats = ((feats.float() - stats[0]) / stats[1]).half().to(device)
        self.device = device

    def subset(self, idx):
        new = copy.copy(self)
        idx = np.asarray(idx)
        new.y, new.meta = self.y[idx], [self.meta[i] for i in idx]
        new.starts, new.lens = self.starts[idx], self.lens[idx]
        return new

    def prepare(self):
        self.starts, self.lens = self.off[:-1], np.diff(self.off)
        return self

    def batch(self, b):
        st = torch.as_tensor(self.starts[b], device=self.device)
        ln = torch.as_tensor(self.lens[b], device=self.device)
        T = int(ln.max())
        ar = torch.arange(T, device=self.device)
        mask = ar[None] < ln[:, None]
        idx = torch.where(mask, st[:, None] + ar[None], st[:, None])
        return self.feats[idx].float(), mask.long()


@torch.no_grad()
def predict(head, S, bs=128):
    head.eval()
    out = []
    for i in range(0, len(S.y), bs):
        H, m = S.batch(np.arange(i, min(i + bs, len(S.y))))
        out.append(head(H, m).float().cpu())
    head.train()
    return torch.cat(out).numpy()


def group_filter(meta, spec):
    if not spec:
        return np.arange(len(meta))
    k, v = spec.split("=")
    return np.array([i for i, r in enumerate(meta) if str(r.get(k)) == v])


_LOADED: dict = {}


def load_splits(model, dataset, device):
    """Garde en mémoire le dernier couple (modèle, jeu) chargé."""
    key = (model, dataset)
    if key not in _LOADED:
        _LOADED.clear()
        if device.type == "mps":
            torch.mps.empty_cache()
        tr = Split(model, dataset, "train", device).prepare()
        _LOADED[key] = (tr, Split(model, dataset, "dev", device, tr.stats).prepare(),
                        Split(model, dataset, "test", device, tr.stats).prepare())
    return _LOADED[key]


def run(a):
    set_seed(a.seed)
    device = pick_device(a.device)
    t0 = time.time()
    tr, dv, te = load_splits(a.model, a.dataset, device)
    set_seed(a.seed)   # le chargement (fait une seule fois par backbone × jeu) ne doit pas décaler l'aléa du run
    sel = group_filter(tr.meta, a.train_group)
    if a.train_n and len(sel) > a.train_n:
        sel = np.sort(np.random.default_rng(a.subsample_seed).permutation(sel)[:a.train_n])
    tr = tr.subset(sel)
    if a.dev_group:
        dv = dv.subset(group_filter(dv.meta, a.dev_group))
    hidden = tr.feats.shape[1]
    counts = np.bincount(tr.y, minlength=K)
    present = counts > 0

    head = Head(hidden, a.pooling, a.proj_dim, a.mlp_hidden, a.dropout).to(device)
    if a.loss == "unimer":
        crit = UniMERLoss(effective_number_weights(counts, a.beta), 0.15, 0.02)
    elif a.loss == "wce":
        crit = UniMERLoss(effective_number_weights(counts, a.beta), 0.0, 0.0)
    else:
        crit = UniMERLoss(None, 0.0, 0.0)
    crit = crit.to(device)
    log_prior = torch.as_tensor(np.log(np.maximum(counts, 1) / counts.sum()), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.01)
    rng = np.random.default_rng(a.seed)
    best, bad, hist = {"mf1": -1, "ep": 0, "state": None}, 0, []
    for ep in range(1, a.epochs + 1):
        perm = rng.permutation(len(tr.y))
        for i in range(0, len(perm), a.bs):
            b = perm[i:i + a.bs]
            H, m = tr.batch(b)
            z = head(H, m)
            if a.loss == "la":
                z = z + a.tau * log_prior
            loss = crit(z, torch.as_tensor(tr.y[b], device=device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
        s = scores(dv.y, predict(head, dv).argmax(1))
        hist.append({"ep": ep, "dev_mf1": s["mf1"], "dev_acc": s["acc"]})
        if s["mf1"] > best["mf1"]:
            best = {"mf1": s["mf1"], "ep": ep, "state": {k: v.clone() for k, v in head.state_dict().items()}}
            bad = 0
        else:
            bad += 1
            if bad >= a.patience:
                break
    head.load_state_dict(best["state"])
    lg = predict(head, te)
    pred = lg.argmax(1)
    res = {"config": {k: (Path(v).name if k == "out" else v) for k, v in vars(a).items()}, "train_counts": counts.tolist(), "n_train": int(len(tr.y)),
           "head_params": sum(p.numel() for p in head.parameters()), "hidden": hidden,
           "best_ep": best["ep"], "history": hist, "dev_mf1": best["mf1"],
           "labels_present": [LABELS[i] for i in range(K) if present[i]],
           **scores(te.y, pred), "y_true": te.y.tolist(), "y_pred": pred.tolist(),
           "test_logits": np.round(lg, 3).tolist(), "seconds": time.time() - t0}
    out = out_path(a)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    print(f"{a.model} {a.dataset} {a.pooling:9s} {a.loss:6s} {out.stem}: mF1={res['mf1']:.4f} "
          f"acc={res['acc']:.4f} ep={best['ep']} ({res['seconds']:.0f}s)", flush=True)
    return res


def out_path(a) -> Path:
    tag = f"_{a.train_group.replace('=', '-')}" if a.train_group else ""
    tag += f"_n{a.train_n}-{a.subsample_seed}" if a.train_n else ""
    tag += f"_b{a.beta:g}" if a.beta != 0.9999 else ""          # variantes (hors grille principale)
    tag += f"_h{a.mlp_hidden}" if a.mlp_hidden != 256 else ""
    return Path(a.out) / a.model / a.dataset / f"{a.pooling}_{a.loss}{tag}_s{a.seed}.json"


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="nom court du dossier de cache, ex. gemma-3-1b-it")
    p.add_argument("--dataset", required=True)
    p.add_argument("--pooling", default="prototype", choices=list(POOLINGS))
    p.add_argument("--loss", default="unimer", choices=["unimer", "ce", "wce", "la"])
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.9999)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--proj-dim", type=int, default=256)
    p.add_argument("--mlp-hidden", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--train-group", default="", help="ex. speaker_gender=female")
    p.add_argument("--dev-group", default="")
    p.add_argument("--train-n", type=int, default=0, help="taille fixe du train (comparaisons à effectif égal)")
    p.add_argument("--subsample-seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=str(ROOT / "results" / "tierA"))
    return p


def main():
    """Un run, ou une liste de runs (--jobs fichier, une ligne d'arguments par run, ordre conseillé :
    groupé par modèle et jeu pour ne charger chaque cache qu'une fois). Les runs déjà faits sont sautés."""
    import shlex
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == "--jobs":
        for line in open(sys.argv[2]):
            if line.strip() and not line.startswith("#"):
                a = parser().parse_args(shlex.split(line))
                if not out_path(a).exists():
                    try:
                        run(a)
                    except Exception as e:  # noqa: BLE001 — un run raté ne bloque pas la file
                        print(f"ÉCHEC {line.strip()} : {e!r}", flush=True)
    else:
        run(parser().parse_args())


if __name__ == "__main__":
    main()
