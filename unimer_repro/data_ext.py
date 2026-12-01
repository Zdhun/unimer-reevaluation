"""Chargement générique des jeux normalisés `data/processed/<jeu>/{train,dev,test}.jsonl`."""
from __future__ import annotations

import json

import numpy as np

from .data import LABEL2ID, ROOT

PROCESSED = ROOT / "data" / "processed"


def read_jsonl(dataset: str, split: str) -> list[dict]:
    with open(PROCESSED / dataset / f"{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_split(dataset: str, split: str, context_size: int, with_speaker: bool = False):
    """Renvoie (textes, étiquettes, lignes) ; seuls les énoncés à étiquette Ekman sont gardés comme cibles,
    mais tous les énoncés du dialogue servent de contexte."""
    rows = read_jsonl(dataset, split)
    by_dia: dict[str, list[dict]] = {}
    for r in rows:
        by_dia.setdefault(str(r["dialogue_id"]), []).append(r)
    texts, labels, kept = [], [], []

    def fmt(r):
        return f"{r.get('speaker')}: {r['text']}" if with_speaker else str(r["text"])

    for dia in by_dia.values():
        dia.sort(key=lambda r: r["utt_idx"])
        for i, r in enumerate(dia):
            if r.get("label") not in LABEL2ID:
                continue
            ctx = [fmt(c) for c in dia[max(0, i - context_size):i]]
            texts.append(f"[CTX] {' '.join(ctx) if ctx else 'none'} [UTT] {fmt(r)} [SEP]")
            labels.append(LABEL2ID[r["label"]])
            kept.append(r)
    return texts, np.array(labels), kept
