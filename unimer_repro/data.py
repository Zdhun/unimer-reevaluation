"""Chargement des données et construction de l'entrée `[CTX] ... [UTT] ... [SEP]` (éq. 1 de l'article)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MELD_DIR = ROOT / "data" / "raw" / "meld"

# Ordre des étiquettes du notebook CPU (UniMER_CPU_demo_FR.ipynb)
LABELS = ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}


def load_meld(split: str) -> pd.DataFrame:
    """Charge un découpage de MELD (train, dev ou test) depuis la copie locale."""
    df = pd.read_csv(MELD_DIR / f"{split}_sent_emo.csv", encoding="utf-8")
    # MELD contient des apostrophes mal encodées (cp1252 -> utf-8) : on les répare.
    df["Utterance"] = df["Utterance"].astype(str).str.replace("\u0092", "'").str.replace("\u0091", "'")
    return df


def make_subset(df: pd.DataFrame, n: int | None, seed: int = 42) -> pd.DataFrame:
    """Échantillon aléatoire de n lignes, graine fixe, déséquilibre naturel conservé."""
    if n is None or n >= len(df):
        return df.reset_index(drop=True)
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


def build_inputs(df_full: pd.DataFrame, df_sub: pd.DataFrame, context_size: int = 3,
                 with_speaker: bool = False) -> list[str]:
    """Pour chaque énoncé de df_sub, ajoute les `context_size` énoncés précédents du même dialogue.

    Le contexte est cherché dans le découpage complet (comme dans le notebook CPU),
    pas seulement dans le sous-ensemble.
    """
    full = df_full.sort_values(["Dialogue_ID", "Utterance_ID"]).reset_index(drop=True)
    key = {(d, u): i for i, (d, u) in enumerate(zip(full["Dialogue_ID"], full["Utterance_ID"]))}
    dia = full["Dialogue_ID"].to_numpy()
    utt = full["Utterance"].astype(str).to_numpy()
    spk = full["Speaker"].astype(str).to_numpy()

    def fmt(j: int) -> str:
        return f"{spk[j]}: {utt[j]}" if with_speaker else utt[j]

    texts = []
    for d, u in zip(df_sub["Dialogue_ID"], df_sub["Utterance_ID"]):
        i = key[(d, u)]
        ctx = [fmt(j) for j in range(max(0, i - context_size), i) if dia[j] == d]
        ctx_text = " ".join(ctx) if ctx else "none"
        texts.append(f"[CTX] {ctx_text} [UTT] {fmt(i)} [SEP]")
    return texts


def labels_of(df: pd.DataFrame) -> np.ndarray:
    return np.array([LABEL2ID[e] for e in df["Emotion"]])


def meld_split(split: str, n: int | None, context_size: int, seed: int = 42,
               with_speaker: bool = False):
    """Renvoie (textes, étiquettes, DataFrame du sous-ensemble) pour un découpage MELD."""
    full = load_meld(split)
    sub = make_subset(full, n, seed)
    return build_inputs(full, sub, context_size, with_speaker), labels_of(sub), sub
