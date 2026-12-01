"""Puissance statistique : quel écart de macro-F1 entre deux groupes est détectable sur le test MELD ?

On simule un classifieur dont la matrice de confusion est celle rapportée par l'article (Fig. 3, MELD),
on tire des jeux de test aux effectifs réels de chaque genre, et on mesure l'écart-type de la mF1.
Écart minimal détectable (MDE, α=0,05 bilatéral, puissance 80 %) ≈ 2,80 × SE(différence).

Usage : python -I scripts/demographics/power_mf1.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
EMO = ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]
# Fig. 3 de l'article (ordre neu, ang, dis, fea, joy, sad, sur), réordonné vers EMO.
PAPER = {"neutral": [83, 2, 1, 1, 6, 2, 5], "anger": [16, 61, 3, 1, 6, 4, 8], "disgust": [22, 18, 46, 1, 1, 6, 6],
         "fear": [32, 6, 4, 36, 4, 6, 12], "joy": [18, 4, 1, 0, 69, 1, 7], "sadness": [31, 11, 1, 4, 8, 40, 5],
         "surprise": [11, 9, 1, 1, 9, 1, 67]}
PAPER_ORDER = ["neutral", "anger", "disgust", "fear", "joy", "sadness", "surprise"]


def conf_rows():
    M = np.zeros((7, 7))
    for i, e in enumerate(EMO):
        row = np.array(PAPER[e], float)
        M[i] = [row[PAPER_ORDER.index(f)] for f in EMO]
        M[i] /= M[i].sum()
    return M


def sim_mf1(counts, M, rng, n_sim=2000):
    out = []
    y = np.repeat(np.arange(7), counts)
    for _ in range(n_sim):
        yt = rng.choice(y, size=len(y), replace=True)            # incertitude d'échantillonnage du test
        yp = np.array([rng.choice(7, p=M[c]) for c in yt])
        out.append(f1_score(yt, yp, average="macro", labels=list(range(7)), zero_division=0))
    return np.std(out)


def main():
    rng = np.random.default_rng(0)
    M = conf_rows()
    sizes = pd.read_csv(ROOT / "data" / "demographics" / "test_group_sizes.csv", index_col=0)
    rows = []
    se = {}
    for g in ("female", "male"):
        c = sizes.loc[g, EMO].to_numpy(int)
        se[g] = sim_mf1(c, M, rng)
        rows.append({"scenario": f"test MELD, {g} (n={c.sum()})", "se_mf1_pp": 100 * se[g]})
    sd = np.hypot(se["female"], se["male"])
    rows.append({"scenario": "différence female - male (test complet)", "se_mf1_pp": 100 * sd, "mde_80pct_pp": 280 * sd})
    # scénario équilibré : même distribution d'étiquettes, n par groupe
    base = sizes.loc[["female", "male"], EMO].sum().to_numpy(float)
    for n in (300, 600, 1000, 2000, 5000):
        c = np.maximum(1, np.round(base / base.sum() * n)).astype(int)
        s = sim_mf1(c, M, rng, 1000)
        rows.append({"scenario": f"groupe équilibré n={n} par groupe", "se_mf1_pp": 100 * s,
                     "mde_80pct_pp": 280 * np.sqrt(2) * s})
    df = pd.DataFrame(rows).round(2)
    df.to_csv(ROOT / "data" / "demographics" / "power_mf1.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
