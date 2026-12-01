"""Statistiques émotion × genre et émotion × personnage principal sur MELD.

Sorties dans data/demographics/ :
  - emotion_by_gender.csv          effectifs et % par split
  - emotion_by_main_character.csv  effectifs par split et personnage principal
  - main_character_share_by_class.csv  part de chaque personnage principal dans chaque classe
  - chi2_emotion_gender.csv        χ² d'indépendance émotion × genre (female/male), V de Cramér
  - test_group_sizes.csv           effectifs test par genre et par classe (puissance statistique)

Usage : python -I scripts/demographics/meld_gender_stats.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT = ROOT / "data" / "raw" / "meld", ROOT / "data" / "demographics"
MAIN6 = ["Joey", "Ross", "Chandler", "Rachel", "Phoebe", "Monica"]
EMO = ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]


def main():
    g = pd.read_csv(OUT / "meld_speaker_gender.csv")[["speaker", "gender"]]
    d = pd.concat([pd.read_csv(RAW / f"{s}_sent_emo.csv").assign(split=s) for s in ("train", "dev", "test")])
    d = d.merge(g, left_on="Speaker", right_on="speaker", how="left")
    splits = ["train", "dev", "test", "all"]

    def sub(s):
        return d if s == "all" else d[d.split == s]

    # 1. émotion × genre
    rows = []
    for s in splits:
        ct = pd.crosstab(sub(s).gender, sub(s).Emotion).reindex(columns=EMO, fill_value=0)
        for gen, r in ct.iterrows():
            tot = r.sum()
            rows.append({"split": s, "gender": gen, "n": int(tot),
                         **{e: int(r[e]) for e in EMO}, **{f"%{e}": round(100 * r[e] / tot, 2) for e in EMO}})
    pd.DataFrame(rows).to_csv(OUT / "emotion_by_gender.csv", index=False)

    # 2. χ² émotion × genre (female vs male seulement)
    chi = []
    for s in splits:
        x = sub(s)[sub(s).gender.isin(["female", "male"])]
        ct = pd.crosstab(x.gender, x.Emotion).reindex(columns=EMO, fill_value=0)
        c2, p, dof, _ = chi2_contingency(ct)
        v = np.sqrt(c2 / (ct.values.sum() * (min(ct.shape) - 1)))
        chi.append({"split": s, "n": int(ct.values.sum()), "chi2": round(c2, 2), "dof": dof, "p": p, "cramers_v": round(v, 4)})
        # même test restreint aux 6 personnages principaux, et à l'intérieur de chaque genre (personnage × émotion)
        m = x[x.Speaker.isin(MAIN6)]
        ct6 = pd.crosstab(m.gender, m.Emotion).reindex(columns=EMO, fill_value=0)
        c2, p, dof, _ = chi2_contingency(ct6)
        chi.append({"split": s + "_main6_gender", "n": int(ct6.values.sum()), "chi2": round(c2, 2), "dof": dof, "p": p,
                    "cramers_v": round(np.sqrt(c2 / ct6.values.sum()), 4)})
        for gen in ("female", "male"):
            mm = m[m.gender == gen]
            ctc = pd.crosstab(mm.Speaker, mm.Emotion).reindex(columns=EMO, fill_value=0)
            c2, p, dof, _ = chi2_contingency(ctc)
            chi.append({"split": f"{s}_within_{gen}_character", "n": int(ctc.values.sum()), "chi2": round(c2, 2),
                        "dof": dof, "p": p, "cramers_v": round(np.sqrt(c2 / (ctc.values.sum() * (min(ctc.shape) - 1))), 4)})
    pd.DataFrame(chi).to_csv(OUT / "chi2_emotion_gender.csv", index=False)

    # 3. émotion × personnage principal, et part de chaque personnage par classe
    rows, share = [], []
    for s in splits:
        x = sub(s).copy()
        x["who"] = np.where(x.Speaker.isin(MAIN6), x.Speaker, "other")
        ct = pd.crosstab(x.who, x.Emotion).reindex(columns=EMO, fill_value=0)
        for who, r in ct.iterrows():
            rows.append({"split": s, "character": who, "n": int(r.sum()), **{e: int(r[e]) for e in EMO}})
        sh = (ct / ct.sum(axis=0) * 100).round(2)
        for who, r in sh.iterrows():
            share.append({"split": s, "character": who, **{e: r[e] for e in EMO}})
    pd.DataFrame(rows).to_csv(OUT / "emotion_by_main_character.csv", index=False)
    pd.DataFrame(share).to_csv(OUT / "main_character_share_by_class.csv", index=False)

    # 4. effectifs test par genre × classe
    t = sub("test")
    pd.crosstab(t.gender, t.Emotion).reindex(columns=EMO, fill_value=0).to_csv(OUT / "test_group_sizes.csv")

    pd.set_option("display.width", 200)
    print(pd.read_csv(OUT / "emotion_by_gender.csv").query("split=='all'")[["gender", "n"] + [f"%{e}" for e in EMO]].to_string(index=False))
    print(pd.read_csv(OUT / "chi2_emotion_gender.csv").to_string(index=False))
    print(pd.read_csv(OUT / "main_character_share_by_class.csv").query("split=='test'").to_string(index=False))
    print(pd.read_csv(OUT / "test_group_sizes.csv").to_string(index=False))


if __name__ == "__main__":
    main()
