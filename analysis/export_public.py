"""Exporte les fichiers légers qui permettent d'exécuter le notebook sans données ni caches.

- results/public/test_groups_<jeu>.csv : genre / âge du locuteur de chaque énoncé de test (même ordre que les
  prédictions), pour l'analyse Q3. Aucun texte, aucune étiquette d'émotion.
- results/public/akace_runs.csv : métriques agrégées des runs AkaCE (les y_true / y_pred ne sont pas
  redistribuables, seuls les scores le sont).

    .venv/bin/python analysis/export_public.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis"))
import tierA_summary as ts  # noqa: E402

OUT = ROOT / "results" / "public"
OUT.mkdir(parents=True, exist_ok=True)

# 1) groupes démographiques du test (identiques pour tous les backbones : vérifié par md5 des meta.jsonl)
for ds in ["meld", "m3ed"]:
    src = next((p for p in sorted((ROOT / "cache" / "features").glob(f"*/{ds}/test/meta.jsonl"))), None)
    if src is None:
        print("cache absent pour", ds); continue
    meta = ts.group_meta(src.parent.parent.parent.name, ds)
    meta["speaker_id"] = pd.factorize(meta["speaker"])[0]   # identifiant anonyme (bootstrap par locuteur)
    meta[["speaker_gender", "speaker_age", "speaker_id"]].to_csv(OUT / f"test_groups_{ds}.csv", index=False)
    print("écrit", OUT / f"test_groups_{ds}.csv", len(meta))

# 2) AkaCE : scores seulement
df = ts.load(public=False)
ak = df[df.dataset == "akace"].copy()
if len(ak):
    ak["pred_neutral"] = ak.p.apply(lambda p: float((p == 0).mean()))
    ak["pred_rare"] = ak.p.apply(lambda p: float(np.isin(p, [ts.LABELS.index("fear"), ts.LABELS.index("disgust")]).mean()))
    cols = ["model", "dataset", "pool", "loss", "group", "n", "ss", "seed", "acc", "mf1_7", "mf1", "wf1", "dev_mf1",
            "best_ep", "params", "pred_neutral", "pred_rare"]
    ak[cols].to_csv(OUT / "akace_runs.csv", index=False)
    print("écrit", OUT / "akace_runs.csv", len(ak))
