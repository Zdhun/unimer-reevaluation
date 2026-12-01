"""Agrège les runs du niveau A (results/tierA/<modèle>/<jeu>/*.json) : Q1, pertes, Q2, Q3.

    .venv/bin/python analysis/tierA_summary.py      # écrit results/tierA/SUMMARY.md et *.csv
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from unimer_repro.data import LABELS  # noqa: E402
from unimer_repro.train_heads import meld_gender  # noqa: E402

RES = ROOT / "results" / "tierA"
CACHE = ROOT / "cache" / "features"
PAT = re.compile(r"(?P<pool>[a-z]+)_(?P<loss>[a-z]+)(?:_(?P<group>speaker_[a-z]+-[a-z]+))?(?:_n(?P<n>\d+)-(?P<ss>\d))?_s(?P<seed>\d+)$")


def mf1(y, p, labels):
    return f1_score(y, p, labels=labels, average="macro", zero_division=0)


def load():
    rows = []
    for f in RES.glob("*/*/*.json"):
        m = PAT.match(f.stem)
        if not m:
            continue
        r = json.loads(f.read_text())
        present = [LABELS.index(c) for c in r["labels_present"]]
        y, p = np.array(r["y_true"]), np.array(r["y_pred"])
        rows.append({"model": f.parent.parent.name, "dataset": f.parent.name, **m.groupdict(),
                     "seed": int(m["seed"]), "acc": r["acc"], "mf1_7": r["mf1"],
                     "mf1": mf1(y, p, present),        # macro sur les classes présentes dans le jeu
                     "wf1": r["wf1"], "dev_mf1": r["dev_mf1"], "best_ep": r["best_ep"],
                     "params": r["head_params"], "y": y, "p": p, "present": present})
    df = pd.DataFrame(rows)
    df["group"] = df["group"].fillna("all")
    df["n"] = df["n"].fillna("full")
    return df


def ms(x):
    return f"{100 * np.mean(x):.1f} ± {100 * np.std(x, ddof=1) if len(x) > 1 else 0:.1f}"


def paired(df, a, b, keys=("model", "dataset", "loss")):
    """Δ mF1 (a − b) apparié par graine, avec Wilcoxon sur les graines."""
    out = []
    for k, g in df.groupby(list(keys)):
        A = g[g["pool"] == a].set_index("seed")["mf1"]
        B = g[g["pool"] == b].set_index("seed")["mf1"]
        s = A.index.intersection(B.index)
        if len(s) < 3:
            continue
        d = (A[s] - B[s]).values
        out.append({**dict(zip(keys, k)), "delta": 100 * d.mean(), "sd": 100 * d.std(ddof=1), "n_seeds": len(s),
                    "wins": int((d > 0).sum()), "p_wilcoxon": wilcoxon(d).pvalue if np.any(d) else 1.0})
    return pd.DataFrame(out)


def rare_share(df):
    """Part des prédictions sur fear+disgust contre leur part réelle (diagnostic d'effondrement)."""
    rare = [LABELS.index("fear"), LABELS.index("disgust")]
    return df.apply(lambda r: pd.Series({"pred_rare": np.isin(r["p"], rare).mean(),
                                         "true_rare": np.isin(r["y"], rare).mean(),
                                         "pred_neutral": (r["p"] == 0).mean()}), axis=1)


def group_meta(model, dataset):
    meta = [json.loads(line) for line in open(CACHE / model / dataset / "test" / "meta.jsonl", encoding="utf-8")]
    if dataset == "meld":
        g = meld_gender()
        for r in meta:
            r["speaker_gender"] = g.get(r.get("speaker"))
    return pd.DataFrame(meta)


def q3_posthoc(df):
    """Runs entraînés sur tout le train : mF1 de test par groupe démographique."""
    out = []
    base = df[(df["group"] == "all") & (df["n"] == "full")]
    for (m, d), g in base.groupby(["model", "dataset"]):
        if d not in ("meld", "m3ed"):
            continue
        meta = group_meta(m, d)
        for key in ["speaker_gender", "speaker_age"]:
            if key not in meta or meta[key].isna().all():
                continue
            for _, r in g.iterrows():
                for val, idx in meta.groupby(key).groups.items():
                    idx = np.array(list(idx))
                    if len(idx) < 100:
                        continue
                    out.append({"model": m, "dataset": d, "pool": r["pool"], "loss": r["loss"], "seed": r["seed"],
                                "attr": key, "value": val, "n_test": len(idx),
                                "mf1": mf1(r["y"][idx], r["p"][idx], r["present"]),
                                "acc": (r["y"][idx] == r["p"][idx]).mean()})
    return pd.DataFrame(out)


def q3_matrix(df):
    """Runs entraînés sur un groupe (effectif égal) : mF1 par groupe de test."""
    out = []
    sub = df[df["n"] != "full"]
    for (m, d), g in sub.groupby(["model", "dataset"]):
        meta = group_meta(m, d)
        for _, r in g.iterrows():
            key = "speaker_age" if "age" in str(r["group"]) else "speaker_gender"
            for val, idx in meta.groupby(key).groups.items():
                idx = np.array(list(idx))
                if len(idx) < 100:
                    continue
                out.append({"model": m, "dataset": d, "pool": r["pool"], "loss": r["loss"], "train": r["group"],
                            "attr": key, "test": val, "seed": r["seed"], "ss": r["ss"],
                            "mf1": mf1(r["y"][idx], r["p"][idx], r["present"])})
    return pd.DataFrame(out)


def main():
    df = load()
    df = pd.concat([df, rare_share(df)], axis=1)
    full = df[(df["group"] == "all") & (df["n"] == "full")]
    L = [f"# Niveau A (backbone gelé) — synthèse automatique\n\n{len(df)} runs. mF1 = macro-F1 sur les classes "
         f"présentes dans le jeu (EmoryNLP : 5 classes), en %, moyenne ± écart-type sur les graines.\n"]
    agg = (full.groupby(["dataset", "model", "pool", "loss"])
           .agg(n=("seed", "size"), mf1=("mf1", ms), acc=("acc", ms), wf1=("wf1", ms),
                pred_rare=("pred_rare", "mean"), true_rare=("true_rare", "mean"),
                pred_neutral=("pred_neutral", "mean"), best_ep=("best_ep", "mean"), params=("params", "first"))
           .reset_index())
    agg.to_csv(RES / "agg.csv", index=False)
    for d, g in agg.groupby("dataset"):
        L.append(f"\n## {d}\n")
        piv = g.pivot_table(index=["model", "loss"], columns="pool", values="mf1", aggfunc="first")
        L.append(piv.to_markdown())
    deltas = []
    for a, b in [("prototype", "multihead"), ("prototype", "mean"), ("prototype", "single"), ("multihead", "mean")]:
        x = paired(full, a, b)
        if len(x):
            x["comparison"] = f"{a} − {b}"
            deltas.append(x)
    if deltas:
        D = pd.concat(deltas)
        D.to_csv(RES / "paired_pooling.csv", index=False)
        L.append("\n## Écarts appariés entre poolings (pp de mF1)\n")
        L.append(D.round(3).to_markdown(index=False))
    loss = []
    for (d, m, p), g in full.groupby(["dataset", "model", "pool"]):
        for alt in ["ce", "la", "wce"]:
            A = g[g["loss"] == "unimer"].set_index("seed")["mf1"]
            B = g[g["loss"] == alt].set_index("seed")["mf1"]
            s = A.index.intersection(B.index)
            if len(s) >= 3:
                loss.append({"dataset": d, "model": m, "pool": p, "comparison": f"unimer − {alt}",
                             "delta": 100 * (A[s] - B[s]).mean(), "wins_unimer": int(((A[s] - B[s]) > 0).sum()),
                             "n": len(s)})
    if loss:
        LS = pd.DataFrame(loss)
        LS.to_csv(RES / "paired_loss.csv", index=False)
        L.append("\n## Perte UniMER contre alternatives (pp de mF1)\n")
        L.append(LS.round(2).to_markdown(index=False))
    ph = q3_posthoc(df)
    if len(ph):
        ph.to_csv(RES / "q3_posthoc.csv", index=False)
        L.append("\n## Q3 a posteriori : mF1 de test par groupe (modèles entraînés sur tout le train)\n")
        L.append(ph.groupby(["dataset", "attr", "value", "model", "pool", "loss"])["mf1"].agg(ms).unstack("value")
                 .to_markdown())
    mx = q3_matrix(df)
    if len(mx):
        mx.to_csv(RES / "q3_matrix.csv", index=False)
        L.append("\n## Q3 : entraînement par groupe (effectif égal) × groupe de test\n")
        L.append(mx.groupby(["dataset", "attr", "model", "pool", "loss", "train", "test"])["mf1"].agg(ms)
                 .unstack("test").to_markdown())
    (RES / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:3]))


if __name__ == "__main__":
    main()
