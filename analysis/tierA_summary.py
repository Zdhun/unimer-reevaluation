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
PUBLIC = ROOT / "results" / "public"   # fichiers légers versionnés (cf. analysis/export_public.py)
PAT = re.compile(r"(?P<pool>[a-z]+)_(?P<loss>[a-z]+)(?:_(?P<group>speaker_[a-z]+-[a-z]+))?(?:_n(?P<n>\d+)-(?P<ss>\d))?(?P<variant>(?:_b[0-9.]+)?(?:_h\d+)?)_s(?P<seed>\d+)$")


def mf1(y, p, labels):
    return f1_score(y, p, labels=labels, average="macro", zero_division=0)


def load(public=True, variants=False):
    """Charge tous les runs. Si `public`, complète avec les scores agrégés de results/public/akace_runs.csv
    quand les prédictions AkaCE (non redistribuables) sont absentes. Les variantes (β ou taille de MLP modifiés,
    suffixes _b… / _h…) sont exclues sauf si `variants` : elles ne doivent pas se mêler à la grille principale."""
    rows = []
    for f in RES.glob("*/*/*.json"):
        m = PAT.match(f.stem)
        if not m or (m["variant"] and not variants):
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
    pub = PUBLIC / "akace_runs.csv"
    if public and pub.exists() and not (df["dataset"] == "akace").any():
        ak = pd.read_csv(pub, dtype={"n": str, "ss": str, "group": str})
        ak = ak.rename(columns={"pred_neutral": "pub_pred_neutral", "pred_rare": "pub_pred_rare"})
        ak["y"] = ak["p"] = ak["present"] = None
        df = pd.concat([df, ak], ignore_index=True)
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
    def one(r):
        if r["p"] is None:   # AkaCE public : seules les parts prédites sont connues
            return pd.Series({"pred_rare": r["pub_pred_rare"], "true_rare": np.nan, "pred_neutral": r["pub_pred_neutral"]})
        return pd.Series({"pred_rare": np.isin(r["p"], rare).mean(),
                          "true_rare": np.isin(r["y"], rare).mean(),
                          "pred_neutral": (r["p"] == 0).mean()})
    return df.apply(one, axis=1)


def group_meta(model, dataset):
    src = CACHE / model / dataset / "test" / "meta.jsonl"
    if not src.exists():   # sans cache : groupes exportés (identiques pour tous les backbones)
        return pd.read_csv(PUBLIC / f"test_groups_{dataset}.csv")
    meta = [json.loads(line) for line in open(CACHE / model / dataset / "test" / "meta.jsonl", encoding="utf-8")]
    if dataset == "meld":
        g = meld_gender()
        for r in meta:
            r["speaker_gender"] = g.get(r.get("speaker"))
    meta = pd.DataFrame(meta)
    meta["speaker_id"] = pd.factorize(meta["speaker"])[0]   # même codage que results/public/ (bootstrap par locuteur)
    return meta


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


# ------------------------------------------------------------------ analyses complémentaires (sans entraînement)
def fast_mf1(y, p, labels, K=7):
    """macro-F1 vectorisé (matrice de confusion par bincount), identique à sklearn sur `labels`."""
    cm = np.bincount(K * y + p, minlength=K * K).reshape(K, K)
    tp = np.diag(cm)[labels]; fp = cm.sum(0)[labels] - tp; fn = cm.sum(1)[labels] - tp
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0).mean()


def class_f1(df, classes=("fear", "disgust")):
    """F1 par classe (rares par défaut) pour chaque run disposant de ses prédictions."""
    out = []
    for _, r in df[df["p"].notna()].iterrows():
        for c in classes:
            k = LABELS.index(c)
            if k not in r["present"]:
                continue
            out.append({"model": r["model"], "dataset": r["dataset"], "pool": r["pool"], "loss": r["loss"],
                        "seed": r["seed"], "classe": c, "f1": f1_score(r["y"] == k, r["p"] == k, zero_division=0),
                        "pred_share": float((r["p"] == k).mean()), "true_share": float((r["y"] == k).mean())})
    return pd.DataFrame(out)


def bootstrap_delta(df, a, b, B=2000, keys=("model", "dataset", "loss"), seed=0):
    """IC 95 % de Δ mF1 (a − b, moyenné sur les graines communes) par bootstrap des énoncés de test.
    Les mêmes rééchantillonnages sont appliqués à a et b : on mesure l'incertitude due au jeu de test seul."""
    rng = np.random.default_rng(seed)
    out = []
    d = df[df["p"].notna()]
    for k, g in d.groupby(list(keys)):
        A = g[g["pool"] == a].set_index("seed"); Bb = g[g["pool"] == b].set_index("seed")
        s = A.index.intersection(Bb.index)
        if len(s) < 3:
            continue
        y = A.loc[s[0], "y"]; lab = np.array(A.loc[s[0], "present"]); n = len(y)
        PA = np.stack([A.loc[i, "p"] for i in s]); PB = np.stack([Bb.loc[i, "p"] for i in s])
        point = np.mean([fast_mf1(y, PA[j], lab) - fast_mf1(y, PB[j], lab) for j in range(len(s))])
        boots = np.empty(B)
        for t in range(B):
            idx = rng.integers(0, n, n)
            yy = y[idx]
            boots[t] = np.mean([fast_mf1(yy, PA[j][idx], lab) - fast_mf1(yy, PB[j][idx], lab) for j in range(len(s))])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out.append({**dict(zip(keys, k)), "delta": 100 * point, "ci_lo": 100 * lo, "ci_hi": 100 * hi,
                    "n_seeds": len(s), "n_test": n, "p_boot": float(2 * min((boots > 0).mean(), (boots < 0).mean()))})
    return pd.DataFrame(out)


def group_gap_bootstrap(df, dataset, attr, a, b, B=1000, cluster=True, seed=0):
    """Écart de mF1 (groupe a − groupe b) par backbone, moyenné sur les runs (pertes unimer et ce), avec IC 95 %.
    cluster=True : on rééchantillonne des *locuteurs* (et toutes leurs répliques), car les répliques d'un même
    locuteur ne sont pas indépendantes ; cluster=False : on rééchantillonne des répliques."""
    rng = np.random.default_rng(seed)
    full = df[(df["group"] == "all") & (df["n"] == "full") & df["loss"].isin(["unimer", "ce"])
              & (df["dataset"] == dataset) & df["p"].notna()]
    if not len(full):
        return pd.DataFrame()
    meta = group_meta(full["model"].iloc[0], dataset).reset_index(drop=True)
    spk = meta["speaker_id"] if "speaker_id" in meta else pd.Series(pd.factorize(meta["speaker"])[0])
    units = {v: [np.where((spk == s).values)[0] for s in sorted(spk[meta[attr] == v].unique())] if cluster
             else [np.array([i]) for i in np.where(meta[attr] == v)[0]] for v in (a, b)}
    out = []
    for m, g in full.groupby("model"):
        Y = g["y"].iloc[0]; lab = np.array(g["present"].iloc[0]); P = np.stack(g["p"].values)
        gap = lambda ia, ib: np.mean([fast_mf1(Y[ia], p[ia], lab) - fast_mf1(Y[ib], p[ib], lab) for p in P])
        ia, ib = (np.concatenate(units[v]) for v in (a, b))
        bs = [gap(np.concatenate([units[a][k] for k in rng.integers(0, len(units[a]), len(units[a]))]),
                  np.concatenate([units[b][k] for k in rng.integers(0, len(units[b]), len(units[b]))])) for _ in range(B)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out.append({"dataset": dataset, "attr": attr, "écart": f"{a} − {b}", "model": m, "runs": len(P),
                    "n_locuteurs": f"{len(set(spk[ia]))} / {len(set(spk[ib]))}", "delta": 100 * gap(ia, ib),
                    "ci_lo": 100 * lo, "ci_hi": 100 * hi, "bootstrap": "locuteurs" if cluster else "répliques"})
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


def _softmax(L):
    L = L - L.max(1, keepdims=True)
    e = np.exp(L)
    return e / e.sum(1, keepdims=True)


def calibration(datasets=("meld", "m3ed", "emorynlp", "dailydialog"), n_bins=15):
    """Calibration de chaque run (grille complète, groupe « all », variantes comprises), à partir des logits de test.
    ECE : écart moyen |confiance − exactitude| sur `n_bins` intervalles de confiance (classe prédite).
    Renvoie (runs, fiabilité) : une ligne par run ; et les points du diagramme de fiabilité par (jeu, perte)."""
    rows, rel = [], []
    edges = np.linspace(0, 1, n_bins + 1)
    for f in RES.glob("*/*/*.json"):
        m = PAT.match(f.stem)
        if not m or f.parent.name not in datasets or m["group"] or m["n"]:
            continue
        r = json.loads(f.read_text())
        if not r.get("test_logits"):
            continue
        P = _softmax(np.asarray(r["test_logits"], dtype=float))
        y = np.asarray(r["y_true"])
        conf, pred = P.max(1), P.argmax(1)
        ok = (pred == y).astype(float)
        b = np.clip(np.digitize(conf, edges) - 1, 0, n_bins - 1)
        ece = sum(abs(ok[b == i].mean() - conf[b == i].mean()) * (b == i).mean() for i in range(n_bins) if (b == i).any())
        loss = m["loss"] + (f" ({m['variant'][1:]})" if m["variant"] else "")
        rows.append({"model": f.parent.parent.name, "dataset": f.parent.name, "pool": m["pool"], "loss": loss,
                     "seed": int(m["seed"]), "acc": ok.mean(), "conf": conf.mean(), "ece": ece,
                     "nll": -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None)).mean()})
        for i in range(n_bins):
            if (b == i).any():
                rel.append({"dataset": f.parent.name, "pool": m["pool"], "loss": loss, "bin": i,
                            "n": int((b == i).sum()), "conf_sum": conf[b == i].sum(), "ok_sum": ok[b == i].sum()})
    rel = pd.DataFrame(rel).groupby(["dataset", "pool", "loss", "bin"])[["n", "conf_sum", "ok_sum"]].sum().reset_index()
    rel["conf"], rel["acc"] = rel.conf_sum / rel.n, rel.ok_sum / rel.n
    return pd.DataFrame(rows), rel[["dataset", "pool", "loss", "bin", "n", "conf", "acc"]]
