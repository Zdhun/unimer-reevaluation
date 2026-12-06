"""Logit adjustment post-hoc (Menon et al., 2021) appliqué aux logits de test déjà enregistrés.

Question : une correction gratuite, sans réentraînement — soustraire τ·log π_k (π = fréquences du train)
aux logits d'une tête entraînée en entropie croisée — fait-elle aussi bien que la perte d'UniMER ?

τ = 1 est fixé a priori (valeur qui minimise l'erreur équilibrée sous l'hypothèse de Menon et al.) :
aucun réglage sur le test. La courbe en τ n'est qu'une analyse de sensibilité.

    python analysis/posthoc_la.py        # sans torch ni données : lit seulement results/tierA/

Sorties : results/tables/posthoc_la_runs.csv, posthoc_la_cells.csv, posthoc_la_tau.csv,
          paper/figs/fig16_posthoc_la.{pdf,png}, et un résumé sur la sortie standard.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "tierA"
TAB = ROOT / "results" / "tables"
FIG = ROOT / "paper" / "figs"
LABELS = ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]
# Grille principale uniquement : pas de sous-groupe, pas de sous-échantillon, pas de variante (β, MLP).
PAT = re.compile(r"(?P<pool>[a-z]+)_(?P<loss>[a-z]+)_s(?P<seed>\d+)$")
TAUS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
N_BOOT = 2000
RNG = np.random.default_rng(0)


def macro_f1(y, p, present, k=7):
    """Macro-F1 sur les classes présentes (même définition que tierA_summary.mf1), vectorisé."""
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)
    return f1[present].mean(), f1


def macro_f1_boot(y, p, present, idx, k=7):
    """Macro-F1 pour chaque ligne d'indices bootstrap idx (B, N)."""
    codes = (y[idx] * k + p[idx]) + (np.arange(idx.shape[0])[:, None] * k * k)
    cm = np.bincount(codes.ravel(), minlength=idx.shape[0] * k * k).reshape(-1, k, k)
    tp = np.diagonal(cm, axis1=1, axis2=2).astype(float)
    denom = cm.sum(1) + cm.sum(2)
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return f1[:, present].mean(1)


def adjust(logits, counts, present, tau):
    """Argmax des logits moins τ·log π, restreint aux classes présentes."""
    c = np.asarray(counts, float)
    logpi = np.log(np.where(c > 0, c / c.sum(), 1.0))
    z = logits - tau * logpi
    mask = np.full(z.shape[1], -np.inf)
    mask[present] = 0.0
    return (z + mask).argmax(1)


def load():
    runs = []
    for f in sorted(RES.glob("*/*/*.json")):
        m = PAT.match(f.stem)
        if not m:
            continue
        r = json.loads(f.read_text())
        runs.append({"model": f.parent.parent.name, "dataset": f.parent.name, "pool": m["pool"], "loss": m["loss"],
                     "seed": int(m["seed"]), "y": np.array(r["y_true"]), "logits": np.array(r["test_logits"], float),
                     "counts": r["train_counts"], "present": [LABELS.index(c) for c in r["labels_present"]]})
    return runs


def main():
    runs = load()
    rows, tau_rows, preds = [], [], {}
    for r in runs:
        key = (r["model"], r["dataset"], r["pool"], r["loss"], r["seed"])
        for tau in TAUS:
            p = adjust(r["logits"], r["counts"], r["present"], tau)
            mf, f1 = macro_f1(r["y"], p, r["present"])
            acc = (p == r["y"]).mean()
            tau_rows.append({**dict(zip(["model", "dataset", "pool", "loss", "seed"], key)), "tau": tau,
                             "mf1": 100 * mf, "acc": 100 * acc})
            if tau in (0.0, 1.0):
                preds[key + (tau,)] = p
                rows.append({**dict(zip(["model", "dataset", "pool", "loss", "seed"], key)), "tau": tau,
                             "mf1": 100 * mf, "acc": 100 * acc, "f1_fear": 100 * f1[6], "f1_disgust": 100 * f1[5],
                             "pred_neutral": 100 * (p == 0).mean()})
    R = pd.DataFrame(rows)
    T = pd.DataFrame(tau_rows)
    TAB.mkdir(parents=True, exist_ok=True)
    R.to_csv(TAB / "posthoc_la_runs.csv", index=False)
    yd = {(r["model"], r["dataset"], r["pool"], r["loss"], r["seed"]): r for r in runs}

    # Comparaisons appariées par (modèle, jeu, pooling, graine) ; IC par bootstrap sur les énoncés du test,
    # mêmes indices pour toutes les graines d'une cellule (les graines partagent le même test).
    comps = {
        "CE+LA post-hoc − CE": (("ce", 1.0), ("ce", 0.0)),
        "CE+LA post-hoc − perte UniMER": (("ce", 1.0), ("unimer", 0.0)),
        "CE+LA post-hoc − LA entraîné": (("ce", 1.0), ("la", 0.0)),
        "CE+LA post-hoc − CE pondérée": (("ce", 1.0), ("wce", 0.0)),
    }
    cells = []
    for name, ((la, ta), (lb, tb)) in comps.items():
        for (model, ds, pool), _ in R.groupby(["model", "dataset", "pool"]):
            seeds = sorted({k[4] for k in preds if k[:4] == (model, ds, pool, la) and k[5] == ta}
                           & {k[4] for k in preds if k[:4] == (model, ds, pool, lb) and k[5] == tb})
            if not seeds:
                continue
            y = yd[(model, ds, pool, la, seeds[0])]["y"]
            present = yd[(model, ds, pool, la, seeds[0])]["present"]
            idx = RNG.integers(0, len(y), size=(N_BOOT, len(y)))
            d_point, d_boot, d_acc = [], np.zeros(N_BOOT), []
            for s in seeds:
                pa, pb = preds[(model, ds, pool, la, s, ta)], preds[(model, ds, pool, lb, s, tb)]
                d_point.append(100 * (macro_f1(y, pa, present)[0] - macro_f1(y, pb, present)[0]))
                d_acc.append(100 * ((pa == y).mean() - (pb == y).mean()))
                d_boot += 100 * (macro_f1_boot(y, pa, present, idx) - macro_f1_boot(y, pb, present, idx))
            d_boot /= len(seeds)
            lo, hi = np.percentile(d_boot, [2.5, 97.5])
            cells.append({"comparaison": name, "model": model, "dataset": ds, "pool": pool, "n_seeds": len(seeds),
                          "delta_mf1": np.mean(d_point), "ic_bas": lo, "ic_haut": hi, "delta_acc": np.mean(d_acc),
                          "seeds_gagnees": int(sum(d > 0 for d in d_point))})
    C = pd.DataFrame(cells)
    C.to_csv(TAB / "posthoc_la_cells.csv", index=False)

    # Sensibilité à τ (moyenne sur backbones, poolings et graines), têtes entraînées en CE.
    S = T[T.loss == "ce"].groupby(["dataset", "tau"])[["mf1", "acc"]].mean().reset_index()
    S.to_csv(TAB / "posthoc_la_tau.csv", index=False)

    # ---- Résumé
    from scipy.stats import binomtest
    pd.set_option("display.width", 200)
    print(f"{len(runs)} runs de la grille principale lus ({R[R.tau == 0].shape[0]} runs × 2 valeurs de τ).\n")
    for name, g in C.groupby("comparaison", sort=False):
        k, n = int((g.delta_mf1 > 0).sum()), len(g)
        sig_pos, sig_neg = int((g.ic_bas > 0).sum()), int((g.ic_haut < 0).sum())
        bt = binomtest(k, n).pvalue if n else np.nan
        print(f"{name}: {n} cellules, gagnées {k}/{n} (test des signes p = {bt:.2g}), "
              f"Δ mF1 moyen {g.delta_mf1.mean():+.2f} pp, Δ exactitude moyen {g.delta_acc.mean():+.2f} pp, "
              f"IC>0 : {sig_pos}, IC<0 : {sig_neg}")
        print(g.groupby("dataset")[["delta_mf1", "delta_acc"]].mean().round(2).to_string(), "\n")
    print("Sensibilité à τ (têtes CE, mF1 / exactitude moyennes) :")
    print(S.pivot(index="tau", columns="dataset", values="mf1").round(1).to_string())
    print(S.pivot(index="tau", columns="dataset", values="acc").round(1).to_string())
    rare = R[(R.dataset == "meld") & R.loss.isin(["ce", "unimer"])]
    rare = rare[(rare.loss == "unimer") & (rare.tau == 0) | (rare.loss == "ce")]
    rare = rare.assign(variante=np.where(rare.loss == "unimer", "perte UniMER",
                                         np.where(rare.tau == 1.0, "CE + LA post-hoc", "CE")))
    print("\nMELD, F1 des classes rares et part de neutral prédit (moyenne backbones × poolings × graines) :")
    print(rare.groupby("variante")[["mf1", "acc", "f1_fear", "f1_disgust", "pred_neutral"]].mean().round(1).to_string())

    # ---- Figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = [d for d in ["meld", "emorynlp", "m3ed", "dailydialog"] if d in set(R.dataset)]
    var = [("CE", "ce", 0.0, "#8a8a85"), ("CE + LA post-hoc (τ=1)", "ce", 1.0, "#2a78d6"),
           ("perte UniMER", "unimer", 0.0, "#d65f2a")]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
    for ax, met, lab in [(axs[0], "mf1", "macro-F1 (%)"), (axs[1], "acc", "exactitude (%)")]:
        x = np.arange(len(order)); w = .27
        for i, (nm, loss, tau, col) in enumerate(var):
            v = [R[(R.dataset == d) & (R.loss == loss) & (R.tau == tau)][met].mean() for d in order]
            ax.bar(x + (i - 1) * w, v, w * .92, color=col, label=nm)
        ax.set_xticks(x, order); ax.set_ylabel(lab)
    axs[0].set_ylim(0, 52); axs[1].set_ylim(0, 100)
    axs[0].legend(fontsize=7, ncol=3, loc="upper center", handlelength=1, columnspacing=.8); axs[0].set_title("(a) macro-F1"); axs[1].set_title("(b) exactitude")
    for d in order:
        s = S[S.dataset == d]
        axs[2].plot(s.tau, s.mf1, marker="o", ms=3, label=d)
    axs[2].axvline(1.0, color="#3d3d3a", lw=.8, ls="--")
    axs[2].set_xlabel("τ"); axs[2].set_ylabel("macro-F1 (%)"); axs[2].set_title("(c) sensibilité à τ (têtes CE)")
    axs[2].legend(fontsize=8, loc="lower left")
    plt.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig16_posthoc_la.{ext}", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
