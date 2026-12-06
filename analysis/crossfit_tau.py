"""Correction des priors après coup avec τ réglé sans regarder les énoncés évalués (validation croisée sur le test).

Les runs n'enregistrent que les logits du test : régler τ sur le test et y mesurer le résultat serait tricher.
On coupe donc le test en deux moitiés tirées au hasard : τ est choisi sur une moitié (grille 0 à 2, pas 0,125,
critère macro-F1), puis évalué sur l'autre ; on inverse les rôles, et on répète sur 20 découpages.
Les références (CE seule, τ = 1, perte d'UniMER) sont mesurées sur exactement les mêmes moitiés.

    python analysis/crossfit_tau.py     # lit results/tierA/ ; ~ 2 min sur CPU

Sorties : results/tables/crossfit_tau_runs.csv, results/tables/crossfit_tau_cells.csv, paper/figs/fig18_crossfit_tau.{pdf,png}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from posthoc_la import FIG, TAB, adjust, load  # noqa: E402

TAUS = np.round(np.arange(0, 2.0001, 0.125), 3)
N_SPLITS = 20
RNG = np.random.default_rng(2)
K = 7


def f1_per_class(y, p):
    cm = np.bincount(y * K + p, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    den = cm.sum(0) + cm.sum(1)
    return np.divide(2 * tp, den, out=np.zeros(K), where=den > 0)


def main():
    runs = load()
    by = {(r["model"], r["dataset"], r["pool"], r["loss"], r["seed"]): r for r in runs}
    rows = []
    for key, r in by.items():
        model, ds, pool, loss, seed = key
        if loss != "ce":
            continue
        y, present = r["y"], r["present"]
        P = np.stack([adjust(r["logits"], r["counts"], present, t) for t in TAUS])   # (T, N)
        uni = by.get((model, ds, pool, "unimer", seed))
        pu = None
        if uni is not None:
            z = np.full(K, -np.inf); z[present] = 0
            pu = (uni["logits"] + z).argmax(1)
        n = len(y)
        res = {"ce": [], "tau1": [], "cross": [], "unimer": [], "acc_ce": [], "acc_tau1": [], "acc_cross": [],
               "acc_unimer": [], "tau_choisi": []}
        for _ in range(N_SPLITS):
            perm = RNG.permutation(n)
            halves = (perm[: n // 2], perm[n // 2:])
            for a, b in (halves, halves[::-1]):
                fa = np.array([f1_per_class(y[a], P[t, a])[present].mean() for t in range(len(TAUS))])
                t_best = int(fa.argmax())
                for name, pred in [("ce", P[0, b]), ("tau1", P[list(TAUS).index(1.0), b]), ("cross", P[t_best, b])]:
                    res[name].append(100 * f1_per_class(y[b], pred)[present].mean())
                    res["acc_" + name].append(100 * (pred == y[b]).mean())
                if pu is not None:
                    res["unimer"].append(100 * f1_per_class(y[b], pu[b])[present].mean())
                    res["acc_unimer"].append(100 * (pu[b] == y[b]).mean())
                res["tau_choisi"].append(TAUS[t_best])
        rows.append({"model": model, "dataset": ds, "pool": pool, "seed": seed,
                     **{k: (np.mean(v) if v else np.nan) for k, v in res.items()}})
    R = pd.DataFrame(rows)
    TAB.mkdir(parents=True, exist_ok=True)
    R.round(3).to_csv(TAB / "crossfit_tau_runs.csv", index=False)
    C = R.groupby(["dataset", "model", "pool"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    C.round(3).to_csv(TAB / "crossfit_tau_cells.csv", index=False)

    from scipy.stats import binomtest, wilcoxon
    pd.set_option("display.width", 200)
    print(f"{len(R)} runs CE, {N_SPLITS} découpages × 2 sens ; {len(C)} cellules (jeu × backbone × pooling).\n")
    t = C.groupby("dataset")[["ce", "tau1", "cross", "unimer", "acc_ce", "acc_cross", "acc_unimer", "tau_choisi"]].mean()
    print(t.round(2).to_string(), "\n")
    for a, b in [("cross", "ce"), ("cross", "unimer"), ("cross", "tau1")]:
        d = (C[a] - C[b]).dropna()
        k = int((d > 0).sum())
        print(f"{a} − {b} : {len(d)} cellules, {k} positives (signes p = {binomtest(k, len(d)).pvalue:.2g} ; "
              f"Wilcoxon p = {wilcoxon(d).pvalue:.2g}), Δ moyen {d.mean():+.2f} pp, médiane {d.median():+.2f}")
        print("   par jeu :", (C[a] - C[b]).groupby(C.dataset).mean().round(2).to_dict())
    print("\nτ choisi (médiane par jeu) :", R.groupby("dataset").tau_choisi.median().to_dict())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = [d for d in ["meld", "emorynlp", "m3ed", "dailydialog"] if d in set(C.dataset)]
    var = [("CE", "ce", "#8a8a85"), ("τ = 1 (théorique)", "tau1", "#9ec3ef"),
           ("τ réglé sur l'autre moitié", "cross", "#2a78d6"), ("perte UniMER", "unimer", "#d65f2a")]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    x = np.arange(len(order)); w = .2
    for i, (nm, col_, c) in enumerate(var):
        axs[0].bar(x + (i - 1.5) * w, [C[C.dataset == d][col_].mean() for d in order], w * .92, color=c, label=nm)
    axs[0].set_xticks(x, order); axs[0].set_ylabel("macro-F1 (%)"); axs[0].set_ylim(0, 50)
    axs[0].set_title("(a) macro-F1, moitié du test non vue au réglage"); axs[0].legend(fontsize=7, ncol=2, loc="upper center")
    for i, (nm, col_, c) in enumerate([("CE", "acc_ce", "#8a8a85"), ("τ réglé", "acc_cross", "#2a78d6"),
                                       ("perte UniMER", "acc_unimer", "#d65f2a")]):
        axs[1].bar(x + (i - 1) * .27, [C[C.dataset == d][col_].mean() for d in order], .25, color=c, label=nm)
    axs[1].set_xticks(x, order); axs[1].set_ylabel("exactitude (%)"); axs[1].set_ylim(0, 100)
    axs[1].set_title("(b) exactitude"); axs[1].legend(fontsize=7, ncol=3, loc="upper center")
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig18_crossfit_tau.{ext}", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
