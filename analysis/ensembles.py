"""Ensembles de petits modèles, à partir des logits de test enregistrés (sans réentraînement).

Deux questions :
1. Ensemble de graines : moyenner les probabilités de plusieurs têtes (même backbone gelé, graines différentes).
   Le backbone est partagé, donc ce gain est presque gratuit à l'inférence : seules les têtes sont dupliquées.
2. Ensemble de backbones : plusieurs petits backbones, chacun avec sa tête, valent-ils un modèle plus grand ?
   On compare à paramètres totaux comparables (coût d'inférence ≈ somme des paramètres des backbones).
   Graine par graine (chaque modèle de l'ensemble avec la même graine), puis moyenne sur les graines.

    python analysis/ensembles.py     # lit results/tierA/ ; ~ 3 min sur CPU

Sorties : results/tables/ensembles_seeds.csv, ensembles_backbones.csv, ensembles_tests.csv,
          paper/figs/fig19_ensembles.{pdf,png}
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from posthoc_la import FIG, TAB, load, macro_f1, macro_f1_boot  # noqa: E402
from scale_stats import PARAMS_B, SHORT  # noqa: E402

RNG = np.random.default_rng(3)
N_BOOT = 10000


def probs(r):
    z = np.full(7, -np.inf); z[r["present"]] = 0
    l = r["logits"] + z
    l = l - l.max(1, keepdims=True)
    e = np.exp(l)
    return e / e.sum(1, keepdims=True)


def score(y, p, present):
    return 100 * macro_f1(y, p, present)[0], 100 * (p == y).mean()


def main():
    runs = load()
    by = {(r["model"], r["dataset"], r["pool"], r["loss"], r["seed"]): r for r in runs}
    P = {k: probs(r) for k, r in by.items()}

    # ---- 1. Ensembles de graines
    rows = []
    for (model, ds, pool, loss), _ in pd.DataFrame(list(by), columns=["m", "d", "p", "l", "s"]).groupby(["m", "d", "p", "l"]):
        seeds = sorted(k[4] for k in by if k[:4] == (model, ds, pool, loss))
        if len(seeds) < 3:
            continue
        r0 = by[(model, ds, pool, loss, seeds[0])]
        y, present = r0["y"], r0["present"]
        singles = [score(y, P[(model, ds, pool, loss, s)].argmax(1), present) for s in seeds]
        ens = score(y, np.mean([P[(model, ds, pool, loss, s)] for s in seeds], 0).argmax(1), present)
        rows.append({"model": model, "dataset": ds, "pool": pool, "loss": loss, "n_seeds": len(seeds),
                     "mf1_seul": np.mean([s[0] for s in singles]), "mf1_ensemble": ens[0],
                     "acc_seul": np.mean([s[1] for s in singles]), "acc_ensemble": ens[1]})
    S = pd.DataFrame(rows)
    S["gain_mf1"] = S.mf1_ensemble - S.mf1_seul
    TAB.mkdir(parents=True, exist_ok=True)
    S.round(3).to_csv(TAB / "ensembles_seeds.csv", index=False)

    # ---- 2. Ensembles de backbones (même pooling, même perte, même graine)
    rows, store = [], {}
    for ds in sorted({k[1] for k in by}):
        models = sorted({k[0] for k in by if k[1] == ds}, key=lambda m: PARAMS_B[m])
        for pool in ["multihead", "anchored", "prototype"]:
            for loss in ["ce", "unimer"]:
                avail = [m for m in models if all((m, ds, pool, loss, s) in by for s in (42, 123, 456))]
                for k in range(1, len(avail) + 1):
                    for combo in itertools.combinations(avail, k):
                        preds = []
                        for s in (42, 123, 456):
                            pm = np.mean([P[(m, ds, pool, loss, s)] for m in combo], 0)
                            preds.append(pm.argmax(1))
                        r0 = by[(combo[0], ds, pool, loss, 42)]
                        sc = [score(r0["y"], p, r0["present"]) for p in preds]
                        store[(ds, pool, loss, combo)] = (preds, r0["y"], r0["present"])
                        rows.append({"dataset": ds, "pool": pool, "loss": loss, "k": k,
                                     "combo": " + ".join(SHORT[m] for m in combo),
                                     "params_B": sum(PARAMS_B[m] for m in combo),
                                     "decodeurs_seuls": not any(m == "xlm-roberta-large" for m in combo),
                                     "mf1": np.mean([s[0] for s in sc]), "acc": np.mean([s[1] for s in sc])})
    B = pd.DataFrame(rows)
    B.round(3).to_csv(TAB / "ensembles_backbones.csv", index=False)

    # ---- Tests clés (MELD) : bootstrap apparié sur les énoncés, écart moyenné sur les graines
    def test(ds, pool, loss, ca, cb):
        pa, y, present = store[(ds, pool, loss, ca)]
        pb, _, _ = store[(ds, pool, loss, cb)]
        idx = RNG.integers(0, len(y), size=(N_BOOT, len(y)))
        d = np.mean([100 * (macro_f1_boot(y, a, present, idx) - macro_f1_boot(y, b, present, idx)) for a, b in zip(pa, pb)], 0)
        pt = np.mean([100 * (macro_f1(y, a, present)[0] - macro_f1(y, b, present)[0]) for a, b in zip(pa, pb)])
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = max(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1 / N_BOOT)
        return pt, lo, hi, p

    G, Q5, G1, Q15, X = ("gemma-3-270m-it", "Qwen2.5-0.5B-Instruct", "gemma-3-1b-it", "Qwen2.5-1.5B-Instruct",
                         "xlm-roberta-large")
    tests = []
    for pool in ["multihead", "anchored"]:
        for name, ca, cb in [
            ("Gemma-270M + Qwen-0,5B (0,76B) − Qwen-1,5B (1,54B)", (G, Q5), (Q15,)),
            ("Gemma-270M + Qwen-0,5B + Gemma-1B (1,76B) − Qwen-1,5B (1,54B)", (G, Q5, G1), (Q15,)),
            ("Gemma-270M + Qwen-0,5B − meilleur des deux seuls (Qwen-0,5B)", (G, Q5), (Q5,)),
            ("4 décodeurs (3,3B) − Qwen-1,5B", (G, Q5, G1, Q15), (Q15,)),
            ("5 backbones (3,9B) − Qwen-1,5B", (G, Q5, X, G1, Q15), (Q15,)),
        ]:
            if ("meld", pool, "ce", tuple(sorted(ca, key=lambda m: PARAMS_B[m]))) not in store:
                continue
            ca = tuple(sorted(ca, key=lambda m: PARAMS_B[m]))
            pt, lo, hi, p = test("meld", pool, "ce", ca, cb)
            tests.append({"pool": pool, "comparaison": name, "delta_mf1": pt, "ic_bas": lo, "ic_haut": hi, "p_boot": p})
    T = pd.DataFrame(tests)
    T.round(4).to_csv(TAB / "ensembles_tests.csv", index=False)

    pd.set_option("display.width", 220)
    print("1. Ensembles de graines : gain de macro-F1 (pp) par jeu et perte")
    print(S.groupby(["dataset", "loss"]).agg(cellules=("gain_mf1", "size"), gain=("gain_mf1", "mean"),
                                            positifs=("gain_mf1", lambda x: int((x > 0).sum())),
                                            gain_acc=("acc_ensemble", "mean")).round(2).to_string())
    print(f"   global : {len(S)} cellules, {int((S.gain_mf1 > 0).sum())} positives, gain moyen {S.gain_mf1.mean():+.2f} pp")
    print("\n2. Ensembles de backbones, MELD, CE :")
    for pool in ["multihead", "anchored"]:
        b = B[(B.dataset == "meld") & (B["pool"] == pool) & (B.loss == "ce")].sort_values("mf1", ascending=False)
        print(f"  {pool}:"); print(b[["combo", "params_B", "mf1", "acc"]].head(8).round(2).to_string(index=False))
        print("  seuls :"); print(b[b.k == 1][["combo", "params_B", "mf1", "acc"]].round(2).to_string(index=False))
    print("\nTests clés (MELD, CE, bootstrap 10 000 sur les énoncés) :"); print(T.round(3).to_string(index=False))
    print("\nAutres jeux, CE, multi-têtes : meilleur seul contre ensemble de tous les backbones")
    for ds in ["emorynlp", "m3ed", "dailydialog"]:
        b = B[(B.dataset == ds) & (B["pool"] == "multihead") & (B.loss == "ce")]
        if len(b):
            print(f"  {ds}: meilleur seul {b[b.k == 1].mf1.max():.2f} ; tous ({b.k.max()}) {b[b.k == b.k.max()].mf1.iloc[0]:.2f}")

    # ---- Figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axs[0]
    b = B[(B.dataset == "meld") & (B["pool"] == "multihead") & (B.loss == "ce")]
    for k, mk in zip(range(1, 6), "o^sDP"):
        bb = b[b.k == k]
        ax.scatter(bb.params_B, bb.mf1, marker=mk, s=40 if k == 1 else 22, alpha=.85,
                   color="#3d3d3a" if k == 1 else "#2a78d6", label=f"{k} backbone" + ("" if k == 1 else "s"))
    offs = {"Qwen-0,5B": (-48, 6), "XLM-R-large": (4, 6)}
    for _, r in b[b.k == 1].iterrows():
        ax.annotate(r.combo, (r.params_B, r.mf1), textcoords="offset points", xytext=offs.get(r.combo, (4, -10)), fontsize=7)
    fr_ = b.sort_values("params_B"); best, front = -1, []
    for _, r in fr_.iterrows():
        if r.mf1 > best:
            best = r.mf1; front.append((r.params_B, r.mf1))
    ax.plot(*zip(*front), "--", color="#2a78d6", lw=.8, label="frontière (meilleur à coût donné)")
    ax.set_xscale("log"); ax.minorticks_off()
    ax.set_xticks([0.27, 0.5, 1, 2, 4], ["0,27", "0,5", "1", "2", "4"])
    ax.set_xlabel("paramètres totaux des backbones (B, échelle log)"); ax.set_ylabel("macro-F1 (%)")
    ax.set_title("(a) MELD : ensembles de backbones (multi-têtes, CE)"); ax.legend(fontsize=7, ncol=2, loc="lower right")
    ax = axs[1]
    order = [d for d in ["meld", "emorynlp", "m3ed", "dailydialog"] if d in set(S.dataset)]
    g = S[S.loss.isin(["ce", "unimer"])].groupby(["dataset", "loss"]).gain_mf1.mean().unstack().reindex(order)
    x = np.arange(len(order))
    ax.bar(x - .2, g["ce"], .4, color="#8a8a85", label="CE")
    ax.bar(x + .2, g["unimer"], .4, color="#d65f2a", label="perte UniMER")
    ax.axhline(0, color="#3d3d3a", lw=.8); ax.set_xticks(x, order); ax.set_ylabel("gain de macro-F1 (pp)")
    ax.set_title("(b) ensemble des graines − tête seule"); ax.legend(fontsize=7)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig19_ensembles.{ext}", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
