"""Effet de la taille du backbone et statistiques sur les énoncés du test (grille gelée, sans réentraînement).

Deux problèmes traités :
1. Avec 3 graines, un test de Wilcoxon sur les graines ne peut pas descendre sous p = 0,25. On teste donc
   chaque écart par bootstrap apparié sur les énoncés du test (mêmes indices pour toutes les graines de la
   cellule ; écart moyenné sur les graines), puis on corrige pour comparaisons multiples (Holm).
2. Question « comment les petits LLM réagissent-ils à UniMER selon leur taille ? » : on trace chaque écart
   (attention − moyenne, prototypes − multi-têtes, ancrés − prototypes, perte UniMER − CE) en fonction du
   nombre de paramètres du backbone (décodeurs de 0,27B à 1,5B ; XLM-R-large à part, encodeur).

    python analysis/scale_stats.py     # lit results/tierA/ ; ~ quelques minutes sur CPU

Sorties : results/tables/stats_cells.csv, results/tables/scale_trend.csv, paper/figs/fig17_scale.{pdf,png}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from posthoc_la import FIG, TAB, load, macro_f1, macro_f1_boot  # noqa: E402

N_BOOT = 10000
RNG = np.random.default_rng(1)
PARAMS_B = {"gemma-3-270m-it": 0.27, "Qwen2.5-0.5B-Instruct": 0.49, "xlm-roberta-large": 0.56,
            "gemma-3-1b-it": 1.0, "Qwen2.5-1.5B-Instruct": 1.54}
ENCODERS = {"xlm-roberta-large"}
SHORT = {"gemma-3-270m-it": "Gemma-270M", "Qwen2.5-0.5B-Instruct": "Qwen-0,5B", "xlm-roberta-large": "XLM-R-large",
         "gemma-3-1b-it": "Gemma-1B", "Qwen2.5-1.5B-Instruct": "Qwen-1,5B"}

# (nom, (pooling A, perte A), (pooling B, perte B)) ; « * » = même valeur des deux côtés, itérée.
COMPS = [
    ("attention − moyenne", ("multihead", "*"), ("mean", "*")),
    ("prototypes − multi-têtes", ("prototype", "*"), ("multihead", "*")),
    ("ancrés − prototypes", ("anchored", "*"), ("prototype", "*")),
    ("ancrés − multi-têtes", ("anchored", "*"), ("multihead", "*")),
    ("perte UniMER − CE", ("*", "unimer"), ("*", "ce")),
]


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def main():
    runs = load()
    by = {}
    for r in runs:
        r["pred"] = r["logits"].argmax(1) if r["present"] == list(range(7)) else None
        if r["pred"] is None:  # argmax restreint aux classes présentes (EmoryNLP : 5 classes)
            z = np.full(7, -np.inf); z[r["present"]] = 0
            r["pred"] = (r["logits"] + z).argmax(1)
        by[(r["model"], r["dataset"], r["pool"], r["loss"], r["seed"])] = r

    rows = []
    for name, (pa, la), (pb, lb) in COMPS:
        free = "pool" if pa == "*" else "loss"
        values = sorted({k[2] if free == "pool" else k[3] for k in by})
        cells = sorted({(k[0], k[1]) for k in by})
        for model, ds in cells:
            for v in values:
                A = (pa if pa != "*" else v, la if la != "*" else v)
                B = (pb if pb != "*" else v, lb if lb != "*" else v)
                if free == "pool" and v not in ("multihead", "prototype", "anchored", "mean", "single"):
                    continue
                if free == "loss" and v not in ("ce", "unimer"):
                    continue
                seeds = sorted({k[4] for k in by if k[:4] == (model, ds) + A} & {k[4] for k in by if k[:4] == (model, ds) + B})
                if len(seeds) < 2:
                    continue
                ref = by[(model, ds) + A + (seeds[0],)]
                y, present = ref["y"], ref["present"]
                idx = RNG.integers(0, len(y), size=(N_BOOT, len(y)))
                d_pt, d_acc, d_boot = [], [], np.zeros(N_BOOT)
                for s in seeds:
                    a, b = by[(model, ds) + A + (s,)]["pred"], by[(model, ds) + B + (s,)]["pred"]
                    d_pt.append(100 * (macro_f1(y, a, present)[0] - macro_f1(y, b, present)[0]))
                    d_acc.append(100 * ((a == y).mean() - (b == y).mean()))
                    d_boot += 100 * (macro_f1_boot(y, a, present, idx) - macro_f1_boot(y, b, present, idx))
                d_boot /= len(seeds)
                p = min(1.0, 2 * min((d_boot <= 0).mean(), (d_boot >= 0).mean()))
                p = max(p, 1 / N_BOOT)
                lo, hi = np.percentile(d_boot, [2.5, 97.5])
                rows.append({"comparaison": name, "model": model, "dataset": ds, "fixé": v, "n_seeds": len(seeds),
                             "params_B": PARAMS_B.get(model, np.nan), "encodeur": model in ENCODERS,
                             "delta_mf1": np.mean(d_pt), "sd_graines": np.std(d_pt, ddof=1), "ic_bas": lo, "ic_haut": hi,
                             "p_boot": p, "delta_acc": np.mean(d_acc), "graines_gagnees": int(sum(d > 0 for d in d_pt))})
    S = pd.DataFrame(rows)
    S["p_holm"] = holm(S.p_boot)          # Holm sur TOUTES les cellules de TOUTES les comparaisons
    S["significatif_holm"] = S.p_holm < 0.05
    TAB.mkdir(parents=True, exist_ok=True)
    S.round(4).to_csv(TAB / "stats_cells.csv", index=False)

    # ---- Tendance avec la taille (décodeurs seulement). Attention à la composition : un jeu couvert par
    # seulement deux tailles (DailyDialog : 270M et 0,5B) fausserait la tendance. On ne garde donc que les
    # jeux couverts par au moins 3 tailles, et on centre l'écart par jeu (effet du jeu retiré).
    from scipy.stats import spearmanr
    trend = []
    for name, g in S[~S.encodeur].groupby("comparaison", sort=False):
        ok = g.groupby("dataset").params_B.nunique()
        g = g[g.dataset.isin(ok[ok >= 3].index)].copy()
        g["delta_c"] = g.delta_mf1 - g.groupby("dataset").delta_mf1.transform("mean")
        for scope, gg in [("jeux à ≥ 3 tailles, centré par jeu", g), ("MELD", g[g.dataset == "meld"])]:
            if gg.params_B.nunique() < 3:
                continue
            rho = spearmanr(gg.params_B, gg.delta_c)
            slope = np.polyfit(np.log2(gg.params_B), gg.delta_c, 1)[0]
            trend.append({"comparaison": name, "portée": scope, "jeux": ",".join(sorted(gg.dataset.unique())),
                          "cellules": len(gg), "tailles": gg.params_B.nunique(),
                          "pente_pp_par_doublement": slope, "spearman_rho": rho.statistic, "spearman_p": rho.pvalue})
    T = pd.DataFrame(trend)
    T.round(4).to_csv(TAB / "scale_trend.csv", index=False)

    pd.set_option("display.width", 220)
    print(f"{len(S)} cellules testées ; Holm sur l'ensemble.\n")
    print(S.groupby("comparaison", sort=False).agg(
        cellules=("delta_mf1", "size"), delta_moyen=("delta_mf1", "mean"),
        positives=("delta_mf1", lambda x: int((x > 0).sum())),
        ic_exclut_0=("ic_bas", lambda x: None),
        sig_holm_pos=("significatif_holm", lambda x: int((x & (S.loc[x.index, "delta_mf1"] > 0)).sum())),
        sig_holm_neg=("significatif_holm", lambda x: int((x & (S.loc[x.index, "delta_mf1"] < 0)).sum())),
        delta_acc=("delta_acc", "mean")).drop(columns="ic_exclut_0").round(2).to_string())
    print("\nTendance avec la taille (décodeurs) :")
    print(T.round(3).to_string())
    m = S[(S.dataset == "meld")].pivot_table(index="model", columns="comparaison", values="delta_mf1", aggfunc="mean")
    print("\nMELD, écart moyen (sur pertes ou poolings) par backbone :")
    print(m.loc[sorted(m.index, key=lambda k: PARAMS_B[k])].round(2).to_string())

    # ---- Figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.6))
    show = [("attention − moyenne", "#2a78d6"), ("prototypes − multi-têtes", "#d65f2a"),
            ("ancrés − prototypes", "#3a9e5c"), ("perte UniMER − CE", "#8a5ac2")]
    for ax, ds_sel, title in [(axs[0], ["meld"], "(a) MELD : écart de macro-F1"),
                              (axs[1], ["emorynlp", "m3ed"], "(b) EmoryNLP + M3ED : écart de macro-F1")]:
        for j, (name, col) in enumerate(show):
            g = S[(S.comparaison == name) & S.dataset.isin(ds_sel)]
            g = g.groupby(["model", "params_B", "encodeur"]).agg(d=("delta_mf1", "mean"), lo=("ic_bas", "mean"),
                                                                  hi=("ic_haut", "mean")).reset_index()
            if not len(g):
                continue
            dec = g[~g.encodeur].sort_values("params_B")
            x = dec.params_B * (1 + (j - 1.5) * 0.03)
            ax.errorbar(x, dec.d, yerr=[dec.d - dec.lo, dec.hi - dec.d], fmt="o-", ms=4, lw=1, capsize=2,
                        color=col, label=name)
            enc = g[g.encodeur]
            if len(enc):
                ax.errorbar(enc.params_B * (1 + (j - 1.5) * 0.03), enc.d, yerr=[enc.d - enc.lo, enc.hi - enc.d],
                            fmt="s", ms=5, mfc="white", lw=1, capsize=2, color=col)
        ax.axhline(0, color="#3d3d3a", lw=.8); ax.set_xscale("log")
        ax.set_xticks([0.27, 0.5, 1.0, 1.5], ["0,27B", "0,5B", "1B", "1,5B"]); ax.minorticks_off()
        ax.set_xlabel("paramètres du backbone (échelle log)"); ax.set_ylabel("Δ macro-F1 (pp)"); ax.set_title(title)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.07), frameon=False)
    g = S[(S.comparaison == "perte UniMER − CE")].groupby(["model", "params_B", "encodeur", "dataset"]).delta_acc.mean().reset_index()
    for ds, col in zip(["meld", "emorynlp", "m3ed", "dailydialog"], ["#2a78d6", "#e8a02e", "#3a9e5c", "#c23b3b"]):
        gg = g[(g.dataset == ds) & ~g.encodeur].sort_values("params_B")
        if len(gg):
            axs[2].plot(gg.params_B, gg.delta_acc, "o-", ms=4, color=col, label=ds)
    axs[2].axhline(0, color="#3d3d3a", lw=.8); axs[2].set_xscale("log")
    axs[2].set_xticks([0.27, 0.5, 1.0, 1.5], ["0,27B", "0,5B", "1B", "1,5B"]); axs[2].minorticks_off()
    axs[2].set_xlabel("paramètres du backbone (échelle log)"); axs[2].set_ylabel("Δ exactitude (pp)")
    axs[2].set_title("(c) perte UniMER − CE : exactitude"); axs[2].legend(fontsize=7)
    plt.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig17_scale.{ext}", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
