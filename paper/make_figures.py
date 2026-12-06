"""Génère toutes les figures du papier intermédiaire (paper/figs/*.pdf) à partir des résultats.

Usage : .venv/bin/python paper/make_figures.py
"""
from __future__ import annotations

import csv
import sys
import glob
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "paper" / "figs"
FIG.mkdir(parents=True, exist_ok=True)
NUMS = {}  # chiffres réutilisés dans le texte

LABELS = ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]
PAPER_ORDER = ["neutral", "anger", "disgust", "fear", "joy", "sadness", "surprise"]
SHORT = {"neutral": "neu", "joy": "joy", "surprise": "sur", "anger": "ang", "sadness": "sad", "disgust": "dis", "fear": "fea"}

# Palette validée (dataviz, mode clair) : rôle -> couleur, ordre fixe
C = {"prototype": "#2a78d6", "multihead": "#eb6834", "single": "#eb6834", "mean": "#1baf7a",
     "logreg": "#6250d6", "paper": "#8a8a85", "true": "#3d3d3a"}
NAME = {"prototype": "Prototypes (UniMER)", "multihead": "Multi-têtes (w/o Proto)", "single": "Une tête",
        "mean": "Moyenne", "logreg": "Gelé + logreg"}
TICK = {"prototype": "Prototypes\n(UniMER)", "multihead": "Multi-têtes\n(w/o Proto)", "single": "Une tête",
        "mean": "Moyenne", "logreg": "Gelé +\nlogreg"}
MARK = {"prototype": "o", "multihead": "s", "single": "s", "mean": "^", "logreg": "D"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#8a8a85", "axes.linewidth": 0.6,
    "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.labelcolor": "#0b0b0b",
    "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})
COL1, COL2 = 3.1, 6.3  # largeurs ACL (une colonne, deux colonnes), en pouces


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


def load_runs(pattern):
    runs = []
    for f in sorted(glob.glob(str(ROOT / pattern))):
        r = json.load(open(f))
        runs.append(r)
    return runs


def ms(xs):
    return (st.mean(xs), st.stdev(xs) if len(xs) > 1 else 0.0)


# ---------------------------------------------------------------- Fig. 1 : ablation de l'article
def fig_paper_ablation():
    # Tab. 7 (graine 42) et moyennes 5 graines publiées (tab. 3, 4, 5)
    d = {"MELD\n(18:1)": dict(all=58.7, wo=57.3, mean=57.3, sd=1.3),
         "M3ED\n(11:1 annoncé)": dict(all=45.7, wo=45.3, mean=45.9, sd=0.3),
         "AkaCE\n(25:1)": dict(all=45.0, wo=41.0, mean=43.2, sd=1.5)}
    names = list(d)
    rep = [d[n]["all"] - d[n]["wo"] for n in names]
    vsm = [d[n]["mean"] - d[n]["wo"] for n in names]
    sd = [d[n]["sd"] for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(COL1, 2.0))
    w = 0.36
    ax.bar(x - w / 2 - 0.01, rep, w, color=C["paper"], label="Annoncé : graine 42 − w/o Proto")
    ax.bar(x + w / 2 + 0.01, vsm, w, color=C["prototype"], label="Moyenne 5 graines − w/o Proto",
           yerr=sd, capsize=2, error_kw=dict(lw=0.8, ecolor="#3d3d3a"))
    for i in range(len(names)):
        ax.text(x[i] - w / 2, rep[i] + 0.12, f"+{rep[i]:.1f}", ha="center", fontsize=6.5)
        ax.text(x[i] + w / 2, max(vsm[i], 0) + sd[i] + 0.12, f"{vsm[i]:+.1f}", ha="center", fontsize=6.5)
    ax.axhline(0, color="#8a8a85", lw=0.6)
    ax.set_xticks(x, names)
    ax.set_ylabel("Gain du pooling par prototypes\n(pp de macro-F1)")
    ax.set_ylim(-0.6, 6.4)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "fig1_paper_ablation")


# ---------------------------------------------------------------- Fig. 2 : déséquilibre M3ED
def fig_imbalance():
    paper = {"neutral": 9746, "anger": 3681, "joy": 3142, "sadness": 2898, "surprise": 2204, "disgust": 1856, "fear": 922}
    cnt = Counter()
    for f in glob.glob(str(ROOT / "data/processed/m3ed/*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if r.get("label"):
                cnt[r["label"]] += 1
    if not cnt:   # données non redistribuées absentes : effectifs déjà comptés et versionnés
        cnt = Counter(json.load(open(ROOT / "paper/figs/numbers.json"))["m3ed_counts"])
    order = sorted(paper, key=lambda k: -paper[k])
    x = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 1.9), gridspec_kw=dict(width_ratios=[1.7, 1]))
    ax = axes[0]
    w = 0.38
    ax.bar(x - w / 2 - 0.01, [paper[k] for k in order], w, color=C["paper"], label="Article (tab. 2)")
    ax.bar(x + w / 2 + 0.01, [cnt[k] for k in order], w, color=C["prototype"], label="Annotations officielles (final_main_emo)")
    ax.set_yscale("log")
    ax.set_xticks(x, order, rotation=25, ha="right")
    ax.set_ylabel("Énoncés (échelle log)")
    ax.set_title("(a) M3ED : effectifs par classe", loc="left")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="x", visible=False)
    NUMS["m3ed_counts"] = dict(cnt)
    ratio_m3ed = max(cnt.values()) / min(cnt.values())
    ax = axes[1]
    ds = ["MELD", "M3ED", "AkaCE"]
    ann = [18, 11, 25]
    meas = [18.0, ratio_m3ed, 22.2]
    xx = np.arange(3)
    ax.bar(xx - w / 2 - 0.01, ann, w, color=C["paper"], label="Annoncé")
    ax.bar(xx + w / 2 + 0.01, meas, w, color=C["prototype"], label="Mesuré")
    for i in range(3):
        ax.text(xx[i] - w / 2, ann[i] + 0.6, f"{ann[i]}", ha="center", fontsize=6.5)
        ax.text(xx[i] + w / 2, meas[i] + 0.6, f"{meas[i]:.0f}", ha="center", fontsize=6.5)
    ax.set_xticks(xx, ds)
    ax.set_ylabel("Ratio max/min")
    ax.set_title("(b) Ratio de déséquilibre", loc="left")
    ax.set_ylim(0, 30)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="x", visible=False)
    NUMS["m3ed_ratio"] = ratio_m3ed
    save(fig, "fig2_imbalance")


# ---------------------------------------------------------------- Fig. 3 : sous-ensemble CPU, 2 backbones
def fig_cpu_subset():
    variants = ["logreg", "mean", "single", "prototype"]
    models = [("gemma-3-270m-it", "Gemma-3-270M"), ("qwen2.5-0.5b-instruct", "Qwen2.5-0.5B")]
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.0), sharey=True)
    NUMS["cpu"] = {}
    for ax, (d, title) in zip(axes, models):
        for i, v in enumerate(variants):
            runs = [r for r in load_runs(f"results/cpu_repro/{d}/*_{v}_s*.json")]
            vals = [r["mf1"] * 100 for r in runs]
            m, s = ms(vals)
            NUMS["cpu"][(d, v)] = (m, s, ms([r["acc"] * 100 for r in runs])[0])
            ax.bar(i, m, 0.62, color=C[v], alpha=0.25)
            jit = np.linspace(-0.16, 0.16, len(vals))
            ax.scatter(i + jit, vals, s=14, color=C[v], marker=MARK[v], zorder=3, edgecolor="white", linewidth=0.5)
            ax.errorbar(i, m, yerr=s, color="#3d3d3a", capsize=3, lw=0.8)
            ax.text(i, m + s + 1.0, f"{m:.1f}", ha="center", fontsize=6.5)
        ax.axhline(9.3, color=C["paper"], ls="--", lw=0.8, label="« toujours neutral »")
        ax.legend(frameon=False, loc="upper center", fontsize=6)
        ax.set_xticks(range(4), [TICK[v] for v in variants])
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Macro-F1 test (%)")
    axes[0].set_ylim(0, 33)
    save(fig, "fig3_cpu_subset")


# ---------------------------------------------------------------- MELD complet : chargement
POOL = ["prototype", "multihead", "mean"]
SEEDS = [42, 123, 456, 789, 2024]


def meld_full():
    runs = {}
    for r in load_runs("results/meld_full/ep1_meld_*.json"):
        runs[(r["config"]["pooling"], r["config"]["seed"])] = r
    return runs


# ---------------------------------------------------------------- Fig. 4 : graines et Δ appariés
def fig_seeds(runs):
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.1), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axes[0]
    for s in SEEDS:  # lignes grises reliant les poolings d'une même graine
        ax.plot(range(3), [runs[(p, s)]["mf1"] * 100 for p in POOL], color="#c3c2b7", lw=0.6, zorder=1)
    NUMS["full"] = {}
    for i, p in enumerate(POOL):
        vals = [runs[(p, s)]["mf1"] * 100 for s in SEEDS]
        m, sd = ms(vals)
        NUMS["full"][p] = {k: ms([runs[(p, s)][k] * 100 for s in SEEDS]) for k in ("acc", "wf1", "mf1")}
        NUMS["full"][p]["fear"] = ms([runs[(p, s)]["per_class_f1"][6] * 100 for s in SEEDS])
        NUMS["full"][p]["disgust"] = ms([runs[(p, s)]["per_class_f1"][5] * 100 for s in SEEDS])
        ax.scatter([i] * 5, vals, s=16, color=C[p], marker=MARK[p], zorder=3, edgecolor="white", linewidth=0.5)
        ax.errorbar(i + 0.2, m, yerr=sd, fmt="_", color="#3d3d3a", capsize=3, lw=0.9, ms=10)
        ax.text(i + 0.3, m, f"{m:.1f}±{sd:.1f}", va="center", fontsize=6.5)
    ax.axhline(9.3, color=C["paper"], ls="--", lw=0.8)
    ax.text(2.55, 9.9, "« toujours neutral »", ha="right", fontsize=6, color="#52514e")
    ax.set_xticks(range(3), [TICK[p] for p in POOL])
    ax.set_xlim(-0.3, 3.05)
    ax.set_ylabel("Macro-F1 test (%)")
    ax.set_title("(a) Macro-F1 par graine", loc="left")
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    from unimer_repro.loss_metrics import paired_permutation_test
    deltas, pvals = [], []
    for s in SEEDS:
        a, b = runs[("prototype", s)], runs[("multihead", s)]
        deltas.append((a["mf1"] - b["mf1"]) * 100)
        pvals.append(paired_permutation_test(a["y_true"], a["y_pred"], b["y_pred"], n=999, seed=0))
    cols = [C["prototype"] if d > 0 else C["multihead"] for d in deltas]
    ax.bar(range(5), deltas, 0.6, color=cols)
    for i, (d, p) in enumerate(zip(deltas, pvals)):
        ax.text(i, d + (0.6 if d >= 0 else -0.6), f"p={p:.3f}" if p >= 0.001 else "p<0,001",
                ha="center", va="bottom" if d >= 0 else "top", fontsize=6)
    m, sd = ms(deltas)
    ax.axhspan(m - sd, m + sd, color=C["paper"], alpha=0.15, lw=0)
    ax.axhline(m, color="#3d3d3a", lw=0.8, ls="--", label=f"moyenne {m:+.1f} ± {sd:.1f}")
    ax.axhline(1.4, color=C["paper"], lw=0.8, ls=":", label="gain annoncé (+1,4)")
    ax.axhline(0, color="#8a8a85", lw=0.6)
    ax.set_xticks(range(5), [str(s) for s in SEEDS])
    ax.set_xlabel("Graine")
    ax.set_ylabel("Δ macro-F1 (pp)")
    ax.set_ylim(-13, 19)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=6)
    ax.set_title("(b) Δ prototypes − multi-têtes", loc="left")
    ax.grid(axis="x", visible=False)
    NUMS["delta"] = (deltas, pvals, m, sd)
    save(fig, "fig4_meld_seeds")


# ---------------------------------------------------------------- Fig. 5 : figure 2 de l'article
def fig_fig2(runs):
    base = [("text-\nCNN", 3.2, 8.7), ("Dialogue-\nRNN", 10.8, 6.9), ("LR-GCN", 0.0, 10.7), ("MGLRA", 0.0, 0.0),
            ("UniMER\n(article)", 39.6, 48.1)]
    ours = []
    for p in ["mean", "multihead", "prototype"]:
        f = [runs[(p, s)]["per_class_f1"][6] * 100 for s in SEEDS]
        d = [runs[(p, s)]["per_class_f1"][5] * 100 for s in SEEDS]
        ours.append((TICK[p].split("\n")[0] + "\n(nous)", ms(f), ms(d)))
    fig, ax = plt.subplots(figsize=(COL2, 2.1))
    w = 0.38
    n = len(base) + len(ours)
    x = np.arange(n) + np.array([0] * len(base) + [0.6] * len(ours))
    fear_c, dis_c = "#2a78d6", "#eb6834"
    for i, (nm, f, d) in enumerate(base):
        ax.bar(x[i] - w / 2 - 0.01, f, w, color=fear_c, alpha=0.45)
        ax.bar(x[i] + w / 2 + 0.01, d, w, color=dis_c, alpha=0.45)
        ax.text(x[i] - w / 2, f + 0.8, f"{f:.1f}", ha="center", fontsize=6)
        ax.text(x[i] + w / 2, d + 0.8, f"{d:.1f}", ha="center", fontsize=6)
    for j, (nm, (fm, fs), (dm, ds)) in enumerate(ours):
        i = len(base) + j
        ax.bar(x[i] - w / 2 - 0.01, fm, w, color=fear_c, yerr=fs, capsize=2, error_kw=dict(lw=0.7))
        ax.bar(x[i] + w / 2 + 0.01, dm, w, color=dis_c, yerr=ds, capsize=2, error_kw=dict(lw=0.7))
        ax.text(x[i] - w / 2, fm + fs + 0.8, f"{fm:.1f}", ha="center", fontsize=6)
        ax.text(x[i] + w / 2, dm + ds + 0.8, f"{dm:.1f}", ha="center", fontsize=6)
    ax.axvline((x[len(base) - 1] + x[len(base)]) / 2, color="#8a8a85", lw=0.6, ls="--")
    ax.text(x[2], 50, "Publié (fig. 2 de l'article, multimodal)", ha="center", fontsize=6.5, color="#52514e")
    ax.text(x[-2], 50, "Nous : Gemma-3-270M, texte seul, 5 graines", ha="center", fontsize=6.5, color="#52514e")
    ax.set_xticks(x, [b[0] for b in base] + [o[0] for o in ours])
    ax.set_ylabel("F1 (%)")
    ax.set_ylim(0, 54)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=fear_c, label="Fear"), Patch(color=dis_c, label="Disgust")],
              frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    ax.grid(axis="x", visible=False)
    save(fig, "fig5_rare_f1")


# ---------------------------------------------------------------- Fig. 6 : distribution prédite
def fig_pred_dist(runs):
    y = np.array(runs[("prototype", 42)]["y_true"])
    true = np.bincount(y, minlength=7) / len(y) * 100
    order = [LABELS.index(k) for k in PAPER_ORDER]
    fig, ax = plt.subplots(figsize=(COL2, 2.0))
    x = np.arange(7)
    w = 0.2
    ax.bar(x - 1.5 * w, true[order], w, color=C["true"], label="Distribution réelle (test)")
    NUMS["pred_dist"] = {}
    for k, p in enumerate(POOL):
        dists = np.array([np.bincount(runs[(p, s)]["y_pred"], minlength=7) / len(y) * 100 for s in SEEDS])
        m, lo, hi = dists.mean(0), dists.min(0), dists.max(0)
        NUMS["pred_dist"][p] = (m, lo, hi)
        xs = x + (k - 0.5) * w
        ax.bar(xs, m[order], w, color=C[p], label=NAME[p] + " (moy. 5 graines)")
        ax.vlines(xs, lo[order], hi[order], color="#3d3d3a", lw=0.7)
    ax.set_xticks(x, PAPER_ORDER)
    ax.set_ylabel("Part des énoncés (%)")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_ylim(0, 62)
    ax.grid(axis="x", visible=False)
    save(fig, "fig6_pred_distribution")


# ---------------------------------------------------------------- Fig. 7 : courbes dev
def fig_dev_curves(runs):
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 1.9), sharey=True)
    NUMS["best_steps"] = {}
    for ax, p in zip(axes, POOL):
        bs = []
        for s in SEEDS:
            h = runs[(p, s)]["history"]
            steps = [e["step"] for e in h]
            mf = [e["dev_mf1"] * 100 for e in h]
            ax.plot(steps, mf, color=C[p], lw=1.0, alpha=0.85)
            b = int(np.argmax(mf))
            ax.scatter(steps[b], mf[b], s=14, color=C[p], edgecolor="#0b0b0b", linewidth=0.6, zorder=3)
            bs.append(steps[b])
        NUMS["best_steps"][p] = bs
        ax.set_title(NAME[p], loc="left")
        ax.set_xlabel("Pas d'optimisation")
        ax.axvline(209, color="#8a8a85", lw=0.6, ls=":")
    axes[0].set_ylabel("Macro-F1 dev (%)")
    axes[2].text(205, 2, "fin de\nl'époque", ha="right", fontsize=6, color="#52514e")
    save(fig, "fig7_dev_curves")


# ---------------------------------------------------------------- Fig. 8 : matrices de confusion
def fig_confusion(runs):
    paper = np.array([[83, 2, 1, 1, 6, 2, 5], [16, 61, 3, 1, 6, 4, 8], [22, 18, 46, 1, 1, 6, 6],
                      [32, 6, 4, 36, 4, 6, 12], [18, 4, 1, 0, 69, 1, 7], [31, 11, 1, 4, 8, 40, 5],
                      [11, 9, 1, 1, 9, 1, 67]], dtype=float)
    idx = [LABELS.index(k) for k in PAPER_ORDER]
    cm = np.zeros((7, 7))
    for s in SEEDS:
        r = runs[("prototype", s)]
        cm += confusion_matrix(r["y_true"], r["y_pred"], labels=idx)
    ours = cm / cm.sum(1, keepdims=True) * 100
    NUMS["cm_diag"] = np.diag(ours)
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.25))
    ticks = [SHORT[k] for k in PAPER_ORDER]
    for ax, M, t, cmap, vmin, vmax in [
        (axes[0], paper, "(a) Article (multimodal, 12B)", "Blues", 0, 85),
        (axes[1], ours, "(b) Nous, prototypes", "Blues", 0, 85),
        (axes[2], ours - paper, "(c) (b) − (a), en pp", "RdBu_r", -45, 45)]:
        im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax)
        for i in range(7):
            for j in range(7):
                v = M[i, j]
                dark = (abs(v) > 0.6 * vmax)
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=5.5, color="white" if dark else "#0b0b0b")
        ax.set_xticks(range(7), ticks, fontsize=6)
        ax.set_yticks(range(7), ticks, fontsize=6)
        ax.set_title(t, loc="left", fontsize=7)
        ax.grid(False)
        ax.set_xlabel("prédit", fontsize=6.5)
    axes[0].set_ylabel("vrai", fontsize=6.5)
    save(fig, "fig8_confusion")


# ---------------------------------------------------------------- Fig. 9 : démographie
def fig_demographics():
    rows = {r["gender"]: r for r in csv.DictReader(open(ROOT / "data/demographics/emotion_by_gender.csv")) if r["split"] == "all"}
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 1.9), gridspec_kw=dict(width_ratios=[1.5, 1]))
    ax = axes[0]
    x = np.arange(7)
    w = 0.38
    # couleurs neutres (le genre n'est pas une série du système de pooling)
    for k, (g, col, lab) in enumerate([("female", "#6250d6", "Locutrices"), ("male", "#eda100", "Locuteurs")]):
        vals = [float(rows[g][f"%{e}"]) for e in PAPER_ORDER]
        ax.bar(x + (k - 0.5) * (w + 0.02), vals, w, color=col, label=f"{lab} (n={int(rows[g]['n'])})")
    ax.set_xticks(x, PAPER_ORDER, rotation=25, ha="right")
    ax.set_ylabel("Part des énoncés (%)")
    ax.set_title("(a) MELD : émotion × genre", loc="left")
    ax.legend(frameon=False)
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    ns, mde = [], []
    for r in csv.DictReader(open(ROOT / "data/demographics/power_mf1.csv")):
        if r["scenario"].startswith("groupe équilibré"):
            ns.append(int(r["scenario"].split("n=")[1].split()[0]))
            mde.append(float(r["mde_80pct_pp"]))
    ax.plot(ns, mde, color="#2a78d6", lw=2, marker="o", ms=4)
    ax.axhline(3, color=C["paper"], ls="--", lw=0.8)
    ax.text(ns[-1], 3.4, "écart visé : 3 pp", ha="right", fontsize=6, color="#52514e")
    ax.scatter([1245], [8.48], s=24, color="#e34948", zorder=3)
    ax.annotate("test MELD\nactuel (8,5)", (1245, 8.48), (1700, 12), fontsize=6, arrowprops=dict(arrowstyle="-", lw=0.5))
    ax.set_xscale("log")
    ax.set_xticks([300, 1000, 2000, 5000], ["300", "1 000", "2 000", "5 000"])
    ax.minorticks_off()
    ax.set_xlabel("Énoncés de test par groupe")
    ax.set_ylabel("Écart détectable (pp mF1)")
    ax.set_title("(b) Puissance statistique", loc="left")
    save(fig, "fig9_demographics")


# ---------------------------------------------------------------- Niveau gelé : Q1, perte, Q2, Q3
MODELS_Q1 = ["gemma-3-270m-it", "Qwen2.5-0.5B-Instruct", "xlm-roberta-large", "gemma-3-1b-it", "Qwen2.5-1.5B-Instruct"]
SHORTM = {"gemma-3-270m-it": "Gemma-270M", "Qwen2.5-0.5B-Instruct": "Qwen-0,5B", "xlm-roberta-large": "XLM-R-L",
          "gemma-3-1b-it": "Gemma-1B", "Qwen2.5-1.5B-Instruct": "Qwen-1,5B"}
LOSSN = {"unimer": "perte UniMER", "ce": "entropie croisée", "la": "logit adjustment", "wce": "CE pondérée"}


def tier_a():
    sys.path.insert(0, str(ROOT / "analysis"))
    import pandas as pd
    import tierA_summary as ts
    df = ts.load()
    df = pd.concat([df.reset_index(drop=True), ts.rare_share(df).reset_index(drop=True)], axis=1)
    full = df[(df.group == "all") & (df.n == "full")]
    return ts, df, full


def fig_q1(full):
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.3), sharey=True)
    pools = ["mean", "multihead", "prototype"]
    w = 0.26
    for ax, loss in zip(axs, ["unimer", "ce"]):
        g = full[(full.dataset == "meld") & (full.loss == loss)]
        x = np.arange(len(MODELS_Q1))
        for i, p in enumerate(pools):
            s = g[g.pool == p].groupby("model").mf1.agg(["mean", "std"]).reindex(MODELS_Q1) * 100
            ax.bar(x + (i - 1) * w, s["mean"], w * 0.92, yerr=s["std"], color=C[p], label=NAME[p].split(" (")[0],
                   error_kw=dict(lw=0.6, capsize=1.2))
            NUMS[f"q1_{loss}_{p}"] = s["mean"].round(1).to_dict()
        ax.set_xticks(x, [SHORTM[m] for m in MODELS_Q1], rotation=25, ha="right")
        ax.set_title(f"({'ab'[loss == 'ce']}) {LOSSN[loss]}", loc="left")
        ax.set_ylim(0, 52)
    axs[0].set_ylabel("macro-F1 test (%)")
    axs[0].legend(ncol=3, loc="upper left", frameon=False, fontsize=6.5, columnspacing=0.8)
    save(fig, "fig10_q1_backbones")


def fig_forest(ts, full):
    import pandas as pd
    D = ts.paired(full, "prototype", "multihead")
    D = D[D.loss.isin(["unimer", "ce"])]
    D = D.sort_values(["dataset", "model", "loss"]).reset_index(drop=True)
    from scipy.stats import binomtest
    k = int((D.delta > 0).sum())
    NUMS["forest"] = {"k": k, "n": len(D), "mean": round(D.delta.mean(), 2), "p": binomtest(k, len(D)).pvalue}
    fig, ax = plt.subplots(figsize=(COL1, 3.2))
    y = np.arange(len(D))[::-1]
    for loss, mk in [("unimer", "o"), ("ce", "s")]:
        m = D.loss == loss
        ax.errorbar(D.delta[m], y[m], xerr=D.sd[m], fmt=mk, ms=3.5, lw=0.7, capsize=1.5,
                    color=C["prototype"] if loss == "unimer" else C["multihead"], label=LOSSN[loss])
    ax.axvline(0, color=C["true"], lw=0.8)
    ax.set_yticks(y, [f"{d.upper() if d != 'emorynlp' else 'EmoryNLP'} · {SHORTM.get(m, m)}" .replace("MELD", "MELD").replace("M3ED", "M3ED").replace("AKACE", "AkaCE")
                      for d, m in zip(D.dataset, D.model)], fontsize=6)
    ax.set_xlabel("Δ macro-F1, prototypes − multi-têtes (pp)")
    ax.legend(frameon=True, fontsize=6, loc="lower right", framealpha=0.9, edgecolor="none")
    ax.set_title(f"Prototypes > multi-têtes : {k}/{len(D)}", loc="left")
    save(fig, "fig11_forest")


def fig_loss(full):
    g = full[(full.dataset == "meld") & (full.pool.isin(["multihead", "prototype"]))]
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.2))
    losses = ["unimer", "ce"]
    x = np.arange(len(MODELS_Q1))
    for i, l in enumerate(losses):
        s = g[g.loss == l].groupby("model").agg(acc=("acc", "mean"), neu=("pred_neutral", "mean")).reindex(MODELS_Q1) * 100
        col = C["prototype"] if l == "unimer" else C["multihead"]
        axs[0].bar(x + (i - .5) * .38, s.acc, .35, color=col, label=LOSSN[l])
        axs[1].bar(x + (i - .5) * .38, s.neu, .35, color=col, label=LOSSN[l])
        NUMS[f"loss_{l}"] = {"acc": s.acc.round(1).to_dict(), "neu": s.neu.round(1).to_dict()}
    axs[1].axhline(48.1, color=C["true"], lw=0.8, ls="--")
    axs[1].text(len(x) - .5, 49.5, "vraie part (48 %)", ha="right", fontsize=6, color=C["true"])
    for ax, t in zip(axs, ["(a) Exactitude (%)", "(b) Part prédite « neutral » (%)"]):
        ax.set_xticks(x, [SHORTM[m] for m in MODELS_Q1], rotation=25, ha="right")
        ax.set_title(t, loc="left")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=6.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.08))
    save(fig, "fig12_loss")


def fig_q2(full):
    g = full[(full.model == "gemma-3-1b-it") & (full.seed.isin([42, 123, 456]))]
    ds = ["emorynlp", "meld", "m3ed", "akace"]
    DN = {"emorynlp": "EmoryNLP\n(en, 4,5:1)", "meld": "MELD\n(en, 18:1)", "m3ed": "M3ED\n(zh, 25:1)", "akace": "AkaCE\n(ak, 22:1)"}
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.2), sharey=True)
    x = np.arange(len(ds))
    for ax, loss in zip(axs, ["unimer", "ce"]):
        for i, p in enumerate(["multihead", "prototype"]):
            s = g[(g.loss == loss) & (g.pool == p)].groupby("dataset").mf1.agg(["mean", "std"]).reindex(ds) * 100
            ax.bar(x + (i - .5) * .38, s["mean"], .35, yerr=s["std"], color=C[p], label=NAME[p],
                   error_kw=dict(lw=0.6, capsize=1.2))
            NUMS[f"q2_{loss}_{p}"] = s["mean"].round(1).to_dict()
        ax.set_xticks(x, [DN[d] for d in ds], fontsize=6.5)
        ax.set_title(f"({'ab'[loss == 'ce']}) {LOSSN[loss]}", loc="left")
    axs[0].set_ylabel("macro-F1 test (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=6.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.08))
    save(fig, "fig13_q2_datasets")


def fig_q3(ts, df):
    import pandas as pd
    d1 = df[(df.model == "gemma-3-1b-it") & (df.seed.isin([42, 123, 456]))]
    ph = ts.q3_posthoc(d1)
    ph = ph[ph.pool.isin(["multihead", "prototype"]) & ph.loss.isin(["unimer", "ce"])]
    mx = ts.q3_matrix(df[df.model == "gemma-3-1b-it"])
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.5), gridspec_kw={"width_ratios": [1.45, 1]})
    fig.subplots_adjust(wspace=0.55)
    groups = [("meld", "speaker_gender", "female", "MELD · F"), ("meld", "speaker_gender", "male", "MELD · H"),
              ("m3ed", "speaker_gender", "female", "M3ED · F"), ("m3ed", "speaker_gender", "male", "M3ED · H"),
              ("m3ed", "speaker_age", "child", "M3ED · enfants"), ("m3ed", "speaker_age", "young", "M3ED · jeunes"),
              ("m3ed", "speaker_age", "mid", "M3ED · adultes"), ("m3ed", "speaker_age", "old", "M3ED · âgés")]
    ax = axs[0]
    for j, (d, a, v, lab) in enumerate(groups):
        s = ph[(ph.dataset == d) & (ph.attr == a) & (ph.value == v)]
        n = int(s.n_test.iloc[0]) if len(s) else 0
        ax.bar(j, 100 * s.mf1.mean(), .7, yerr=100 * s.mf1.std(), color=C["prototype"] if "MELD" in lab else C["mean"],
               error_kw=dict(lw=0.6, capsize=1.2))
        ax.text(j, 2, f"n={n}", ha="center", fontsize=5.5, color="white", rotation=90, va="bottom")
        NUMS[f"q3_{d}_{v}"] = round(100 * s.mf1.mean(), 1)
    ax.set_xticks(range(len(groups)), [g[3] for g in groups], fontsize=6, rotation=35, ha="right")
    ax.set_ylabel("macro-F1 test (%)")
    ax.set_title("(a) Modèles entraînés sur tout le train", loc="left")
    ax = axs[1]
    m = mx[(mx.attr == "speaker_gender")].groupby(["dataset", "train", "test"]).mf1.mean().unstack("test") * 100
    rows = [("meld", "all", "MELD mixte"), ("meld", "speaker_gender-female", "MELD femmes"), ("meld", "speaker_gender-male", "MELD hommes"),
            ("m3ed", "all", "M3ED mixte"), ("m3ed", "speaker_gender-female", "M3ED femmes"), ("m3ed", "speaker_gender-male", "M3ED hommes")]
    M = np.array([[m.loc[(d, t), "female"], m.loc[(d, t), "male"]] for d, t, _ in rows])
    im = ax.imshow(M, cmap="Blues", vmin=M.min() - 5, vmax=M.max() + 2, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(2):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=6.5,
                    color="white" if M[i, j] > M.min() + 0.6 * (M.max() - M.min()) else C["true"])
    ax.set_xticks([0, 1], ["test femmes", "test hommes"], fontsize=6.5)
    ax.set_yticks(range(len(rows)), [r[2] for r in rows], fontsize=6.5)
    ax.grid(False)
    ax.set_title("(b) Entraînement par groupe (eff. égal)", loc="left")
    save(fig, "fig14_q3_groups")


def fig_lora_ce():
    import pandas as pd
    rows = []
    for f in glob.glob(str(ROOT / "results/meld_full/ep1*_meld_gemma-3-270m-it_*_s*.json")):
        r = json.load(open(f)); c = r["config"]
        if c["seed"] not in (42, 123, 456):
            continue
        p = np.array(r["y_pred"])
        rows.append({"loss": "ce" if c["tag"] == "ep1ce_" else "unimer", "pool": c["pooling"], "mf1": 100 * r["mf1"],
                     "acc": 100 * r["acc"], "neu": 100 * (p == 0).mean(), "dis": 100 * (p == 5).mean()})
    L = pd.DataFrame(rows)
    if not (L.loss == "ce").any():
        return None
    t = L.groupby(["pool", "loss"]).agg(["mean", "std", "size"])
    NUMS["lora_ce"] = {f"{a}|{b}": {k: round(float(t.loc[(a, b), (k, "mean")]), 1) for k in ["mf1", "acc", "neu", "dis"]}
                       | {"n": int(t.loc[(a, b), ("mf1", "size")])} for a, b in t.index}
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 2.0))
    pools = ["mean", "multihead", "prototype"]
    x = np.arange(3)
    for i, l in enumerate(["unimer", "ce"]):
        col = C["prototype"] if l == "unimer" else C["multihead"]
        for ax, k in zip(axs, ["mf1", "acc", "dis"]):
            s = [t.loc[(p, l), (k, "mean")] if (p, l) in t.index else np.nan for p in pools]
            e = [t.loc[(p, l), (k, "std")] if (p, l) in t.index else np.nan for p in pools]
            ax.bar(x + (i - .5) * .38, s, .35, yerr=e, color=col, label=LOSSN[l], error_kw=dict(lw=0.6, capsize=1.2))
    for ax, ttl in zip(axs, ["(a) macro-F1", "(b) Exactitude", "(c) Part prédite « disgust »"]):
        ax.set_xticks(x, [NAME[p].split(" (")[0] for p in pools], fontsize=6.5, rotation=15)
        ax.set_title(ttl, loc="left")
    axs[2].axhline(2.6, color=C["true"], lw=0.8, ls="--")
    axs[2].set_ylim(bottom=0)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=6.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.1))
    save(fig, "fig15_lora_loss")
    return t


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    fig_paper_ablation()
    fig_imbalance()
    fig_cpu_subset()
    R = meld_full()
    fig_seeds(R)
    fig_fig2(R)
    fig_pred_dist(R)
    fig_dev_curves(R)
    fig_confusion(R)
    fig_demographics()
    ts, df, full = tier_a()
    fig_q1(full)
    fig_forest(ts, full)
    fig_loss(full)
    fig_q2(full)
    fig_q3(ts, df)
    fig_lora_ce()
    out = {}
    for k, v in NUMS.items():
        out[str(k)] = v if not isinstance(v, dict) else {str(a): (b.tolist() if hasattr(b, "tolist") else b) for a, b in v.items()}
    (FIG / "numbers.json").write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print("OK", sorted(p.name for p in FIG.glob("*.pdf")))
