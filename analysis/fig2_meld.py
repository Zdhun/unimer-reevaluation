"""Analyse figure 2 (F1 des émotions rares) et figure 3 (matrice de confusion) sur MELD complet.

Usage : python analysis/fig2_meld.py [results/meld_full]
Sélection de la « meilleure graine » sur le DEV (macro-F1), jamais sur le test.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from unimer_repro.loss_metrics import paired_permutation_test  # noqa: E402

LABELS = ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]
FEAR, DISG = LABELS.index("fear"), LABELS.index("disgust")
PAPER_ORDER = ["neutral", "anger", "disgust", "fear", "joy", "sadness", "surprise"]
PAPER_FIG2 = {"text-CNN": (3.2, 8.7), "DialogueRNN": (10.8, 6.9), "LR-GCN": (0.0, 10.7), "MGLRA": (0.0, 0.0),
              "UniMER (article,\nmultimodal, meilleure graine)": (39.6, 48.1)}
PAPER_FIG3 = np.array([[83, 2, 1, 1, 6, 2, 5], [16, 61, 3, 1, 6, 4, 8], [22, 18, 46, 1, 1, 6, 6],
                       [32, 6, 4, 36, 4, 6, 12], [18, 4, 1, 0, 69, 1, 7], [31, 11, 1, 4, 8, 40, 5],
                       [11, 9, 1, 1, 9, 1, 67]]) / 100
NAMES = {"prototype": "prototypes (UniMER)", "multihead": "multi-têtes (w/o Proto)", "mean": "moyenne",
         "anchored": "prototypes ancrés"}


def per_class(y, p):
    return f1_score(y, p, labels=list(range(7)), average=None, zero_division=0)


def boot_ci(y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = np.array([per_class(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))])
    macro = vals.mean(1)
    q = lambda v: (float(np.quantile(v, .025)) * 100, float(np.quantile(v, .975)) * 100)
    return {"fear": q(vals[:, FEAR]), "disgust": q(vals[:, DISG]), "mf1": q(macro)}


def main(res_dir: Path):
    runs = defaultdict(list)
    for f in sorted(res_dir.glob("*.json")):
        r = json.loads(f.read_text())
        c = r["config"]
        if c.get("dataset", "meld") != "meld":
            continue
        key = (c.get("tag", ""), c["model"].split("/")[-1], c["pooling"], c["epochs"])
        runs[key].append(r)
    if not runs:
        print("aucun résultat")
        return

    lines = ["| Config | Pooling | n graines | Acc | wF1 | mF1 | F1 Fear | F1 Disgust | meilleure graine (dev) : Fear / Disgust / mF1 [IC 95 %] |",
             "|---|---|---|---|---|---|---|---|---|"]
    summary = {}
    for key, rs in sorted(runs.items()):
        tag, model, pooling, ep = key
        rs.sort(key=lambda r: r["config"]["seed"])
        m = lambda k: np.array([r[k] for r in rs]) * 100
        pcs = np.array([r["per_class_f1"] for r in rs]) * 100
        best = max(rs, key=lambda r: r["dev"]["mf1"])
        ci = boot_ci(best["y_true"], best["y_pred"])
        bpc = np.array(best["per_class_f1"]) * 100
        fmt = lambda v: f"{v.mean():.1f} ± {v.std(ddof=1) if len(v) > 1 else 0:.1f}"
        lines.append(f"| {tag}{model} ({ep} ép.) | {NAMES.get(pooling, pooling)} | {len(rs)} | {fmt(m('acc'))} | "
                     f"{fmt(m('wf1'))} | {fmt(m('mf1'))} | {fmt(pcs[:, FEAR])} | {fmt(pcs[:, DISG])} | "
                     f"s{best['config']['seed']} : {bpc[FEAR]:.1f} [{ci['fear'][0]:.1f}–{ci['fear'][1]:.1f}] / "
                     f"{bpc[DISG]:.1f} [{ci['disgust'][0]:.1f}–{ci['disgust'][1]:.1f}] / "
                     f"{best['mf1'] * 100:.1f} [{ci['mf1'][0]:.1f}–{ci['mf1'][1]:.1f}] |")
        summary[key] = {"runs": rs, "fear": pcs[:, FEAR], "disgust": pcs[:, DISG], "best": best,
                        "per_class_mean": pcs.mean(0)}

    # Tests appariés prototype contre multihead (même graine, même config).
    tests = ["", "| Config | Graine | ΔmF1 (proto − multi) | p (permutation appariée) | ΔF1 Fear | ΔF1 Disgust |",
             "|---|---|---|---|---|---|"]
    for (tag, model, pooling, ep), s in summary.items():
        if pooling != "prototype" or (tag, model, "multihead", ep) not in summary:
            continue
        other = {r["config"]["seed"]: r for r in summary[(tag, model, "multihead", ep)]["runs"]}
        deltas = []
        for r in s["runs"]:
            o = other.get(r["config"]["seed"])
            if o is None or r["test_ids"] != o["test_ids"]:
                continue
            p = paired_permutation_test(r["y_true"], r["y_pred"], o["y_pred"], "mf1", n=1000)
            d = (r["mf1"] - o["mf1"]) * 100
            deltas.append(d)
            dpc = (np.array(r["per_class_f1"]) - np.array(o["per_class_f1"])) * 100
            tests.append(f"| {tag}{model} ({ep} ép.) | {r['config']['seed']} | {d:+.1f} | {p:.3f} | "
                         f"{dpc[FEAR]:+.1f} | {dpc[DISG]:+.1f} |")
        if deltas:
            tests.append(f"| **moyenne** | {len(deltas)} graines | **{np.mean(deltas):+.1f} ± "
                         f"{np.std(deltas, ddof=1) if len(deltas) > 1 else 0:.1f}** | | | |")

    figdir = res_dir / "figs"
    figdir.mkdir(parents=True, exist_ok=True)
    # Figure 2 : barres F1 Fear / Disgust.
    names = list(PAPER_FIG2)
    fear = [PAPER_FIG2[n][0] for n in names]
    disg = [PAPER_FIG2[n][1] for n in names]
    errf, errd = [0] * len(names), [0] * len(names)
    for (tag, model, pooling, ep), s in summary.items():
        names.append(f"{tag}{model}\n{NAMES.get(pooling, pooling)}\n(texte, {ep} ép., n={len(s['runs'])})")
        fear.append(s["fear"].mean()); disg.append(s["disgust"].mean())
        sd = lambda v: v.std(ddof=1) if len(v) > 1 else 0
        errf.append(sd(s["fear"])); errd.append(sd(s["disgust"]))
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(max(8, 1.25 * len(names)), 4.6))
    ax.bar(x - 0.19, fear, 0.38, yerr=errf, capsize=3, label="Fear", color="#4C72B0")
    ax.bar(x + 0.19, disg, 0.38, yerr=errd, capsize=3, label="Disgust", color="#DD8452")
    for xi, (f_, d_) in enumerate(zip(fear, disg)):
        ax.text(xi - 0.19, f_ + 1, f"{f_:.1f}", ha="center", fontsize=7)
        ax.text(xi + 0.19, d_ + 1, f"{d_:.1f}", ha="center", fontsize=7)
    ax.axvline(len(PAPER_FIG2) - 0.5, color="grey", ls="--", lw=0.8)
    ax.set_xticks(x, names, fontsize=7)
    ax.set_ylabel("F1 (%)")
    ax.set_title("MELD : F1 des émotions rares (gauche : article, fig. 2 ; droite : notre reproduction, moyenne ± é.-t.)",
                 fontsize=9)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figdir / "fig2_meld.png", dpi=200)
    plt.close(fig)

    # Figure 3 : matrice de confusion (meilleure graine sur le dev, pooling prototype), ordre de l'article.
    protos = [s for (t, mdl, p, e), s in summary.items() if p == "prototype"]
    if protos:
        best = max((s["best"] for s in protos), key=lambda r: r["dev"]["mf1"])
        perm = [LABELS.index(l) for l in PAPER_ORDER]
        cm = confusion_matrix(best["y_true"], best["y_pred"], labels=perm, normalize="true")
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
        short = [l[:3] for l in PAPER_ORDER]
        for ax, mat, title, cmap in ((axes[0], PAPER_FIG3, "Article (fig. 3, multimodal)", "Blues"),
                                     (axes[1], cm, f"Nous ({best['config']['model'].split('/')[-1]}, texte, "
                                                   f"s{best['config']['seed']})", "Blues"),
                                     (axes[2], cm - PAPER_FIG3, "Nous − article (pp)", "RdBu_r")):
            vmin, vmax = (-0.3, 0.3) if cmap == "RdBu_r" else (0, 1)
            ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax)
            for i in range(7):
                for j in range(7):
                    ax.text(j, i, f"{mat[i, j] * 100:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if cmap == "Blues" and mat[i, j] > 0.5 else "black")
            ax.set_xticks(range(7), short); ax.set_yticks(range(7), short)
            ax.set_xlabel("prédit"); ax.set_ylabel("vrai"); ax.set_title(title, fontsize=9)
        fig.tight_layout()
        fig.savefig(figdir / "fig3_confusion_meld.png", dpi=200)
        plt.close(fig)

    out = "\n".join(lines + tests)
    (res_dir / "fig2_tables.md").write_text(out + "\n")
    print(out)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "meld_full")
