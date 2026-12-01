"""Agrège results/cpu_repro/*.json : moyennes ± écarts-types, tests appariés, IC bootstrap, confusion.

Usage : .venv/bin/python analysis/summarize_cpu.py [dossier]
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
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from unimer_repro.data import LABELS  # noqa: E402
from unimer_repro.loss_metrics import bootstrap_ci, paired_permutation_test, scores  # noqa: E402

ORDER = ["logreg", "mean", "single", "prototype"]


def main(folder: Path):
    runs = defaultdict(dict)  # pooling -> seed -> res
    for f in sorted(folder.glob("*.json")):
        r = json.loads(f.read_text())
        runs[r["config"]["pooling"]][r["config"]["seed"]] = r
    model = next(iter(next(iter(runs.values())).values()))["config"]["model"]
    any_run = next(iter(next(iter(runs.values())).values()))
    y_true = np.array(any_run["y_true"])
    lines = []
    out = lines.append

    out(f"Backbone : `{model}` | test n={len(y_true)}\n")
    maj = scores(y_true, np.zeros_like(y_true))
    out("### Classifieur « toujours neutral »\n")
    out(f"acc={maj['acc']*100:.1f} | wF1={maj['wf1']*100:.1f} | mF1={maj['mf1']*100:.1f}\n")

    out("### Moyenne ± écart-type sur les graines (%)\n")
    out("| Variante | n graines | Acc | wF1 | mF1 | " + " | ".join(LABELS) + " | diversité têtes (L1) |")
    out("|---" * (6 + len(LABELS)) + "|")
    summary = {}
    for p in ORDER:
        if p not in runs:
            continue
        rs = list(runs[p].values())
        A = {k: np.array([r[k] for r in rs]) * 100 for k in ("acc", "wf1", "mf1")}
        pc = np.array([r["per_class_f1"] for r in rs]) * 100
        div = [r.get("head_diversity_L1") for r in rs if r.get("head_diversity_L1") is not None]
        sd = lambda a: a.std(ddof=1) if len(a) > 1 else 0.0  # noqa: E731
        summary[p] = {k: (v.mean(), sd(v)) for k, v in A.items()}
        cells = [f"{A[k].mean():.1f} ± {sd(A[k]):.1f}" for k in ("acc", "wf1", "mf1")]
        cells += [f"{pc[:, i].mean():.1f} ± {sd(pc[:, i]):.1f}" for i in range(len(LABELS))]
        cells.append(f"{np.mean(div):.3f}" if div else "–")
        out(f"| {p} | {len(rs)} | " + " | ".join(cells) + " |")
    out("")

    out("### Prototype vs une tête : par graine (mF1, test de permutation apparié, IC bootstrap 95 %)\n")
    out("| Graine | mF1 proto | IC95 proto | mF1 single | IC95 single | Δ (pp) | p |")
    out("|---|---|---|---|---|---|---|")
    deltas = []
    for s in sorted(set(runs.get("prototype", {})) & set(runs.get("single", {}))):
        a, b = runs["prototype"][s], runs["single"][s]
        pa, pb = np.array(a["y_pred"]), np.array(b["y_pred"])
        ca, cb = bootstrap_ci(y_true, pa), bootstrap_ci(y_true, pb)
        p = paired_permutation_test(y_true, pa, pb)
        d = (a["mf1"] - b["mf1"]) * 100
        deltas.append(d)
        out(f"| {s} | {a['mf1']*100:.1f} | [{ca[0]*100:.1f}, {ca[1]*100:.1f}] | {b['mf1']*100:.1f} | "
            f"[{cb[0]*100:.1f}, {cb[1]*100:.1f}] | {d:+.1f} | {p:.3f} |")
    if deltas:
        from scipy.stats import wilcoxon
        msg = f"\nΔ moyen = {np.mean(deltas):+.2f} pp (écart-type {np.std(deltas, ddof=1) if len(deltas) > 1 else 0:.2f})"
        if len(deltas) >= 5 and any(deltas):
            msg += f" ; Wilcoxon sur les graines : p = {wilcoxon(deltas).pvalue:.3f}"
        out(msg + "\n")

    # Matrice de confusion de la meilleure variante (mF1 moyenne), meilleure graine affichée à titre illustratif
    best = max((p for p in summary if p != "logreg"), key=lambda p: summary[p]["mf1"][0], default="logreg")
    seed_best = max(runs[best], key=lambda s: runs[best][s]["mf1"])
    yp = np.array(runs[best][seed_best]["y_pred"])
    figs = folder / "figs"
    figs.mkdir(exist_ok=True)
    cm = confusion_matrix(y_true, yp, labels=list(range(len(LABELS))), normalize="true")
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, xticks_rotation=45, colorbar=False, values_format=".2f")
    ax.set_title(f"Confusion normalisée : {best}, graine {seed_best}")
    plt.tight_layout()
    fig.savefig(figs / f"confusion_{best}_s{seed_best}.png", dpi=150)
    out(f"Meilleure variante (mF1 moyenne) : **{best}** ; matrice de confusion (graine {seed_best}) : "
        f"`figs/confusion_{best}_s{seed_best}.png`\n")

    # Matrice de confusion agrégée sur toutes les graines de la meilleure variante
    cm_all = sum(confusion_matrix(y_true, np.array(r["y_pred"]), labels=list(range(len(LABELS))))
                 for r in runs[best].values())
    out("Confusion agrégée (toutes graines, lignes = vraie classe, en % de la ligne) :\n")
    out("| vrai \\ prédit | " + " | ".join(LABELS) + " |")
    out("|---" * (len(LABELS) + 1) + "|")
    for i, l in enumerate(LABELS):
        row = cm_all[i] / max(cm_all[i].sum(), 1) * 100
        out(f"| {l} | " + " | ".join(f"{v:.0f}" for v in row) + " |")
    text = "\n".join(lines)
    (folder / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "cpu_repro")
