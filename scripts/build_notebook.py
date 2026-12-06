"""Construit le notebook de présentation UniMER_reevaluation.ipynb (puis l'exécute avec nbconvert).

    .venv/bin/python scripts/build_notebook.py && \
    .venv/bin/jupyter nbconvert --to notebook --execute --inplace UniMER_reevaluation.ipynb
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# Réévaluation d'UniMER : est-ce que le pooling par prototypes de classe tient ?

**Objet.** UniMER (Qin & Anastasiu, EMNLP 2026) classe les émotions dans des dialogues avec un LLM gelé (Gemma-3-12B) adapté par LoRA, un *pooling par prototypes de classe* et une perte anti-déséquilibre. Ce notebook rassemble tout notre travail et répond à trois questions :

| | Question | Où |
|---|---|---|
| **Q1** | Le résultat tient-il avec d'autres LLM que Gemma (même jeu, mêmes métriques) ? Pourquoi ? | §5 |
| **Q2** | Le pipeline se généralise-t-il à d'autres jeux d'émotions (anglais, chinois, akan) ? | §6 |
| **Q3** | Les performances dépendent-elles du groupe démographique du locuteur (genre, âge) ? | §7 |

**Comment lire.** Chaque section affiche une figure ou un tableau calculé *directement à partir des fichiers de résultats* (`results/`). Aucun entraînement n'est relancé ici ; les commandes pour tout reproduire sont en annexe.

**Exécution.** Le notebook tourne sur un simple clone du dépôt (`pip install -r requirements.txt`, puis *Run All*, moins d'une minute sur CPU), **sans** les jeux de données ni les caches de features : les quelques informations qui en dépendent (effectifs M3ED, groupes démographiques du test, scores AkaCE non redistribuables) sont versionnées sous forme agrégée dans `results/public/` et `paper/figs/numbers.json`.

**Plan.** §0 résultats en un coup d'œil · §1 l'article et sa logique · §2 ce que l'article ne montre pas · §3 reproduction (sous-ensemble CPU) · §4 MELD complet avec LoRA · §5–7 Q1, Q2, Q3 avec backbones gelés · §8 conclusions et suite.
""")

code(r"""
import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, Image
warnings.filterwarnings("ignore")

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "paper")); sys.path.insert(0, str(ROOT / "analysis"))
import make_figures as mf          # figures du papier intermédiaire, recalculées depuis results/
%matplotlib inline
%config InlineBackend.figure_format = "retina"
mf.save = lambda fig, name: (display(fig), plt.close(fig))   # affichage dans le notebook au lieu d'un fichier
pd.set_option("display.precision", 1)
""")

md(r"""
## 0. Résultats en un coup d'œil

| Affirmation de l'article ou question du projet | Ce que nous avons fait | Verdict | § |
|---|---|---|---|
| **A1** — Les prototypes améliorent le pooling (+1,4 pp sur MELD) | Moyenne des 5 graines publiées ; LoRA sur 5 graines ; 16 configurations à backbone gelé | **Non établi.** Gain nul sur la moyenne publiée ; prototypes < multi-têtes dans 15 cas sur 16 ; une seule tête suffit | 2, 4, 5 |
| **A2** — Le gain croît avec le déséquilibre | Recomptage de M3ED ; 4 jeux de 4,5:1 à 25:1 | **Non.** M3ED est à 25:1 (et non 11:1) ; l'écart ne suit pas le ratio | 2, 6 |
| **A3** — La perte protège les classes rares | Même tête, perte de l'article contre entropie croisée et *logit adjustment* | **Sur-correction.** Macro-F1 inchangé, exactitude en forte baisse ; effondrement avec LoRA | 4.1, 5.1 |
| F1 de *fear* 39,6 et *disgust* 48,1 sur MELD | LoRA, Gemma-3-270M, texte seul | **Non reproduit** (≈ 4), mais non concluant : modèle 44 fois plus petit, sans vidéo | 4 |
| **Q1** — Autres backbones que Gemma | Gemma 270M / 1B, Qwen 0,5B / 1,5B, XLM-R-large | **Mêmes conclusions** pour les cinq ; la taille aide un peu (+2 à +4 pp) | 5 |
| **Q2** — Autres jeux de données | EmoryNLP (en), M3ED (zh), AkaCE (akan) | **Aucun gain des prototypes** ; la langue domine (macro-F1 de 14 à 42) | 6 |
| **Q3** — Groupes démographiques | Genre (MELD, M3ED), âge (M3ED) ; entraînement par groupe | **Écarts faibles**, venant des données, indépendants du pooling | 7 |

Les chiffres clés ci-dessous sont **recalculés à chaque exécution** à partir de `results/`.
""")
code(r"""
from scipy.stats import binomtest
ts, df, full = mf.tier_a()                       # tous les runs à backbone gelé (§5–7)
_pm = ts.paired(full, "prototype", "multihead"); _pm = _pm[_pm.loss.isin(["unimer", "ce"])]
_am = pd.concat([ts.paired(full, "multihead", "mean"), ts.paired(full, "prototype", "mean")])
_k = int((_pm.delta > 0).sum())
_g = full[(full.dataset == "meld") & full.loss.isin(["unimer", "ce"])]
_m = _g.groupby(["model", "loss"]).acc.mean().unstack() * 100
_mm = _g.groupby(["model", "loss"]).mf1.mean().unstack() * 100
_dacc, _dmf1 = _m["unimer"] - _m["ce"], _mm["unimer"] - _mm["ce"]
_lora = sum(1 for _ in (ROOT / "results/meld_full").glob("ep1*_meld_*.json"))
_n_cpu = sum(1 for _ in (ROOT / "results/cpu_repro").glob("*/*_s*.json"))
fr = lambda x, f: format(x, f).replace(".", ",").replace("-", "−")   # format français
kpi = "\n".join([
    "| Indicateur | Valeur |", "|---|---|",
    f"| Runs analysés | **{len(df)}** têtes à backbone gelé · **{_lora}** runs LoRA sur MELD complet · **{_n_cpu}** runs sur le sous-ensemble CPU |",
    f"| Couverture | **{full.model.nunique()}** backbones · **{full.dataset.nunique()}** jeux de données · **{full['pool'].nunique()}** poolings · **{full['loss'].nunique()}** pertes |",
    f"| Prototypes > multi-têtes | **{_k} / {len(_pm)}** configurations (écart moyen **{fr(_pm.delta.mean(), '+.1f')} pp**, test des signes p = {fr(binomtest(_k, len(_pm)).pvalue, '.4f')}) |",
    f"| Gain de l'attention sur la moyenne des tokens | **{fr(_am.delta.min(), '+.0f')} à {fr(_am.delta.max(), '+.0f')} pp** de macro-F1 |",
    f"| Perte UniMER vs entropie croisée (MELD) | macro-F1 **{fr(_dmf1.min(), '+.1f')} à {fr(_dmf1.max(), '+.1f')} pp**, exactitude **{fr(_dacc.min(), '+.0f')} à {fr(_dacc.max(), '+.0f')} pp** |",
])
display(Markdown(kpi))
""")
md("**Figure clé.** Pour chaque couple (jeu, backbone) et chaque perte, écart apparié par graine entre prototypes et multi-têtes. Presque tous les points sont à gauche de zéro : les prototypes n'apportent rien.")
code("mf.fig_forest(ts, full)")

md(r"""
## 1. UniMER en bref

Pour chaque énoncé $u_t$, on construit `[CTX] contexte [UTT] u_t [SEP]`, on obtient les états cachés $h_1..h_T$ du LLM (LoRA), puis, pour chaque classe $k$ (7 émotions d'Ekman), une attention avec une requête apprise $p_k$ :

$$e^{(k)}_t = p_k^\top \tanh(W_h h_t + b_h),\quad \alpha^{(k)} = \mathrm{softmax}(e^{(k)}),\quad c_k = \textstyle\sum_t \alpha^{(k)}_t h_t$$

Les $K$ vecteurs $c_k$ sont concaténés puis passent dans un MLP et un classifieur. La perte combine entropie croisée pondérée par le *nombre effectif* de chaque classe (β = 0,9999), lissage des étiquettes (0,15) et un terme $\lambda\,\mathrm{KL}(p\,\|\,U)$.

**Observation clé.** Rien dans ces équations ne relie la requête $p_k$ à la classe $k$ : le MLP mélange les $c_k$ concaténés. Le « pooling par prototypes » est donc *mathématiquement identique* à une attention à $K$ têtes libres concaténées. Son éventuel avantage ne peut venir que de la capacité ajoutée (≈ 7 fois plus de paramètres dans le MLP), pas d'un « ancrage » sémantique. Nous testons aussi une variante réellement ancrée (`anchored` : la tête $k$ produit seule le logit $k$).
""")

md(r"""
## 2. Ce que l'article ne montre pas

**Ablation sur une seule graine.** Le gain annoncé des prototypes (−1,4 pp de mF1 sans eux sur MELD) compare une *meilleure graine* parmi 5 à une *graine unique*. Rapporté à la moyenne des 5 graines (57,3 ± 1,3), le gain sur MELD tombe à 0,0.
""")
code("mf.fig_paper_ablation()")
md(r"""
**Déséquilibre de M3ED.** L'article annonce un ratio de 11:1 ; les données officielles donnent 25,4:1 (fear : 395 énoncés, pas 922). Les effectifs par classe ne correspondent à aucun découpage reconstructible.
""")
code("mf.fig_imbalance()")
code(r"""
stats = (ROOT / "data/processed/STATS.md").read_text()
display(Markdown("Extrait de `data/processed/STATS.md` (jeux normalisés, 7 classes d'Ekman) :\n\n" + stats.split("## m3ed")[0].split("## meld")[1]))
""")

md(r"""
## 3. Reproduction du notebook CPU (sous-ensemble MELD 800/200)

Protocole du notebook fourni : texte seul, contexte de 3 énoncés, LoRA r = 8, 3 époques, 5 graines, deux backbones (Gemma-3-270M et Qwen2.5-0.5B).

**Constat.** Les prototypes battent la tête unique (+8 à +10 pp), mais (i) ils ont 5 à 7 fois plus de paramètres entraînables, (ii) toutes les variantes LoRA restent sous une simple régression logistique sur le modèle gelé, et (iii) le test ne contient que 2 exemples de peur et 2 de dégoût.
""")
code("mf.fig_cpu_subset()")

md(r"""
## 4. MELD complet avec LoRA (Gemma-3-270M, 1 époque, 5 graines)

Configuration de l'article (r = 64, toutes les projections, contexte 40, batch effectif 48, perte complète), sauf le backbone (270M au lieu de 12B) et la modalité (texte seul). Sélection du checkpoint et de la graine sur le **dev**.
""")
code(r"""
R = mf.meld_full()
mf.fig_seeds(R)
""")
md(r"""
**Lecture.** L'écart prototypes − multi-têtes change de signe d'une graine à l'autre : chaque test apparié est « significatif » (p = 0,001), mais il compare deux *modèles*, pas deux *méthodes*. Sur 5 graines : +3,0 ± 8,2 pp.

**La figure 2 de l'article (F1 de fear et disgust) n'est pas reproduite** à cette échelle :
""")
code("mf.fig_fig2(R)")
md(r"""
**Diagnostic : effondrement vers les classes rares.** Avec ~209 pas d'optimisation, le poids de *disgust* (~14 fois celui de *neutral*) et le terme KL dominent : le modèle prédit *disgust* jusqu'à 46 % du temps, et l'exactitude tombe sous celle de la référence « toujours neutral ».
""")
code("mf.fig_pred_dist(R)\nmf.fig_dev_curves(R)\nmf.fig_confusion(R)")
md(r"""
### 4.1 Avec LoRA, l'effondrement vient-il de la perte ?

Mêmes runs LoRA (Gemma-3-270M, MELD complet, 1 époque, même configuration), mais avec l'**entropie croisée simple** à la place de la perte de l'article (sans poids de classes, sans lissage, sans KL). Graines 42, 123 et 456.
""")
code(r"""
import glob
rows = []
for f in glob.glob(str(ROOT / "results/meld_full/ep1*_meld_gemma-3-270m-it_*_s*.json")):
    r = json.load(open(f)); c = r["config"]
    if c["seed"] not in (42, 123, 456):
        continue
    p = np.array(r["y_pred"])
    rows.append({"perte": "entropie croisée" if c["tag"] == "ep1ce_" else "UniMER (article)", "pooling": c["pooling"],
                 "graine": c["seed"], "mF1": 100 * r["mf1"], "acc": 100 * r["acc"],
                 "% prédit neutral": 100 * (p == 0).mean(), "% prédit disgust": 100 * (p == 5).mean(),
                 "pas retenu": r["best_step"]})
L = pd.DataFrame(rows)
if (L["perte"] == "entropie croisée").any():
    t = L.groupby(["pooling", "perte"]).agg(n=("graine", "size"), **{k: (k, lambda x: f"{x.mean():.1f} ± {x.std():.1f}")
                                                                     for k in ["mF1", "acc", "% prédit neutral", "% prédit disgust"]})
    display(t)
    print("Référence : 48,1 % de neutral et 2,6 % de disgust dans le test.")
else:
    print("Runs LoRA avec entropie croisée pas encore disponibles.")
""")
code("mf.fig_lora_ce()")
md(r"""
**Lecture.**
- **L'effondrement vient bien de la perte de l'article.** Avec l'entropie croisée, l'exactitude remonte de 24–27 % à 55–61 % (au-dessus de « toujours neutral »), le macro-F1 gagne 6 à 15 points, et *disgust* n'est plus sur-prédit.
- **Mais à ce budget (1 époque), aucune perte ne règle les classes rares.** Avec l'entropie croisée, *fear* et *disgust* ne sont plus jamais prédits.
- **Les prototypes ont le meilleur score moyen avec l'entropie croisée (31,9), mais pas de façon robuste.** Contre la moyenne, l'écart par graine vaut +5,6, +6,4 et −3,0 points. Contre les multi-têtes, il est gonflé par une graine où le modèle retenu est celui du pas 20. Avec LoRA, la variance entre graines reste de l'ordre des écarts entre poolings.
""")

md(r"""
## 5–7. Grille à backbone gelé : Q1, Q2, Q3

**Pourquoi un backbone gelé.** Le LoRA à 1 époque sur Mac est instable (§4) et coûte ~10 min par run. Pour répondre aux trois questions avec plusieurs graines, nous extrayons **une fois** les états cachés de la dernière couche de chaque backbone (contexte de 5 énoncés, 128 tokens, troncature à gauche), puis nous entraînons dessus uniquement la tête (pooling + classifieur). Une tête s'entraîne en moins d'une minute, ce qui permet ~1 700 runs. Ce protocole isole exactement ce que l'article revendique : l'effet du **pooling** et de la **perte**, à représentation fixée. Le LoRA reste à confirmer sur GPU.

| Pooling | Description | Params (d = 1152) |
|---|---|---|
| `mean` | moyenne des tokens + classifieur linéaire | ~8 k |
| `meanmlp` | moyenne + même MLP d→256→d | ~0,6 M |
| `single` | 1 tête d'attention + MLP | ~0,9 M |
| `multihead` | 7 têtes libres **moyennées** + MLP (ablation « w/o Proto ») | ~0,9 M |
| `prototype` | 7 têtes **concaténées** + MLP K·d→256→d (UniMER) | ~2,6 M |
| `anchored` | tête k → logit k (vrai ancrage) | ~0,6 M |

| Perte | Description |
|---|---|
| `unimer` | CE pondérée (β = 0,9999) + lissage 0,15 + 0,02·KL(p‖U) (article) |
| `ce` | entropie croisée simple |
| `wce` | CE pondérée seule |
| `la` | *logit adjustment* (Menon et al., 2021) |

Sélection : 20 époques maximum, arrêt anticipé sur le macro-F1 du **dev** (patience 4), 5 graines. Le macro-F1 est calculé sur les classes présentes dans le jeu (5 pour EmoryNLP).
""")
code(r"""
ts, df, full = mf.tier_a()   # déjà chargé au §0 ; rechargé pour que la section soit autonome
print(f"{len(df)} runs disponibles ; {full.groupby(['model','dataset']).ngroups} couples (backbone, jeu).")
SIZE = {"gemma-3-270m-it": 0.27, "Qwen2.5-0.5B-Instruct": 0.5, "xlm-roberta-large": 0.56, "gemma-3-1b-it": 1.0,
        "Llama-3.2-1B-Instruct": 1.2, "Qwen2.5-1.5B-Instruct": 1.5, "Qwen2.5-3B-Instruct": 3.1, "Llama-3.2-3B-Instruct": 3.2, "gemma-3-4b-it": 4.3}
SHORTM = {"gemma-3-270m-it": "Gemma-270M", "Qwen2.5-0.5B-Instruct": "Qwen-0.5B", "xlm-roberta-large": "XLM-R-L",
          "gemma-3-1b-it": "Gemma-1B", "Llama-3.2-1B-Instruct": "Llama-1B", "Qwen2.5-1.5B-Instruct": "Qwen-1.5B",
          "Qwen2.5-3B-Instruct": "Qwen-3B", "Llama-3.2-3B-Instruct": "Llama-3B", "gemma-3-4b-it": "Gemma-4B"}
POOLC = {"prototype": "#2a78d6", "multihead": "#eb6834", "meanmlp": "#1baf7a", "mean": "#8a8a85",
         "single": "#6250d6", "anchored": "#d63c8a", "last": "#3d3d3a"}
POOLN = {"prototype": "Prototypes (UniMER)", "multihead": "Multi-têtes", "meanmlp": "Moyenne + MLP",
         "mean": "Moyenne", "single": "Une tête", "anchored": "Prototypes ancrés", "last": "Dernier token"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e5e0", "font.size": 9})
""")

md(r"""
## 5. Q1 — D'autres LLM que Gemma (MELD, mêmes métriques)

Cinq backbones : Gemma-3 (270M, 1B), Qwen2.5 (0,5B, 1,5B) et un encodeur multilingue (XLM-RoBERTa-large) comme référence non-LLM. Les backbones plus gros (Gemma-3-4B, Qwen2.5-3B, Llama-3.2) sont prévus dans `colab/UniMER_colab.ipynb` mais n'ont pas encore été exécutés ; leurs résultats, une fois déposés dans `results/tierA/`, apparaîtront automatiquement dans ces figures.
""")
code(r"""
def q1_plot(data, loss, ax, pools=("mean", "multihead", "prototype")):
    g = data[(data.dataset == "meld") & (data.loss == loss)]
    models = sorted(g.model.unique(), key=lambda m: SIZE.get(m, 9))
    x = np.arange(len(models)); w = 0.8 / len(pools)
    for i, p in enumerate(pools):
        s = g[g.pool == p].groupby("model").mf1.agg(["mean", "std"]).reindex(models) * 100
        ax.bar(x + (i - len(pools) / 2 + .5) * w, s["mean"], w * .9, yerr=s["std"], color=POOLC[p],
               label=POOLN[p], error_kw=dict(lw=.7, capsize=1.5))
    ax.set_xticks(x, [SHORTM.get(m, m) for m in models], rotation=30, ha="right")
    ax.set_ylabel("macro-F1 test (%)"); ax.set_title(f"perte = {loss}")

if len(full[full.dataset == "meld"]):
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    q1_plot(full, "unimer", axs[0]); q1_plot(full, "ce", axs[1])
    axs[0].legend(ncol=3, fontsize=8, loc="upper left"); fig.suptitle("Q1 — MELD, backbone gelé, moyenne ± écart-type (3 à 5 graines)")
    plt.tight_layout(); plt.show()
    piv = (full[full.dataset == "meld"].groupby(["model", "loss", "pool"]).mf1.agg(lambda x: f"{100*x.mean():.1f} ± {100*x.std():.1f}")
           .unstack("pool"))
    display(piv.loc[sorted(piv.index, key=lambda k: (SIZE.get(k[0], 9), k[1]))])
""")
md("**Écarts appariés par graine** (même graine, même backbone, même perte). Chaque point est un backbone ; les barres sont des écarts-types sur les graines.")
code(r"""
pairs = [("prototype", "multihead"), ("prototype", "mean")]
D = pd.concat([ts.paired(full, a, b).assign(comp=f"{a} − {b}") for a, b in pairs], ignore_index=True) if len(full) else pd.DataFrame()
if len(D):
    d = D[D.dataset == "meld"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.4), sharey=True)
    for ax, loss in zip(axs, ["unimer", "ce"]):
        dd = d[d.loss == loss]
        for j, c in enumerate(dd.comp.unique()):
            e = dd[dd.comp == c].sort_values("model", key=lambda s: s.map(SIZE))
            xs = np.arange(len(e)) + (j - 1) * 0.25
            ax.errorbar(xs, e.delta, yerr=e.sd, fmt="o", ms=5, lw=.8, capsize=2, label=c)
            ax.set_xticks(np.arange(len(e)), [SHORTM.get(m, m) for m in e.model], rotation=30, ha="right")
        ax.axhline(0, color="#3d3d3a", lw=.8); ax.set_title(f"perte = {loss}"); ax.set_ylabel("Δ macro-F1 (pp)")
    axs[0].legend(fontsize=8); plt.tight_layout(); plt.show()
    display(D[D.dataset == "meld"].sort_values(["comp", "loss"]).round(3))
""")
code(r"""
# Test global : sur toutes les cellules (backbone × jeu × perte), les prototypes battent-ils les multi-têtes ?
from scipy.stats import binomtest
e = D[D.comp == "prototype − multihead"]
k = int((e.delta > 0).sum())
print(f"Prototypes > multi-têtes dans {k}/{len(e)} cellules ; écart moyen {e.delta.mean():+.2f} pp ; "
      f"test des signes p = {binomtest(k, len(e)).pvalue:.4f}")
""")
md(r"""
**Réponse à Q1.** Sur MELD, avec 5 backbones (deux familles de LLM, Gemma et Qwen, de 270M à 1,5B, plus un encodeur XLM-R) :

1. **L'attention est ce qui compte, pas les prototypes.** Toute tête d'attention gagne 8 à 19 points de mF1 sur la moyenne des tokens. Mais les prototypes font **moins bien** que la simple attention multi-têtes dans presque toutes les configurations (écart moyen d'environ −1,3 point ; voir le test global ci-dessus, qui inclut aussi les autres jeux).
2. **Le résultat ne dépend pas de Gemma.** Le classement des poolings est le même pour Gemma, Qwen et XLM-R. La taille aide modestement (Gemma-1B et Qwen-1,5B dépassent de 2 à 4 points les modèles de 270M et 0,5B). Les LLM décodeurs dépassent l'encodeur XLM-R de même taille avec l'attention, mais pas avec la moyenne.
3. **Pourquoi ?** Rien n'ancre la requête $p_k$ à la classe $k$ (§1) : les « prototypes » sont 7 têtes concaténées, qui ajoutent ~2 M de paramètres au MLP. Sur ~10 000 exemples, cette capacité supplémentaire n'apporte rien et surajuste légèrement.
""")
md(r"""
### 5.1 La perte UniMER aide-t-elle ?

On compare, à backbone et pooling égaux, la perte de l'article à l'entropie croisée simple et au *logit adjustment*. On mesure aussi la part de prédictions *neutral* : une perte qui « sur-corrige » le déséquilibre fait chuter cette part bien en dessous de la vraie proportion (48 % sur MELD).
""")
code(r"""
g = full[full.dataset == "meld"]
if len(g):
    t = (g.groupby(["model", "pool", "loss"]).agg(mF1=("mf1", "mean"), acc=("acc", "mean"),
         pred_neutral=("pred_neutral", "mean"), pred_rare=("pred_rare", "mean")) * 100).round(1)
    display(t.unstack("loss").loc[:, ["mF1", "acc", "pred_neutral"]])
    print("Vraie part de neutral dans le test MELD : 48,1 % ; fear+disgust : 4,5 %")
""")
code("mf.fig_loss(full)   # têtes multi-têtes et prototypes, MELD")
md(r"""
**Lecture.** La perte de l'article ne change presque pas le macro-F1 (±1 point selon le backbone), mais elle **coûte 10 à 14 points d'exactitude** sur tous les backbones (moyenne sur les trois poolings). Elle fait tomber la part de prédictions *neutral* à 27–32 %, alors que 48 % des énoncés sont neutres (entropie croisée : 54–58 %). Le *logit adjustment* (`la`, Gemma-1B) fait aussi bien en mF1 sans perdre d'exactitude. La pondération par nombre effectif et le terme KL sur-corrigent donc le déséquilibre.
""")

md(r"""
## 6. Q2 — D'autres jeux de données d'émotions

| Jeu | Langue | Type | Ratio max/min | Remarque |
|---|---|---|---|---|
| MELD | EN | dialogues (Friends) | 18:1 | référence de l'article |
| M3ED | ZH | dialogues (séries TV) | 25:1 | âge et genre des locuteurs disponibles |
| EmoryNLP | EN | dialogues (Friends) | 4,5:1 | 5 classes d'Ekman (pas de surprise ni dégoût) |
| AkaCE | Akan | dialogues (films) | 22:1 | langue peu dotée ; données non redistribuables |
| DailyDialog | EN | dialogues écrits | 492:1 | déséquilibre extrême ; train limité à 20 000 énoncés |

Hypothèse : si les prototypes servent vraiment les classes rares, leur gain devrait **croître avec le déséquilibre**.

*DailyDialog* : les features sont extraites, mais la grille n'a pas été lancée faute de temps ; ce jeu n'apparaît donc pas dans les résultats ci-dessous.
""")
code("mf.fig_q2(full)")
code(r"""
IMB = {"meld": 18.0, "m3ed": 25.4, "emorynlp": 4.5, "akace": 22.2, "dailydialog": 491.8}
if len(full):
    t = (full.groupby(["dataset", "model", "loss", "pool"]).mf1.mean() * 100).unstack("pool").round(1)
    display(t)
    if len(D):
        e = D[D.comp == "prototype − multihead"].copy(); e["imbalance"] = e.dataset.map(IMB)
        fig, ax = plt.subplots(figsize=(6.5, 3.4))
        for loss, mk in [("unimer", "o"), ("ce", "s")]:
            s = e[e.loss == loss]
            ax.scatter(s.imbalance, s.delta, marker=mk, s=28, label=f"perte {loss}", alpha=.8)
        ax.set_xscale("log"); ax.axhline(0, color="#3d3d3a", lw=.8)
        ax.set_xlabel("ratio de déséquilibre max/min (échelle log)"); ax.set_ylabel("Δ mF1 prototypes − multi-têtes (pp)")
        ax.set_title("Q2 — le gain des prototypes suit-il le déséquilibre ? (un point = backbone × perte)")
        ax.legend(fontsize=8); plt.tight_layout(); plt.show()
""")
md(r"""
**Réponse à Q2** (Gemma-1B gelé, 3 graines). Une remarque d'abord : M3ED est un corpus **chinois**, mais le pipeline UniMER lui-même a été conçu par une équipe américaine (Santa Clara), pas pour des données chinoises.

- **Aucun gain des prototypes, sur aucun jeu** : ils sont à égalité ou en dessous des multi-têtes sur MELD, M3ED (chinois), EmoryNLP (anglais, peu déséquilibré) et AkaCE (akan).
- **Le gain ne suit pas le déséquilibre** : il n'est pas plus grand sur M3ED (25:1) ou AkaCE (22:1) que sur EmoryNLP (4,5:1).
- **La langue compte bien plus que le pooling.** EmoryNLP ≈ 41, M3ED ≈ 26, AkaCE ≈ 15 de mF1. Un petit LLM gelé connaît mal le chinois conversationnel et presque pas l'akan. Sur AkaCE, la perte de l'article fait même chuter l'exactitude à 17–19 % (contre 33–35 % avec l'entropie croisée).
""")

md(r"""
## 7. Q3 — Groupes démographiques

Deux analyses complémentaires :

1. **A posteriori** : les modèles entraînés sur tout le train sont évalués séparément sur chaque groupe du test (M3ED : genre et âge, fournis par le corpus ; MELD : genre, annoté par nous pour 304 locuteurs, 96,7 % des énoncés).
2. **Entraînement par groupe, à effectif égal** : on entraîne sur un seul groupe (p. ex. uniquement des locutrices) avec le même nombre d'exemples qu'un entraînement mixte, puis on évalue sur chaque groupe. Cela distingue un effet de *données* (le groupe est plus dur à classer) d'un effet d'*entraînement* (le modèle apprend mieux le groupe vu).

**Puissance statistique.** Sur MELD, avec ~1 300 énoncés par genre dans le test, l'écart minimal détectable est d'environ 8,5 pp de mF1 ; M3ED (≈ 2 000 par genre) est mieux adapté.
""")
code("mf.fig_demographics()")
code("mf.fig_q3(ts, df)")
code(r"""
ph = ts.q3_posthoc(df)
if len(ph):
    t = ph.groupby(["dataset", "attr", "value", "model", "pool", "loss"]).mf1.mean().unstack("value") * 100
    display(t.round(1))
    gg = ph[(ph.attr == "speaker_gender")].pivot_table(index=["dataset", "model", "pool", "loss", "seed"], columns="value", values="mf1")
    gap = ((gg["female"] - gg["male"]) * 100).groupby(["dataset", "model"]).agg(["mean", "std", "count"]).round(2)
    display(Markdown("**Écart femmes − hommes (pp de mF1), moyenne sur poolings, pertes et graines :**")); display(gap)
""")
code(r"""
mx = ts.q3_matrix(df)
if len(mx):
    t = mx.groupby(["dataset", "attr", "model", "train", "test"]).mf1.mean().unstack("test") * 100
    display(Markdown("**Entraînement sur un groupe (ligne) → évaluation par groupe (colonne), mF1 % :**")); display(t.round(1))
""")
md(r"""
**Réponse à Q3** (Gemma-1B gelé).

- **MELD, genre.** Les énoncés d'hommes sont systématiquement plus difficiles : environ 2 à 5 points de mF1 de moins que ceux des femmes, pour tous les poolings et toutes les pertes. L'écart a toujours le même signe, mais il reste sous le seuil détectable sur MELD (≈ 8,5 points, §7) : c'est une **tendance, pas un résultat établi**.
- **M3ED, genre.** Pas d'écart (≈ 26 contre 26,6).
- **M3ED, âge.** Les enfants (250 énoncés de test) et les personnes âgées (114) obtiennent des scores plus bas, mais avec une très forte variance : ces groupes sont trop petits pour conclure.
- **Entraîner sur un seul groupe n'aide pas ce groupe.** À effectif égal, un modèle entraîné sur les femmes n'est pas meilleur sur les femmes qu'un modèle mixte, ni pire sur les hommes. Sur MELD, le modèle entraîné sur les locutrices est même meilleur pour les deux genres. L'effet est donc lié aux **données** (certains énoncés sont plus ambigus), pas à un biais appris pendant l'entraînement.
- **Le choix du pooling ne change pas ces écarts** : les prototypes ne réduisent ni n'augmentent l'écart entre groupes.
""")

md(r"""
## 8. Conclusions provisoires et suite

**Établi à ce stade (petits modèles, backbone gelé, 3 à 5 graines)**
1. **Le pooling par prototypes n'apporte rien** par rapport à une attention multi-têtes standard. Le résultat est le même pour 5 backbones et 4 jeux de données, et les prototypes sont plus souvent légèrement en dessous (test des signes ci-dessus). L'ablation de l'article, sur une seule graine, ne permettait pas de voir ça.
2. **Ce n'est pas propre à Gemma (Q1)** : mêmes conclusions pour Qwen et XLM-R. La taille du backbone aide un peu ; le pooling, non.
3. **La perte anti-déséquilibre de l'article sur-corrige** : mF1 inchangé, mais −10 à −14 points d'exactitude sur MELD (−8 sur M3ED, −16 sur AkaCE), et le modèle prédit trop les classes rares. Un *logit adjustment* fait aussi bien sans ce coût.
4. **Changer de jeu de données (Q2)** fait varier les scores de 15 à 41 de mF1, surtout selon la langue, mais ne fait apparaître aucun gain des prototypes, même sur les jeux très déséquilibrés.
5. **Groupes démographiques (Q3)** : léger désavantage pour les énoncés d'hommes dans MELD (non significatif à cette taille), rien sur le genre dans M3ED, et des groupes d'âge trop petits pour conclure. Entraîner sur un seul groupe ne crée pas d'avantage pour ce groupe.

**Limites** : backbones gelés et petits (≤ 1,5B, contre 12B dans l'article), texte seul, 3 graines pour la plupart des cellules. Q2 et Q3 reposent sur un seul backbone (Gemma-3-1B).

**Suite**
- Confirmer avec LoRA et de plus gros backbones (Gemma-3-4B/12B) sur GPU : le notebook `colab/UniMER_colab.ipynb` est prêt.
- Analyse multimodale (descriptions générées) et IEMOCAP (licence à demander).
""")

md(r"""
## Annexe — Reproduire

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
bash scripts/data/download.sh && .venv/bin/python scripts/data/build_processed.py   # données (non redistribuées)
python -m unimer_repro.train --help                       # §3 sous-ensemble CPU
bash scripts/run_meld_full.sh                             # §4 MELD complet LoRA
bash scripts/tierA_extract.sh && python scripts/tierA_driver.py   # §5–7 grille gelée
python analysis/tierA_summary.py                          # synthèse
python paper/make_figures.py && (cd paper && tectonic main.tex)   # papier intermédiaire
```
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                                "language_info": {"name": "python"}})
nbf.write(nb, ROOT / "UniMER_reevaluation.ipynb")
print("écrit :", ROOT / "UniMER_reevaluation.ipynb")
