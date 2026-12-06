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
# Les petits modèles de langue face à UniMER : reconnaissance d'émotions en texte seul

> **Orientation (décembre 2026).** Le projet est recadré sur la question : *comment des petits modèles de langue (0,27B à 1,5B paramètres), en texte seul, réagissent-ils à la recette d'UniMER ?* Tout repose sur les expériences déjà présentes dans `results/`. Les nouvelles analyses (§9.9 et §9.11 correction des priors après coup, §9.10 effet de la taille et tests sur les énoncés, §9.12 ensembles de petits modèles) se recalculent à partir des prédictions et des logits enregistrés, sans réentraînement. Correspondance avec le papier (`paper/main.tex`) : Q1 du papier = §4, §5, §9.10 ici ; Q2 (taille) = §9.10 ; Q3 (jeux et langues) = §6, §9.4 ; Q4 (causes et corrections) = §9.1, §9.5, §9.6, §9.9, §9.11, §9.12 ; Q5 (démographie) = §7, §9.7. Plan détaillé : `PLAN_ACL.md`.

**Objet.** UniMER (Qin & Anastasiu, EMNLP 2026) classe les émotions dans des dialogues avec un LLM gelé (Gemma-3-12B) adapté par LoRA, un *pooling par prototypes de classe* et une perte anti-déséquilibre. Ce notebook rassemble tout notre travail et répond à trois questions :

| | Question | Où |
|---|---|---|
| **Q1** | Le résultat tient-il avec d'autres LLM que Gemma (même jeu, mêmes métriques) ? Pourquoi ? | §5 |
| **Q2** | Le pipeline se généralise-t-il à d'autres jeux d'émotions (anglais, chinois, akan) ? | §6 |
| **Q3** | Les performances dépendent-elles du groupe démographique du locuteur (genre, âge) ? | §7 |

**Comment lire.** Chaque section affiche une figure ou un tableau calculé *directement à partir des fichiers de résultats* (`results/`). Aucun entraînement n'est relancé ici ; les commandes pour tout reproduire sont en annexe.

**Exécution.** Le notebook tourne sur un simple clone du dépôt (`pip install -r requirements.txt`, puis *Run All*, moins d'une minute sur CPU), **sans** les jeux de données ni les caches de features : les quelques informations qui en dépendent (effectifs M3ED, groupes démographiques du test, scores AkaCE non redistribuables) sont versionnées sous forme agrégée dans `results/public/` et `paper/figs/numbers.json`.

**Plan.** §0 résultats en un coup d'œil · §1 l'article et sa logique · §2 ce que l'article ne montre pas · §3 reproduction (sous-ensemble CPU) · §4 MELD complet avec LoRA · §5–7 Q1, Q2, Q3 avec backbones gelés · §9 questions complémentaires · §10 conclusions et suite.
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
TAB = ROOT / "results" / "tables"; TAB.mkdir(parents=True, exist_ok=True)   # tableaux complets (le notebook n'affiche que des résumés)
def brut(t, name):
    t.to_csv(TAB / f"{name}.csv"); print(f"Tableau complet : results/tables/{name}.csv")
""")

md(r"""
## 0. Résultats en un coup d'œil

| Affirmation de l'article ou question du projet | Ce que nous avons fait | Verdict | § |
|---|---|---|---|
| **A1** — Les prototypes améliorent le pooling (+1,4 pp sur MELD) | Moyenne des 5 graines publiées ; LoRA sur 5 graines ; 32 configurations à backbone gelé (5 backbones sur MELD, 3 sur les autres jeux) | **Non établi.** Gain nul sur la moyenne publiée ; prototypes < multi-têtes dans 28 cas sur 32 ; une seule tête suffit | 2, 4, 5, 9.4 |
| **A2** — Le gain croît avec le déséquilibre | Recomptage de M3ED ; 5 jeux de 4,5:1 à 492:1 (DailyDialog) | **Non.** M3ED est à 25:1 (et non 11:1) ; aucune corrélation (ρ ≈ 0) ; à 492:1, les prototypes font *moins* bien | 2, 6, 9.4 |
| **A3** — La perte protège les classes rares | Même tête, perte de l'article contre entropie croisée et *logit adjustment* | **Sur-correction.** Macro-F1 inchangé, exactitude en forte baisse ; effondrement avec LoRA ; sur DailyDialog, 96 % des prédictions vont à *fear* (exactitude 1,5 %). En cause : poids extrêmes **combinés** au lissage et au terme KL (la CE pondérée seule fait mieux) | 4.1, 5.1, 9.4, 9.5 |
| F1 de *fear* 39,6 et *disgust* 48,1 sur MELD | LoRA, Gemma-3-270M, texte seul | **Non reproduit** (≈ 4), mais non concluant : modèle 44 fois plus petit, sans vidéo | 4 |
| **Q1** — Autres backbones que Gemma | Gemma 270M / 1B, Qwen 0,5B / 1,5B, XLM-R-large | **Mêmes conclusions** pour les cinq ; la taille aide un peu (+2 à +4 pp) | 5 |
| **Q2** — Autres jeux de données | EmoryNLP (en), M3ED (zh), AkaCE (akan), DailyDialog (en, 492:1) ; 3 backbones | **Aucun gain des prototypes** (3 cellules sur 22) ; la langue domine (macro-F1 de 14 à 42) | 6, 9.4 |
| **Q3** — Groupes démographiques | Genre (MELD, M3ED), âge (M3ED) ; entraînement par groupe ; 5 backbones ; bootstrap par locuteur | **Écarts faibles**, identiques pour tous les backbones et indépendants du pooling ; l'écart de genre de MELD ne résiste pas au bootstrap par locuteur (genre et personnage confondus) | 7, 9.7 |
| **Q4** — Des prototypes *réellement* ancrés à leur classe font-ils mieux ? | Variante où la tête *k* produit seule le logit *k* ; 5 backbones | **Ils réparent UniMER** (10 cas sur 10, ≈ 4 fois moins de paramètres), **mais égalent seulement l'attention multi-têtes** | 9.1 |
| **Q5** — Les prototypes aident-ils les classes rares ? | F1 de *fear* et *disgust* ; bootstrap du test | **Non** : ils font *moins* bien que les multi-têtes sur ces classes ; aucun IC en leur faveur | 9.2, 9.3 |
| **Q6** — À capacité égale, les prototypes rattrapent-ils les multi-têtes ? | Multi-têtes avec MLP 1024 (même nombre de paramètres), 5 backbones | **Non** (3 cas sur 10) ; la capacité en plus n'aide aucune des deux têtes | 9.6 |
| **Q7** — La perte d'UniMER rend-elle les probabilités plus fiables ? | Calibration (ECE, diagrammes de fiabilité) à partir des logits de test, 4 jeux | **Oui sur M3ED et EmoryNLP** (ECE −12 à −16 points), **excessif sur MELD** (modèle trop peu confiant), effondrement sur DailyDialog | 9.8 |
| **Q8** — La perte d'UniMER fait-elle plus qu'un décalage des priors ? | *Logit adjustment* post-hoc (τ = 1) sur les logits de test des têtes CE, sans réentraînement | **Non** : même compromis que la perte (22 cellules sur 39), sans effondrement sur DailyDialog ; τ = 1 corrige trop, la correction utile est plus faible | 9.9 |
| **Q9** — Les conclusions tiennent-elles avec un test valide, et changent-elles avec la taille ? | Bootstrap sur les énoncés du test (10 000 tirages), Holm sur 94 écarts ; écarts en fonction de la taille | **Oui** : attention 10/10 significatifs ; prototypes et perte : aucun gain significatif ; rien ne change entre 0,27B et 1,5B, sauf le coût de la perte, un peu plus faible pour les grands modèles | 9.10 |
| **Q10** — Avec τ réglé honnêtement, la correction après coup bat-elle la perte d'UniMER ? | τ choisi sur une moitié du test, évalué sur l'autre (20 découpages × 2 sens) | **Oui** : bat la CE dans 36 cellules sur 39 (+1,0 pp) et la perte d'UniMER dans 35 sur 39 (+3,6 pp), avec moins de perte d'exactitude ; τ ≈ 0,5 partout | 9.11 |
| **Q11** — Comment améliorer un petit modèle à moindre coût ? | Ensembles de graines (même backbone gelé) et de backbones, à partir des logits enregistrés | **Graines : +1,6 pp, presque gratuit** (83 cellules sur 85) ; backbones : peu rentable, le choix du backbone compte plus | 9.12 |

Les chiffres clés ci-dessous sont **recalculés à chaque exécution** à partir de `results/`.
""")
code(r"""
from scipy.stats import binomtest
ts, df, full = mf.tier_a()                       # tous les runs à backbone gelé (§5–7)
_pm = ts.paired(full, "prototype", "multihead"); _pm = _pm[_pm.loss.isin(["unimer", "ce"])]
_am = pd.concat([ts.paired(full, "multihead", "mean"), ts.paired(full, "prototype", "mean")])
_k = int((_pm.delta > 0).sum())
_g = full[(full.dataset == "meld") & full.loss.isin(["unimer", "ce"]) & full["pool"].isin(["mean", "multihead", "prototype"])]
_m = _g.groupby(["model", "loss"]).acc.mean().unstack() * 100
_mm = _g.groupby(["model", "loss"]).mf1.mean().unstack() * 100
_dacc, _dmf1 = _m["unimer"] - _m["ce"], _mm["unimer"] - _mm["ce"]
_lora = sum(1 for _ in (ROOT / "results/meld_full").glob("ep1*_meld_*.json"))
_n_cpu = sum(1 for _ in (ROOT / "results/cpu_repro").glob("*/*_s*.json"))
fr = lambda x, f: format(x, f).replace(".", ",").replace("-", "−")   # format français
_pv = lambda p: "p < 0,0001" if p < 1e-4 else "p = " + fr(p, ".4f")
kpi = "\n".join([
    "| Indicateur | Valeur |", "|---|---|",
    f"| Runs analysés | **{len(df)}** têtes à backbone gelé · **{_lora}** runs LoRA sur MELD complet · **{_n_cpu}** runs sur le sous-ensemble CPU |",
    f"| Couverture | **{full.model.nunique()}** backbones · **{full.dataset.nunique()}** jeux de données · **{full['pool'].nunique()}** poolings · **{full['loss'].nunique()}** pertes |",
    f"| Prototypes > multi-têtes | **{_k} / {len(_pm)}** configurations (écart moyen **{fr(_pm.delta.mean(), '+.1f')} pp**, test des signes {_pv(binomtest(_k, len(_pm)).pvalue)}) |",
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
    brut(piv.loc[sorted(piv.index, key=lambda k: (SIZE.get(k[0], 9), k[1]))], "q1_meld_mf1_par_backbone")
    _g = full[(full.dataset == "meld") & full.loss.isin(["unimer", "ce"]) & full["pool"].isin(["mean", "single", "multihead", "prototype"])]
    _r = (_g.groupby(["pool", "loss"]).mf1.mean().unstack("loss") * 100).round(1).reindex(["mean", "single", "multihead", "prototype"])[["unimer", "ce"]]
    _r.index = [POOLN.get(i, i) for i in _r.index]
    display(Markdown("**Résumé : macro-F1 (%) sur MELD par pooling, moyenne sur les 5 backbones et les graines**")); display(_r)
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
    brut(D.sort_values(["comp", "dataset", "loss"]).round(3), "ecarts_apparies")
    _r = D[D.dataset == "meld"].groupby(["comp", "loss"]).agg(backbones=("delta", "size"), gagnés=("delta", lambda x: int((x > 0).sum())),
                                                            écart_moyen_pp=("delta", "mean")).round(2)
    display(Markdown("**Résumé MELD** (gagnés = backbones où le premier pooling fait mieux)")); display(_r)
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
    brut(t.unstack("loss"), "perte_meld_par_backbone")
    _r = (g[g["pool"].isin(["mean", "multihead", "prototype"])].groupby("loss")[["mf1", "acc", "pred_neutral", "pred_rare"]].mean() * 100).round(1)
    _r.columns = ["macro-F1", "exactitude", "% prédit neutral", "% prédit fear+disgust"]
    display(Markdown("**Résumé : MELD, moyenne sur backbones, poolings (moyenne, multi-têtes, prototypes) et graines**")); display(_r)
    print("Vraie part de neutral dans le test MELD : 48,1 % ; fear+disgust : 4,5 %")
""")
code("mf.fig_loss(full)   # têtes multi-têtes et prototypes, MELD")
md(r"""
**Lecture.** La perte de l'article ne change presque pas le macro-F1 (±1 point selon le backbone), mais elle **coûte 10 à 12 points d'exactitude** sur tous les backbones (moyenne sur les poolings moyenne, multi-têtes et prototypes). Elle fait tomber la part de prédictions *neutral* à 27–32 %, alors que 48 % des énoncés sont neutres (entropie croisée : 54–58 %). Le *logit adjustment* (`la`, Gemma-1B) fait aussi bien en mF1 sans perdre d'exactitude. La pondération par nombre effectif et le terme KL sur-corrigent donc le déséquilibre.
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

*DailyDialog* et les backbones supplémentaires sont analysés au §9.4 ; ils apparaissent déjà dans les tableaux ci-dessous.
""")
code("mf.fig_q2(full)")
code(r"""
IMB = {"meld": 18.0, "m3ed": 25.4, "emorynlp": 4.5, "akace": 22.2, "dailydialog": 491.8}
if len(full):
    t = (full.groupby(["dataset", "model", "loss", "pool"]).mf1.mean() * 100).unstack("pool").round(1)
    brut(t, "q2_mf1_par_jeu_backbone_perte")
    _r = (full[full["pool"].isin(["mean", "multihead", "prototype"]) & full.loss.isin(["unimer", "ce"])]
          .groupby(["dataset", "pool"]).mf1.mean().unstack("pool") * 100).round(1)[["mean", "multihead", "prototype"]]
    display(Markdown("**Résumé : macro-F1 (%) par jeu et pooling, moyenne sur backbones, pertes UniMER et CE, graines**")); display(_r)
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
**Réponse à Q2** (Gemma-1B gelé, 3 graines ; extension à trois backbones et à DailyDialog au §9.4). Une remarque d'abord : M3ED est un corpus **chinois**, mais le pipeline UniMER lui-même a été conçu par une équipe américaine (Santa Clara), pas pour des données chinoises.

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
## 9. Questions complémentaires

Des questions de plus, pour tester l'explication du §1 et la solidité statistique de nos conclusions :

| | Question | Coût |
|---|---|---|
| **9.1** | Si l'on **ancre vraiment** chaque tête à sa classe (la tête *k* produit seule le logit *k*), l'idée des prototypes fonctionne-t-elle ? | 30 runs |
| **9.2** | Les prototypes aident-ils au moins les **classes rares** (*fear*, *disgust*), leur raison d'être ? | prédictions existantes |
| **9.3** | Nos écarts sont-ils plus grands que l'**incertitude due au jeu de test** (bootstrap) ? | prédictions existantes |
| **9.4** | Q2 tient-il avec **d'autres backbones**, et sur un corpus **extrêmement déséquilibré** (DailyDialog, 492:1) ? | 96 runs |
| **9.5** | Peut-on **réparer la perte** là où elle s'effondre (DailyDialog) ? Quelle composante est en cause ? | 24 runs |
| **9.6** | À **capacité égale**, les prototypes rattrapent-ils les multi-têtes ? | 30 runs |
| **9.7** | Les écarts démographiques (Q3) tiennent-ils sur **plusieurs backbones**, et face à un bootstrap **par locuteur** ? | prédictions existantes |
| **9.8** | La perte d'UniMER rend-elle les probabilités du modèle **mieux ou moins bien calibrées** ? | logits existants |
| **9.9** | La perte d'UniMER fait-elle autre chose qu'**un décalage des priors**, que l'on pourrait appliquer après coup ? | logits existants |
| **9.10** | Nos conclusions tiennent-elles avec un **test sur les énoncés** et une correction pour comparaisons multiples ? Changent-elles avec la **taille** du modèle ? | prédictions existantes |
| **9.11** | La correction après coup tient-elle avec **τ réglé sans regarder les énoncés évalués** ? | logits existants |
| **9.12** | Des **ensembles** (de graines, de backbones) améliorent-ils un petit modèle à moindre coût ? | logits existants |
""")

md("### 9.1 Prototypes réellement ancrés")
code(r"""
POOLN["anchored"] = "Prototypes ancrés"
g = full[(full.dataset == "meld") & full.loss.isin(["unimer", "ce"]) & full["pool"].isin(["multihead", "prototype", "anchored"])]
_A = [ts.paired(g, "anchored", "multihead").assign(comp="ancrés − multi-têtes"),
      ts.paired(g, "anchored", "prototype").assign(comp="ancrés − prototypes")] if (g["pool"] == "anchored").any() else []
if _A and len(_A[0]) > 1:
    t = g.groupby(["model", "loss", "pool"]).mf1.agg(lambda x: f"{100*x.mean():.1f} ± {100*x.std():.1f}").unstack("pool")
    display(t.loc[sorted(t.index, key=lambda k: (SIZE.get(k[0], 9), k[1]))][["multihead", "prototype", "anchored"]])
    A = pd.concat(_A)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for j, (c, col) in enumerate([("ancrés − multi-têtes", POOLC["multihead"]), ("ancrés − prototypes", POOLC["prototype"])]):
        e = A[A.comp == c].copy(); e["lab"] = e.model.map(SHORTM) + " · " + e.loss
        e = e.sort_values(["model", "loss"], key=lambda s: s.map(SIZE) if s.name == "model" else s)
        ax.errorbar(np.arange(len(e)) + (j - .5) * .25, e.delta, yerr=e.sd, fmt="o", ms=5, lw=.8, capsize=2, color=col, label=c)
        ax.set_xticks(np.arange(len(e)), e.lab, rotation=35, ha="right")
    ax.axhline(0, color="#3d3d3a", lw=.8); ax.set_ylabel("Δ macro-F1 (pp)"); ax.legend(fontsize=8)
    ax.set_title("9.1 — Ancrer chaque tête à sa classe (MELD, 3 graines)"); plt.tight_layout(); plt.show()
    _w = A.groupby("comp").agg(cellules=("delta", "size"), gagnées=("delta", lambda x: int((x > 0).sum())), écart_moyen=("delta", "mean"))
    display(_w.round(2))
else:
    print("Runs « anchored » pas encore disponibles (3 graines nécessaires par cellule).")
""")
md(r"""
**Lecture.**
- **L'ancrage répare les prototypes.** Les prototypes ancrés battent ceux d'UniMER dans **toutes** les cellules (10 sur 10, environ +1,9 point en moyenne ; test des signes p ≈ 0,002), avec environ 4 fois moins de paramètres (≈ 0,5 M contre ≈ 2,4 M pour Gemma-270M).
- **Mais ils ne font pas mieux qu'une attention multi-têtes standard** : ils gagnent dans 5 cellules sur 10, avec un écart moyen d'environ +0,3 point, bien plus petit que la variance entre graines.
- **Ce que cela confirme.** Le léger déficit des prototypes d'UniMER vient bien de leur construction (têtes concaténées puis mélangées par un gros MLP, §1), et non de l'idée de dédier une tête à chaque classe. Une fois cette idée correctement implémentée, elle rejoint simplement le niveau de l'attention multi-têtes : **l'attention fait le travail, l'ancrage par classe n'ajoute rien de mesurable**.
""")

md("### 9.2 Les prototypes aident-ils les classes rares ?")
code(r"""
cf = ts.class_f1(full[full["pool"].isin(["mean", "multihead", "prototype", "anchored"]) & full.loss.isin(["unimer", "ce"])])
m = cf[cf.dataset == "meld"]
t = (m.groupby(["classe", "loss", "pool"]).f1.mean().unstack("pool") * 100).round(1)
display(Markdown("**F1 (%) de *fear* et *disgust* sur MELD, moyenne sur backbones et graines :**")); display(t)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
pools = [p for p in ["mean", "multihead", "prototype", "anchored"] if p in m["pool"].unique()]
for ax, c in zip(axs, ["fear", "disgust"]):
    s = m[m.classe == c].groupby(["model", "pool"]).f1.mean().unstack("pool") * 100
    s = s.loc[sorted(s.index, key=lambda k: SIZE.get(k, 9))]
    x = np.arange(len(s)); w = .8 / len(pools)
    for i, pl in enumerate(pools):
        ax.bar(x + (i - len(pools) / 2 + .5) * w, s[pl], w * .9, color=POOLC[pl], label=POOLN[pl])
    ax.set_xticks(x, [SHORTM.get(k, k) for k in s.index], rotation=30, ha="right"); ax.set_title(f"F1 de « {c} » (MELD, pertes unimer et ce)")
axs[0].set_ylabel("F1 test (%)"); axs[0].legend(fontsize=8); plt.tight_layout(); plt.show()
_r = []
for c in ["fear", "disgust"]:
    x = m[m.classe == c].pivot_table(index=["model", "loss", "seed"], columns="pool", values="f1").dropna(subset=["prototype", "multihead"])
    d = (x["prototype"] - x["multihead"]) * 100
    _r.append({"classe": c, "runs appariés": len(d), "Δ F1 prototypes − multi-têtes (pp)": round(d.mean(), 1),
               "prototypes meilleurs": f"{int((d > 0).sum())}/{len(d)}"})
display(pd.DataFrame(_r))
""")
md(r"""
**Lecture.** Les prototypes d'UniMER font **moins bien** que les multi-têtes précisément sur les classes rares qu'ils sont censés servir (*fear* et *disgust*, voir le décompte des runs appariés ci-dessus). Les prototypes ancrés remontent au niveau des multi-têtes. La justification de la méthode (mieux représenter les classes rares) n'est donc pas observée.
""")

md(r"""
### 9.3 Incertitude due au jeu de test (bootstrap)

Les écarts-types du §5 ne mesurent que la variabilité **entre graines**. Le jeu de test est lui aussi un échantillon, et il est petit pour les classes rares (50 *fear* dans MELD). On rééchantillonne donc les énoncés de test 2 000 fois, avec les mêmes tirages pour les deux poolings, et on en déduit un intervalle de confiance à 95 % pour l'écart prototypes − multi-têtes (moyenné sur les graines).
""")
code(r"""
BS = ts.bootstrap_delta(full[full.loss.isin(["unimer", "ce"])], "prototype", "multihead", B=2000)
BS = BS.sort_values(["dataset", "model", "loss"], key=lambda s: s.map(SIZE) if s.name == "model" else s).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(6.5, 0.28 * len(BS) + 1))
y = np.arange(len(BS))[::-1]
sig = (BS.ci_hi < 0) | (BS.ci_lo > 0)
ax.hlines(y, BS.ci_lo, BS.ci_hi, color=np.where(sig, POOLC["prototype"], "#b5b4ae"), lw=2)
ax.plot(BS.delta, y, "o", color="#0b0b0b", ms=4)
ax.axvline(0, color="#3d3d3a", lw=.8)
ax.set_yticks(y, [f"{d} · {SHORTM.get(m, m)} · {l}" for d, m, l in zip(BS.dataset, BS.model, BS.loss)], fontsize=7)
ax.set_xlabel("Δ macro-F1 prototypes − multi-têtes (pp), IC 95 % bootstrap"); ax.set_title("9.3 — Bleu : intervalle qui exclut 0")
plt.tight_layout(); plt.show()
print(f"{int(sig.sum())}/{len(BS)} intervalles excluent 0 ; dont en faveur des prototypes : {int((BS.ci_lo > 0).sum())}. "
      f"Aucun intervalle ne permet de conclure à un gain des prototypes." if (BS.ci_lo > 0).sum() == 0 else "")
brut(BS.round(2), "bootstrap_prototypes_vs_multitetes")
_r = BS.assign(sig_multi=BS.ci_hi < 0, sig_proto=BS.ci_lo > 0).groupby("dataset").agg(
    configurations=("delta", "size"), écart_moyen_pp=("delta", "mean"),
    IC_en_faveur_multitêtes=("sig_multi", "sum"), IC_en_faveur_prototypes=("sig_proto", "sum")).round(2)
display(_r)
""")
md(r"""
**Lecture.** Pour une configuration prise isolément, l'écart est souvent compatible avec 0 : le test de MELD est trop petit pour trancher sur une seule cellule. Mais **aucun intervalle n'est en faveur des prototypes**, et ceux qui excluent 0 vont tous dans le sens des multi-têtes. C'est l'accumulation de cellules (test des signes du §0) qui rend la conclusion solide, et non une cellule particulière. (Sur un clone public, AkaCE n'apparaît pas ici : ses prédictions ne sont pas redistribuables.)
""")

md("### 9.4 Q2 élargi : trois backbones, et DailyDialog (492:1)")
code(r"""
q2 = full[(full.dataset != "meld") & full.loss.isin(["unimer", "ce"])]
P = ts.paired(q2, "prototype", "multihead")
if len(P):
    P["imbalance"] = P.dataset.map(IMB)
    brut((q2[q2["pool"].isin(["multihead", "prototype"])].groupby(["dataset", "model", "loss", "pool"]).mf1.mean() * 100)
         .unstack("pool").round(1), "q2_elargi_par_backbone")
    display(P.groupby("dataset").agg(cellules=("delta", "size"), prototypes_meilleurs=("delta", lambda x: int((x > 0).sum())),
                                     écart_moyen_pp=("delta", "mean")).round(2))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for mdl, mk in zip(sorted(P.model.unique(), key=lambda k: SIZE.get(k, 9)), "osD^v"):
        e = P[P.model == mdl]
        ax.scatter(e.imbalance, e.delta, marker=mk, s=34, label=SHORTM.get(mdl, mdl), alpha=.85)
    ax.set_xscale("log"); ax.axhline(0, color="#3d3d3a", lw=.8)
    ax.set_xlabel("ratio de déséquilibre max/min (échelle log)"); ax.set_ylabel("Δ mF1 prototypes − multi-têtes (pp)")
    ax.set_title("9.4 — Le gain des prototypes suit-il le déséquilibre ? (un point = jeu × backbone × perte)")
    ax.legend(fontsize=8); plt.tight_layout(); plt.show()
    from scipy.stats import spearmanr
    rho = spearmanr(P.imbalance, P.delta)
    print(f"{len(P)} cellules ; prototypes > multi-têtes dans {int((P.delta > 0).sum())} ; "
          f"corrélation de Spearman entre déséquilibre et gain : ρ = {format(rho.statistic, '+.2f').replace('.', ',').replace('-', '−')} (p = {format(rho.pvalue, '.2f').replace('.', ',')})")
""")
code(r"""
g = full[(full.dataset == "dailydialog") & (full["pool"] == "multihead")]
if len(g) and g["p"].notna().all():
    LBL = ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]
    y = g.iloc[0]["y"]
    rows = [{"": "vraie répartition (test)", **{c: 100 * (y == k).mean() for k, c in enumerate(LBL)}, "exactitude": np.nan}]
    for loss, gg in g.groupby("loss"):
        p = np.concatenate(gg["p"].values)
        rows.append({"": f"prédictions, perte {loss}", **{c: 100 * (p == k).mean() for k, c in enumerate(LBL)},
                     "exactitude": 100 * gg.acc.mean()})
    display(Markdown("**DailyDialog, multi-têtes : répartition des prédictions (%) selon la perte** (2 backbones, 3 graines)"))
    display(pd.DataFrame(rows).set_index("").round(1))
""")
md(r"""
**Réponse élargie à Q2** (trois backbones : Gemma-270M, Gemma-1B, Qwen-0,5B ; cinq jeux).
- **Toujours aucun gain des prototypes** : ils battent les multi-têtes dans 3 cellules sur 22 seulement, avec un écart moyen d'environ −1,3 point. Le constat ne dépend donc pas de Gemma-1B.
- **Le gain ne suit pas le déséquilibre** : la corrélation de Spearman est nulle (ρ ≈ −0,05). Sur **DailyDialog (492:1)**, le cas le plus favorable à l'hypothèse de l'article, les prototypes font même **moins bien** (−2,4 à −3,0 points).
- **Découverte : la perte d'UniMER s'effondre complètement sur DailyDialog.** Avec elle, le modèle prédit *fear* (0,2 % du test) pour **96 %** des énoncés et ne prédit plus jamais *neutral* (82 % du test). L'exactitude tombe à **1,5 %**, contre 84 % avec l'entropie croisée, et le macro-F1 est divisé par plus de deux (≈ 15 contre ≈ 36). La pondération par nombre effectif donne à *fear* un poids bien supérieur à celui de *neutral* : plus le déséquilibre est fort, plus la perte censée le corriger devient nuisible. C'est l'inverse des affirmations A2 et A3.
""")


md(r"""
### 9.5 Réparer la perte sur DailyDialog

La perte d'UniMER combine trois éléments : des poids de classe par *nombre effectif* (β = 0,9999), un lissage des étiquettes et un terme KL vers la loi uniforme. On teste, sur DailyDialog et avec la tête multi-têtes, ce qui se passe quand on **adoucit les poids** (β = 0,999 ou 0,99), quand on garde **les poids seuls** (CE pondérée, sans lissage ni KL), et avec le ***logit adjustment*** (Menon et al., 2021), qui corrige le déséquilibre au niveau des logits plutôt que des poids.
""")
code(r"""
dfv = ts.load(variants=True); dfv = dfv[dfv.n == "full"]   # variantes de β / de taille de MLP, hors runs à effectif réduit
dd = dfv[(dfv.dataset == "dailydialog") & (dfv["pool"] == "multihead") & (dfv.group == "all")].copy()
if len(dd):
    dd["perte"] = dd.apply(lambda r: {"unimer": "UniMER (β = 0,9999, article)", "ce": "entropie croisée", "wce": "CE pondérée seule (β = 0,9999)",
                                     "la": "logit adjustment"}[r["loss"]] if not r["variant"]
                           else f"UniMER, β = {r['variant'][2:].replace('.', ',')}", axis=1)
    dd["pred_neutral"] = dd["p"].apply(lambda p: (p == 0).mean()); dd["pred_fear"] = dd["p"].apply(lambda p: (p == 6).mean())
    order = ["entropie croisée", "UniMER (β = 0,9999, article)", "CE pondérée seule (β = 0,9999)", "UniMER, β = 0,999", "UniMER, β = 0,99", "logit adjustment"]
    t = (dd.groupby("perte")[["mf1", "acc", "pred_neutral", "pred_fear"]].mean() * 100).reindex([o for o in order if o in set(dd.perte)])
    t.columns = ["macro-F1", "exactitude", "% prédit neutral", "% prédit fear"]
    display(Markdown("**DailyDialog, multi-têtes, 2 backbones × 3 graines** (vraie part de *neutral* : 81,7 % ; de *fear* : 0,2 %)")); display(t.round(1))
    fig, ax = plt.subplots(figsize=(7.5, 3))
    ax.barh(t.index[::-1], t["macro-F1"][::-1], color=["#2a78d6" if "UniMER (β = 0,9999" in i else "#8a8a85" for i in t.index[::-1]])
    for y_, (v, acc) in enumerate(zip(t["macro-F1"][::-1], t["exactitude"][::-1])):
        ax.text(v + .4, y_, f"mF1 {v:.1f} · exactitude {acc:.0f} %", va="center", fontsize=8)
    ax.set_xlabel("macro-F1 test (%)"); ax.set_xlim(0, t["macro-F1"].max() * 1.6); ax.grid(axis="y", visible=False)
    ax.set_title("9.5 — DailyDialog : quelle perte face à un déséquilibre de 492:1 ?"); plt.tight_layout(); plt.show()
""")
md(r"""
**Lecture.**
- **Les poids de classe ne sont pas le problème.** Avec *exactement les mêmes poids* (β = 0,9999) mais sans lissage ni terme KL, la CE pondérée obtient le **meilleur macro-F1** du tableau (≈ 40), avec une exactitude de ≈ 80 %.
- **L'effondrement vient de la combinaison des poids extrêmes avec le lissage des étiquettes et le terme KL vers la loi uniforme.** Ces deux termes poussent déjà les probabilités vers les classes peu fréquentes, et les poids amplifient l'effet jusqu'à ce que le modèle prédise presque toujours la classe la plus rare (*fear*).
- **Adoucir les poids répare aussi** (β = 0,99 : macro-F1 ≈ 38, exactitude ≈ 84 %), mais c'est un contournement. Le *logit adjustment* est robuste sans réglage.
- **Recommandation pratique** : sur des données très déséquilibrées, utiliser une CE pondérée simple ou le *logit adjustment*, et ne pas cumuler pondération, lissage et régularisation vers l'uniforme.
""")

md(r"""
### 9.6 Prototypes et multi-têtes à capacité égale

Les prototypes ont environ 3 fois plus de paramètres que les multi-têtes (leur MLP reçoit 7 vecteurs concaténés). Pour écarter l'explication « c'est une question de taille », on donne aux multi-têtes un MLP caché de 1 024 au lieu de 256 : leur nombre de paramètres devient **identique à celui des prototypes** (à moins de 0,1 % près, pour les 5 backbones).
""")
code(r"""
cap = dfv[(dfv.dataset == "meld") & (dfv.group == "all") & dfv.loss.isin(["unimer", "ce"]) & dfv["pool"].isin(["multihead", "prototype"])].copy()
cap = cap[cap["variant"].isin(["", "_h1024"])]
cap["tête"] = cap["pool"].map({"multihead": "multi-têtes", "prototype": "prototypes"}) + cap["variant"].map({"": "", "_h1024": " (MLP 1024)"})
if (cap["variant"] == "_h1024").any():
    t = cap.groupby(["model", "loss", "tête"]).agg(mF1=("mf1", "mean"), params=("params", "first")).unstack("tête")
    t = t.loc[sorted(t.index, key=lambda k: (SIZE.get(k[0], 9), k[1]))]
    display(Markdown("**macro-F1 (%) sur MELD et nombre de paramètres de la tête :**"))
    display(pd.concat([(t["mF1"] * 100).round(1), (t["params"] / 1e6).round(2).add_prefix("M params · ")], axis=1))
    cap["pool2"] = cap["pool"] + cap["variant"]
    P = ts.paired(cap.assign(pool=cap["pool2"]), "prototype", "multihead_h1024")
    k = int((P.delta > 0).sum())
    print(f"Prototypes > multi-têtes de même capacité : {k}/{len(P)} cellules ; écart moyen {P.delta.mean():+.2f} pp")
    P2 = ts.paired(cap.assign(pool=cap["pool2"]), "multihead_h1024", "multihead")
    print(f"Multi-têtes MLP 1024 − MLP 256 : écart moyen {P2.delta.mean():+.2f} pp ({int((P2.delta > 0).sum())}/{len(P2)} cellules en faveur du gros MLP)")
""")
md(r"""
**Lecture.**
- **À capacité égale, les prototypes ne rattrapent pas les multi-têtes** : ils ne gagnent que dans 3 cellules sur 10 (≈ −0,9 point, non significatif). L'écart se réduit par rapport aux multi-têtes standard (≈ −1,6 point), mais ne change pas de signe.
- **Agrandir le MLP n'aide pas non plus les multi-têtes** (≈ −0,7 point). Sur ≈ 10 000 exemples d'entraînement, la capacité supplémentaire est inutile et surajuste légèrement : c'est l'explication avancée au §5, maintenant vérifiée directement.
- **Conclusion** : l'absence de gain des prototypes n'est pas une question de taille. Leur structure (têtes concaténées, non ancrées) n'apporte rien, et l'excès de paramètres explique environ la moitié de leur léger déficit.
""")

md(r"""
### 9.7 Q3 sur plusieurs backbones, et le problème des locuteurs

Au §7, l'écart de genre sur MELD n'était mesuré que pour Gemma-1B. Les runs des autres backbones permettent de le mesurer pour tous. Mais il faut aussi se demander **sur combien de personnes** porte la comparaison : un bootstrap qui rééchantillonne les *répliques* les traite comme indépendantes, alors que les répliques d'un même locuteur se ressemblent. Le bootstrap correct rééchantillonne les **locuteurs**.
""")
code(r"""
_meta = ts.group_meta("gemma-3-1b-it", "meld")
_spk = _meta.groupby("speaker_gender")["speaker_id"].value_counts(normalize=True).groupby(level=0).apply(lambda x: x.iloc[:3].sum())
print("MELD, part des répliques de test prononcées par les 3 locuteurs les plus fréquents de chaque genre :",
      {k: f"{100*v:.0f} %" for k, v in _spk.items()})
Q = []
for ds, attr, a, b in [("meld", "speaker_gender", "female", "male"), ("m3ed", "speaker_gender", "female", "male"),
                       ("m3ed", "speaker_age", "child", "young")]:
    for cl in (False, True):
        Q.append(ts.group_gap_bootstrap(df, ds, attr, a, b, B=1000, cluster=cl))
Q = pd.concat(Q, ignore_index=True)
Q["significatif"] = np.where((Q.ci_lo > 0) | (Q.ci_hi < 0), "oui", "non")
fig, axs = plt.subplots(1, 3, figsize=(13, 3.2), sharey=False)
for ax, ((ds, attr), g) in zip(axs, Q.groupby(["dataset", "attr"], sort=False)):
    g = g.sort_values("model", key=lambda s: s.map(SIZE))
    models = list(dict.fromkeys(g.model)); y = np.arange(len(models))
    for j, (cl, col) in enumerate([("répliques", "#b5b4ae"), ("locuteurs", "#2a78d6")]):
        e = g[g.bootstrap == cl].set_index("model").reindex(models)
        ax.errorbar(e.delta, y + (j - .5) * .25, xerr=[e.delta - e.ci_lo, e.ci_hi - e.delta], fmt="o", ms=4, capsize=2, color=col,
                    label=f"bootstrap par {cl}")
    ax.axvline(0, color="#3d3d3a", lw=.8); ax.set_yticks(y, [SHORTM.get(m, m) for m in models])
    ax.set_title(f"{ds.upper()} · {g['écart'].iloc[0]}"); ax.set_xlabel("Δ macro-F1 (pp), IC 95 %")
axs[0].legend(fontsize=7, loc="lower right"); plt.tight_layout(); plt.show()
brut(Q.round(2), "q3_bootstrap_repliques_locuteurs")
display(Q.groupby(["dataset", "écart", "bootstrap"], sort=False).agg(
    backbones=("delta", "size"), écart_moyen_pp=("delta", "mean"),
    significatifs=("significatif", lambda x: f"{int((x == 'oui').sum())}/{len(x)}")).round(1))
""")
md(r"""
**Lecture.**
- **L'écart de genre sur MELD est le même pour les 5 backbones** : les répliques de femmes obtiennent environ 3 à 4 points de macro-F1 de plus que celles d'hommes. Avec un bootstrap sur les répliques, l'intervalle exclut 0 pour tous les backbones.
- **Mais ce n'est pas un effet de genre démontré.** 85 à 88 % des répliques de test de chaque genre viennent de trois personnages principaux de *Friends* (Rachel, Monica, Phoebe contre Ross, Chandler, Joey). Dès que l'on rééchantillonne les **locuteurs**, les intervalles s'élargissent et incluent 0 pour presque tous les backbones. On compare en fait trois personnages à trois autres : genre et personnage sont confondus.
- **M3ED** (plus de 50 locuteurs par genre, mieux répartis) : pas d'écart de genre, quel que soit le backbone.
- **Enfants (M3ED)** : scores plus bas pour les trois backbones, mais seulement 7 locuteurs enfants, dont quelques-uns produisent presque toutes les répliques. Le signal est cohérent, mais on ne peut pas le généraliser aux enfants en général.
- **Leçon de méthode** : pour des questions d'équité, l'unité statistique est le **locuteur**, pas la réplique. Un corpus tiré d'une seule série télévisée ne permet pas de conclure sur le genre.
""")

md(r"""
### 9.8 Calibration : les probabilités du modèle sont-elles fiables ?

Un modèle est **bien calibré** si, parmi les prédictions faites avec 70 % de confiance, environ 70 % sont justes. Le lissage des étiquettes et le terme KL vers l'uniforme de la perte d'UniMER agissent directement sur la confiance : ils la font baisser. On mesure donc, à partir des logits de test déjà sauvegardés (aucun nouvel entraînement) :
- l'**écart confiance − exactitude** : positif si le modèle est trop sûr de lui, négatif s'il ne l'est pas assez ;
- l'**ECE** (*expected calibration error*, 15 intervalles) : l'écart moyen entre confiance et exactitude, 0 = calibration parfaite.

Poolings moyenne, multi-têtes et prototypes ; toutes les graines. AkaCE est exclu (logits non redistribuables).
""")
code(r"""
CAL, REL = ts.calibration()
CAL["écart"] = CAL.conf - CAL.acc
brut(CAL.round(4), "calibration_par_run")
c = CAL[CAL["pool"].isin(["mean", "multihead", "prototype"])]
DS = ["meld", "emorynlp", "m3ed", "dailydialog"]
t = (c[c.loss.isin(["ce", "unimer"])].groupby(["dataset", "loss"])[["acc", "conf", "écart", "ece"]].mean() * 100).round(1)
t.columns = ["exactitude", "confiance moyenne", "confiance − exactitude", "ECE"]
display(Markdown("**Entropie croisée (`ce`) contre perte d'UniMER (`unimer`), moyenne sur backbones, poolings et graines (%) :**"))
display(t.reindex(DS, level=0))
_r = []
for a in ["unimer", "la", "wce"]:
    pv = c.pivot_table(index=["dataset", "model", "pool", "seed"], columns="loss", values=["ece", "nll"])
    if a not in pv["ece"]:
        continue
    d = pd.DataFrame({"d": (pv["ece"][a] - pv["ece"]["ce"]) * 100, "dn": pv["nll"][a] - pv["nll"]["ce"]}).dropna()
    for ds, g in d.groupby(level="dataset"):
        _r.append({"perte comparée à ce": a, "jeu": ds, "runs appariés": len(g), "Δ ECE (pp)": round(g.d.mean(), 1),
                   "ECE meilleure": f"{int((g.d < 0).sum())}/{len(g)}", "Δ log-vraisemblance négative": f"{g.dn.mean():+.2f}"})
display(Markdown("**Comparaison appariée (même backbone, pooling, graine) ; Δ < 0 = mieux calibré que l'entropie croisée :**"))
display(pd.DataFrame(_r))

fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
g = (c[c.loss.isin(["ce", "unimer"])].groupby(["dataset", "loss"])["écart"].mean() * 100).unstack().reindex(DS)
x = np.arange(len(g))
axs[0].bar(x - .2, g["ce"], .4, color="#8a8a85", label="entropie croisée")
axs[0].bar(x + .2, g["unimer"], .4, color="#2a78d6", label="perte UniMER")
axs[0].axhline(0, color="#3d3d3a", lw=.8); axs[0].set_xticks(x, [d.upper() if d != "dailydialog" else "DailyDialog" for d in g.index])
axs[0].set_ylabel("confiance − exactitude (pp)"); axs[0].set_title("> 0 : trop sûr de lui ; < 0 : pas assez"); axs[0].legend(fontsize=8)
e = (c[c.loss.isin(["ce", "unimer"])].groupby(["dataset", "loss"])["ece"].mean() * 100).unstack().reindex(DS)
axs[1].bar(x - .2, e["ce"], .4, color="#8a8a85", label="entropie croisée")
axs[1].bar(x + .2, e["unimer"], .4, color="#2a78d6", label="perte UniMER")
axs[1].set_xticks(x, [d.upper() if d != "dailydialog" else "DailyDialog" for d in e.index])
axs[1].set_ylabel("ECE (%)"); axs[1].set_title("Erreur de calibration (plus bas = mieux)"); axs[1].legend(fontsize=8)
ax = axs[2]
for loss, col, lab in [("ce", "#8a8a85", "entropie croisée"), ("unimer", "#2a78d6", "perte UniMER"), ("la", "#e8692e", "logit adjustment (Gemma-1B)")]:
    r = REL[(REL.dataset == "meld") & (REL.loss == loss) & (REL["pool"] == "multihead")]
    r = r[r.n >= 20]
    if len(r):
        ax.plot(r.conf * 100, r.acc * 100, "o-", ms=3, color=col, label=lab)
ax.plot([0, 100], [0, 100], ":", color="#3d3d3a", lw=.8)
ax.set_xlabel("confiance (%)"); ax.set_ylabel("exactitude (%)"); ax.set_xlim(10, 100); ax.set_ylim(0, 100)
ax.set_title("Fiabilité · MELD · multi-têtes (au-dessus = pas assez confiant)", fontsize=9); ax.legend(fontsize=7)
plt.suptitle("9.8 — Calibration selon la perte (pointillés : calibration parfaite)"); plt.tight_layout(); plt.show()
""")
md(r"""
**Lecture.**
- **Avec l'entropie croisée, les têtes sont trop sûres d'elles** sur tous les jeux : leur confiance moyenne dépasse leur exactitude de 5 points (MELD) à 21 points (M3ED).
- **Sur M3ED et EmoryNLP, la perte d'UniMER corrige presque parfaitement ce défaut** : la confiance rejoint l'exactitude (écart ≈ 0) et l'ECE baisse de 12 à 16 points, dans 35 runs appariés sur 36. C'est un **avantage réel de la perte, que l'article ne mentionne pas** : le lissage et le terme KL jouent le rôle d'une calibration.
- **Sur MELD, elle dépasse la cible** : le modèle devient trop *peu* sûr de lui (confiance inférieure de 10 points à l'exactitude). L'ECE ne s'améliore que de 2 points et la log-vraisemblance se dégrade. Le *logit adjustment* fait mieux (ECE −6 points, Gemma-1B).
- **Sur DailyDialog, la calibration s'effondre** avec la prédiction (ECE 45 %), alors que la CE pondérée seule reste aussi bien calibrée que l'entropie croisée.
- **Conclusion** : l'effet de la perte sur la calibration dépend du jeu. Il est bénéfique quand le modèle de base est très surconfiant, excessif sinon. Une solution standard et sans risque serait de **calibrer après coup** (*temperature scaling* sur le dev), ce que nous n'avons pas testé : seuls les logits de test sont sauvegardés.
""")

md(r"""
### 9.9 La perte d'UniMER n'est-elle qu'un décalage des priors ?

Si la perte sert surtout à déplacer les décisions vers les classes rares, une correction **après coup** devrait faire à peu près la même chose. On le vérifie **sans réentraîner** : sur les logits de test enregistrés de chaque tête entraînée en entropie croisée, on applique le *logit adjustment* post-hoc (Menon et al., 2021) : $\hat y = \arg\max_k\ \ell_k - \tau \log \pi_k$, avec $\pi$ les fréquences du train et **τ = 1 fixé a priori** (aucun réglage sur le test). La courbe en τ n'est qu'une analyse de sensibilité.

Calcul : `analysis/posthoc_la.py` (≈ 1 min, CPU). Le notebook relit ses tableaux et ne le relance que s'ils manquent. AkaCE est exclu (logits non redistribuables).
""")
code(r"""
import posthoc_la
if not (TAB / "posthoc_la_cells.csv").exists():
    posthoc_la.main()
PR = pd.read_csv(TAB / "posthoc_la_runs.csv"); PC = pd.read_csv(TAB / "posthoc_la_cells.csv"); PT = pd.read_csv(TAB / "posthoc_la_tau.csv")
v = PR[((PR.loss == "ce") | ((PR.loss == "unimer") & (PR.tau == 0)))].copy()
v["variante"] = np.where(v.loss == "unimer", "perte UniMER", np.where(v.tau == 1, "CE + correction après coup (τ = 1)", "CE"))
t = v.groupby(["dataset", "variante"])[["mf1", "acc", "f1_fear", "f1_disgust", "pred_neutral"]].mean().round(1)
t.columns = ["macro-F1", "exactitude", "F1 fear", "F1 disgust", "% prédit neutral"]
display(Markdown("**Moyenne sur backbones, poolings et graines (%) :**")); display(t)
s = PC.groupby("comparaison", sort=False).agg(cellules=("delta_mf1", "size"), gagnées=("delta_mf1", lambda x: int((x > 0).sum())),
    Δ_mF1_pp=("delta_mf1", "mean"), Δ_exactitude_pp=("delta_acc", "mean"),
    IC_favorable=("ic_bas", lambda x: int((x > 0).sum())), IC_défavorable=("ic_haut", lambda x: int((x < 0).sum()))).round(2)
display(Markdown("**Comparaisons appariées (même backbone, pooling, graine) ; IC à 95 % par bootstrap sur les énoncés du test :**")); display(s)
display(Markdown("**Sensibilité à τ (têtes CE, macro-F1 moyen, calculé sur le test : indicatif) :**"))
_pt = PT.pivot(index="tau", columns="dataset", values="mf1").round(1)
_pt.index = [fr(t, ".2f") for t in _pt.index]; _pt.index.name = "τ"
display(_pt)
display(Image(str(ROOT / "paper/figs/fig16_posthoc_la.png"), width=900))
""")
md(r"""
**Lecture.**
- **La correction après coup fait jeu égal avec la perte d'UniMER** (22 cellules sur 39 ; +0,8 pp de macro-F1 et +6 pp d'exactitude en moyenne). Sur MELD, les deux produisent le même compromis : F1 de *fear* de 9,2 contre 8,1, part de *neutral* prédite de 28 contre 30 % (vraie part : 48 %). L'essentiel de ce que fait la perte est donc un **décalage des priors**.
- **Différence décisive : une correction après coup ne peut pas faire s'effondrer l'entraînement.** Sur DailyDialog, elle garde 36 de macro-F1 et 74 % d'exactitude, là où la perte d'UniMER tombe à 15 et 1,7 %.
- **Mais τ = 1 corrige trop**, comme la perte : sur MELD, il coûte 3 pp de macro-F1 par rapport à l'entropie croisée seule. La correction utile est plus faible (τ ≈ 0,25 à 0,5 : +0,3 à +3,5 pp selon le jeu). Cette valeur n'est estimée que **sur le test** : pour la régler proprement, il faut enregistrer les logits du dev (à faire).
""")

md(r"""
### 9.10 Tests sur les énoncés du test, et effet de la taille

**Pourquoi.** Avec 3 graines, un test de Wilcoxon sur les graines ne peut jamais descendre sous p = 0,25 : aucun écart ne peut y être significatif. On teste donc chaque écart par **bootstrap apparié sur les énoncés du test** (10 000 tirages ; mêmes énoncés pour toutes les graines ; écart moyenné sur les graines), puis on applique une **correction de Holm sur les 94 écarts à la fois**. On trace aussi chaque écart en fonction de la **taille du backbone** : c'est la question centrale de l'orientation « petits modèles ».

Calcul : `analysis/scale_stats.py` (≈ 5 min, CPU). Le notebook relit ses tableaux et ne le relance que s'ils manquent.
""")
code(r"""
import scale_stats
if not (TAB / "stats_cells.csv").exists():
    scale_stats.main()
SC = pd.read_csv(TAB / "stats_cells.csv"); ST = pd.read_csv(TAB / "scale_trend.csv")
s = pd.DataFrame([{"comparaison": c, "cellules": len(g), "Δ mF1 moyen (pp)": fr(g.delta_mf1.mean(), "+.1f"),
    "écart > 0": int((g.delta_mf1 > 0).sum()),
    "significatifs en faveur (Holm)": int((g.significatif_holm & (g.delta_mf1 > 0)).sum()),
    "significatifs en défaveur (Holm)": int((g.significatif_holm & (g.delta_mf1 < 0)).sum()),
    "Δ exactitude (pp)": fr(g.delta_acc.mean(), "+.1f")} for c, g in SC.groupby("comparaison", sort=False)]).set_index("comparaison")
display(Markdown("**Écarts appariés sur la grille gelée, correction de Holm sur l'ensemble :**")); display(s)
m = SC[SC.dataset == "meld"].pivot_table(index="model", columns="comparaison", values="delta_mf1")
m = m.loc[sorted(m.index, key=lambda k: scale_stats.PARAMS_B[k])]
m.index = [f"{scale_stats.SHORT[k]} ({fr(scale_stats.PARAMS_B[k], '.2f')}B)" for k in m.index]
display(Markdown("**MELD : écart moyen par backbone (pp de macro-F1), du plus petit au plus grand :**")); display(m.round(1))
t = ST.rename(columns={"pente_pp_par_doublement": "pente (pp par doublement)", "spearman_rho": "ρ de Spearman", "spearman_p": "p"})
for _c, _f in [("pente (pp par doublement)", "+.2f"), ("ρ de Spearman", "+.2f"), ("p", ".3f")]:
    t[_c] = t[_c].map(lambda x: fr(x, _f))
display(Markdown("**Tendance avec la taille (décodeurs ; jeux couverts par au moins 3 tailles, écart centré par jeu) :**"))
display(t[["comparaison", "portée", "cellules", "tailles", "pente (pp par doublement)", "ρ de Spearman", "p"]].round(3))
display(Image(str(ROOT / "paper/figs/fig17_scale.png"), width=950))
""")
md(r"""
**Lecture.**
- **Avec un test valide, les conclusions tiennent.** L'attention bat la moyenne des tokens dans les 10 cellules, toutes significatives après Holm (+14,8 pp). Les prototypes ne battent **jamais** significativement les multi-têtes (1 cellule positive sur 26, 4 défaites significatives). La perte d'UniMER n'apporte **aucun** gain significatif de macro-F1 : ses 5 écarts significatifs sont des pertes (4 sur DailyDialog, 1 sur MELD).
- **Les prototypes ancrés battent ceux d'UniMER dans 10 cellules sur 10** (3 significatives), mais pas les multi-têtes (aucune).
- **La taille ne change rien au pooling entre 0,27B et 1,5B** : l'avantage de l'attention reste entre 14 et 18 pp, l'écart prototypes − multi-têtes reste négatif.
- **Seul le coût de la perte diminue avec la taille** (+0,5 pp par doublement, ρ = 0,42, p = 0,02). Attention : 4 tailles seulement, et des cellules non indépendantes (plusieurs poolings par backbone). C'est une indication, pas une loi : plus le modèle est petit, plus la perte d'UniMER lui coûte.
- **Piège évité** : DailyDialog n'a tourné qu'avec les deux plus petits backbones. L'inclure dans la tendance ferait croire à un fort effet de la taille, qui n'est en fait qu'un effet de composition. La tendance ne retient donc que les jeux couverts par au moins trois tailles.
""")

md(r"""
### 9.11 Régler τ sans regarder les énoncés évalués

Au §9.9, τ = 1 corrige trop, et la meilleure valeur n'était visible que sur le test. Les runs n'enregistrent pas les logits du dev ; on fait donc une **validation croisée sur le test** : on coupe le test en deux moitiés au hasard, on choisit τ sur l'une (grille 0 à 2, pas 0,125, critère macro-F1), on mesure sur l'autre, puis on inverse ; 20 découpages. Les références (CE seule, τ = 1, perte d'UniMER) sont mesurées sur exactement les mêmes moitiés.

Calcul : `analysis/crossfit_tau.py` (≈ 10 s, CPU).
""")
code(r"""
import crossfit_tau
if not (TAB / "crossfit_tau_cells.csv").exists():
    crossfit_tau.main()
CF = pd.read_csv(TAB / "crossfit_tau_cells.csv"); CFR = pd.read_csv(TAB / "crossfit_tau_runs.csv")
t = CF.groupby("dataset")[["ce", "tau1", "cross", "unimer", "acc_ce", "acc_cross", "acc_unimer"]].mean().round(1)
t["τ choisi (médiane)"] = CFR.groupby("dataset").tau_choisi.median().map(lambda x: fr(x, ".2f"))
t.columns = ["mF1 CE", "mF1 τ = 1", "mF1 τ réglé", "mF1 perte UniMER", "exact. CE", "exact. τ réglé", "exact. perte UniMER", "τ choisi (médiane)"]
display(Markdown("**Moitié du test non vue au réglage ; moyenne sur backbones, poolings et graines (%) :**")); display(t)
from scipy.stats import binomtest
_r = []
for a, b, lab in [("cross", "ce", "τ réglé − CE"), ("cross", "unimer", "τ réglé − perte UniMER"), ("cross", "tau1", "τ réglé − τ = 1")]:
    d = (CF[a] - CF[b]).dropna(); k = int((d > 0).sum())
    _r.append({"comparaison": lab, "cellules": len(d), "positives": k, "Δ moyen (pp)": fr(d.mean(), "+.2f"),
               "Δ médian (pp)": fr(d.median(), "+.2f"), "test des signes": _pv(binomtest(k, len(d)).pvalue)})
display(pd.DataFrame(_r).set_index("comparaison"))
display(Image(str(ROOT / "paper/figs/fig18_crossfit_tau.png"), width=850))
""")
md(r"""
**Lecture.**
- **Réglée honnêtement, la correction après coup bat la CE dans 36 cellules sur 39** (+1,0 pp de macro-F1 en moyenne, de +0,2 sur EmoryNLP à +3,2 sur DailyDialog) **et la perte d'UniMER dans 35 sur 39** (+3,6 pp ; hors DailyDialog, +0,1 à +1,6), en coûtant moins d'exactitude (MELD : 53,4 % contre 45,3 %).
- **τ ≈ 0,5 sur les quatre jeux** : la moitié de la correction théorique. C'est cohérent avec la sur-correction de τ = 1 et de la perte d'UniMER.
- **Prudence** : les cellules ne sont pas indépendantes (plusieurs poolings par backbone), et les deux moitiés viennent de la même distribution. Un vrai dev reste préférable (à faire : enregistrer ses logits).
""")

md(r"""
### 9.12 Ensembles de petits modèles

Deux façons de combiner des prédictions, toujours à partir des logits de test enregistrés (moyenne des probabilités) :
- **Ensemble de graines** : plusieurs têtes entraînées avec des graines différentes sur le **même backbone gelé**. Le passage dans le backbone est partagé : le surcoût se limite à quelques petites têtes.
- **Ensemble de backbones** : plusieurs petits backbones, chacun avec sa tête (même pooling, même perte, même graine). Le coût d'inférence est à peu près la somme des paramètres des backbones.

Calcul : `analysis/ensembles.py` (≈ 30 s, CPU).
""")
code(r"""
import ensembles
if not (TAB / "ensembles_tests.csv").exists():
    ensembles.main()
ES = pd.read_csv(TAB / "ensembles_seeds.csv"); EB = pd.read_csv(TAB / "ensembles_backbones.csv"); ET = pd.read_csv(TAB / "ensembles_tests.csv")
t = ES[ES.loss.isin(["ce", "unimer"])].groupby(["dataset", "loss"]).agg(cellules=("gain_mf1", "size"),
      positives=("gain_mf1", lambda x: int((x > 0).sum())), gain_mF1_pp=("gain_mf1", "mean")).round(2)
display(Markdown(f"**Ensembles de graines : gain de macro-F1 sur la tête seule** (toutes pertes : {int((ES.gain_mf1 > 0).sum())} cellules positives sur {len(ES)}, gain moyen {fr(ES.gain_mf1.mean(), '+.2f')} pp)")); display(t)
b = EB[(EB.dataset == "meld") & (EB["pool"] == "multihead") & (EB.loss == "ce")].sort_values("mf1", ascending=False)
display(Markdown("**MELD, multi-têtes, CE : modèles seuls et 5 meilleurs ensembles de backbones (moyenne sur 3 graines) :**"))
_b = pd.concat([b[b.k == 1], b[b.k > 1].head(5)])[["combo", "params_B", "mf1", "acc"]].set_index("combo")
_b["params_B"] = _b.params_B.map(lambda x: fr(x, ".2f")); _b.columns = ["paramètres (B)", "macro-F1", "exactitude"]
display(_b.round(1))
display(Markdown("**Comparaisons clés (MELD, CE ; bootstrap apparié sur les énoncés, 10 000 tirages) :**"))
_e = ET.set_index(["pool", "comparaison"]).copy()
for _c in ["delta_mf1", "ic_bas", "ic_haut"]:
    _e[_c] = _e[_c].map(lambda x: fr(x, "+.2f"))
_e["p_boot"] = _e.p_boot.map(lambda x: fr(x, ".4f"))
_e.columns = ["Δ macro-F1 (pp)", "IC bas", "IC haut", "p"]
display(_e)
display(Image(str(ROOT / "paper/figs/fig19_ensembles.png"), width=900))
""")
md(r"""
**Lecture.**
- **Les ensembles de graines sont le gain le moins cher** : +1,6 pp de macro-F1 en moyenne, positif dans 83 cellules sur 85. C'est autant que le gain revendiqué pour les prototypes (+1,4 pp), pour quelques petites têtes de plus. Le gain est plus fort avec la perte d'UniMER (+1,7 à +2,2 pp hors DailyDialog) qu'avec la CE (+1,0 à +1,3), signe que cette perte rend les têtes plus instables d'une graine à l'autre.
- **Les ensembles de backbones sont peu rentables.** Gemma-270M + Qwen-0,5B (0,76B) font jeu égal avec Qwen-1,5B seul (−0,3 pp, IC [−2,5 ; +1,9]) et battent le meilleur des deux (+1,9 pp, IC [+0,7 ; +3,1]). Mais Gemma-1B seul (42,7) fait presque aussi bien que le meilleur ensemble de 4 backbones (43,2, pour 3,4B). Sur les autres jeux, l'ensemble de tous les backbones ne gagne pas plus de 0,9 pp sur le meilleur d'entre eux.
- **Conclusion pratique** : sur un petit modèle gelé, moyenner quelques têtes est presque gratuit et rapporte autant qu'un changement d'architecture ; pour aller plus loin, mieux vaut choisir le bon backbone que d'en empiler plusieurs.
""")

md(r"""
## 10. Conclusions et suite

**Comment les petits modèles (0,27B à 1,5B, texte seul) réagissent à UniMER**
- **L'attention les aide, le reste de la recette non.** +14,8 pp de macro-F1 grâce à l'attention, significatif partout ; aucun gain significatif des prototypes ni de la perte (§9.10).
- **Rien ne change avec la taille dans cette plage**, sauf le coût de la perte, un peu plus faible pour les plus grands (§9.10).
- **La langue compte bien plus que la méthode** (§6, §9.4).
- **Les échecs ont des causes identifiables et des corrections simples** : ancrer les têtes (§9.1), ne pas cumuler pondération, lissage et KL (§9.5), corriger les priors après coup plutôt que dans la perte (§9.9) ; avec τ ≈ 0,5 réglé honnêtement, cette correction bat la perte d'UniMER dans 35 cellules sur 39 (§9.11).
- **Le gain le moins cher vient des ensembles de graines** : +1,6 pp en moyennant quelques têtes sur le même backbone gelé ; combiner plusieurs backbones rapporte peu (§9.12).

**Détail, établi à ce stade (petits modèles, backbone gelé, 3 à 5 graines)**
1. **Le pooling par prototypes n'apporte rien** par rapport à une attention multi-têtes standard. Le résultat est le même pour 5 backbones et 4 jeux de données, et les prototypes sont plus souvent légèrement en dessous (test des signes ci-dessus). L'ablation de l'article, sur une seule graine, ne permettait pas de voir ça.
2. **Ce n'est pas propre à Gemma (Q1)** : mêmes conclusions pour Qwen et XLM-R. La taille du backbone aide un peu ; le pooling, non.
3. **La perte anti-déséquilibre de l'article sur-corrige** : mF1 inchangé, mais −10 à −12 points d'exactitude sur MELD, et le modèle prédit trop les classes rares ; sur DailyDialog, l'exactitude s'effondre sous 2 % (§9.4–9.5). Un *logit adjustment* fait aussi bien sans ce coût.
4. **Changer de jeu de données (Q2)** fait varier les scores de 15 à 41 de mF1, surtout selon la langue, mais ne fait apparaître aucun gain des prototypes, même sur les jeux très déséquilibrés.
5. **Questions complémentaires (§9)** : des prototypes *réellement* ancrés à leur classe réparent le déficit d'UniMER, mais ne dépassent pas l'attention multi-têtes ; les prototypes d'UniMER font moins bien sur les classes rares ; sur un corpus très déséquilibré (DailyDialog), la perte de l'article s'effondre (96 % de prédictions *fear*), à cause du cumul des poids avec le lissage et le terme KL, et non des poids eux-mêmes ; à capacité égale, les prototypes ne rattrapent toujours pas les multi-têtes ; enfin, **point en faveur de la perte** : elle corrige la surconfiance des têtes sur M3ED et EmoryNLP (calibration presque parfaite), mais va trop loin sur MELD (§9.8).
6. **Groupes démographiques (Q3, §7 et §9.7)** : léger désavantage pour les énoncés d'hommes dans MELD, identique pour les 5 backbones, mais confondu avec les quelques personnages principaux (non significatif avec un bootstrap par locuteur) ; rien sur le genre dans M3ED, et des groupes d'âge trop petits pour conclure. Entraîner sur un seul groupe ne crée pas d'avantage pour ce groupe.

**Limites**
- **Portée** : petits modèles (≤ 1,5B) en texte seul ; rien sur UniMER à 12B avec vidéo.
- **Plage de tailles étroite** : quatre décodeurs sous 2B, pas d'extrapolation possible.
- **Backbone gelé** pour presque tous les runs ; le seul LoRA (Gemma-270M, 1 époque) est instable.
- **3 graines** par cellule (5 pour Gemma-270M sur MELD), compensées en partie par le bootstrap sur les énoncés.
- **τ de la correction après coup** : réglé sur une moitié du test et évalué sur l'autre (§9.11), faute de logits de dev ; honnête, mais un vrai dev reste préférable.
- **Ensembles** : coût approché par la somme des paramètres, sans mesure de latence ; ensembles de backbones évalués à graine égale seulement.
- **Grille incomplète** : Qwen-1,5B et XLM-R sur MELD seul, DailyDialog sur deux backbones, AkaCE exclu des tests (non redistribuable). L'entraînement par groupe (Q3) n'a été fait que sur Gemma-3-1B.

**Suite, par priorité**
1. Tailles 3–4B à backbone gelé (Qwen2.5-3B, Gemma-3-4B, Llama-3.2-3B) : `colab/UniMER_colab.ipynb` est prêt, un GPU de 12 Go suffit.
2. Un LoRA stable à 1B, perte d'UniMER contre entropie croisée, 3 graines, plusieurs époques.
3. Enregistrer les logits du dev et passer à 10 graines : confirmer τ sur un vrai dev, resserrer les tests, mesurer les ensembles au-delà de 5 têtes.
4. Compléter la grille (tous backbones × tous jeux), puis la tokenisation des langues peu dotées (akan).
5. Plus tard : analyse multimodale (descriptions générées) et IEMOCAP (licence à demander).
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
python analysis/posthoc_la.py && python analysis/scale_stats.py   # §9.9 et §9.10 (CPU, sans données)
python analysis/crossfit_tau.py && python analysis/ensembles.py    # §9.11 et §9.12 (CPU, sans données)
python paper/make_figures.py && (cd paper && tectonic main.tex)   # papier intermédiaire
```
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                                "language_info": {"name": "python"}})
nbf.write(nb, ROOT / "UniMER_reevaluation.ipynb")
print("écrit :", ROOT / "UniMER_reevaluation.ipynb")
