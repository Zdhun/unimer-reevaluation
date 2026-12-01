# Reproduction de la figure 2 (F1 des émotions rares) sur MELD complet

## Configuration

| | Article (UniMER) | Nous |
|---|---|---|
| Données | MELD complet, texte + description multimodale | MELD complet (9 989 / 1 109 / 2 610), **texte seul** |
| Backbone | Gemma-3-12B-it | **Gemma-3-270M-it** (44× plus petit) |
| LoRA | r=64, α=128, toutes les projections | identique (r=64, α=128, `all`) |
| Pooling | prototypes de classe | prototypes (proj 256, MLP 256, Xavier) ; ablations `multihead` (7 têtes libres, même capacité) et `mean` |
| Contexte | 40 énoncés | 40, troncature **à gauche**, max_len 320 |
| Optimisation | AdamW 5e-5, cosinus, batch effectif 48, 1 époque | identique (micro-batch 8 × 6 accumulations), soit ~209 pas d'optimisation |
| Perte | CE pondérée (β=0,9999) + lissage 0,15 + KL λ=0,02 | identique |
| Sélection | « meilleure graine » (jeu non précisé), early stopping patience 3 | évaluation sur le **dev** tous les 20 pas, patience 3, meilleur checkpoint du dev rechargé ; meilleure graine choisie **sur le dev** |
| Graines | 5 | 42, 123, 456, 789, 2024 |
| Calcul | A100 80 Go, 1,6–2,8 h | Mac M1 Max (MPS, fp32), **~9,4 min par run**, 15 runs ≈ 2 h 20 |

Fichiers : `ep1_meld_gemma-3-270m-it_<pooling>_s<graine>.json` (prédictions, logits, historique dev). Analyse : `analysis/fig2_meld.py`. Figures : `figs/fig2_meld.png`, `figs/fig3_confusion_meld.png`.

## Résultats (test, moyenne ± écart-type sur 5 graines, en %)

| Pooling | Acc | wF1 | mF1 | F1 Fear | F1 Disgust | Meilleure graine (dev) : Fear / Disgust / mF1 |
|---|---|---|---|---|---|---|
| Moyenne | 23,8 ± 7,5 | 28,0 ± 7,7 | **19,1 ± 4,8** | 4,4 ± 2,7 | 4,8 ± 1,7 | s456 : 4,7 / 3,6 / 26,8 |
| Multi-têtes (w/o Proto) | 23,2 ± 8,0 | 24,8 ± 8,5 | 14,8 ± 4,0 | 3,8 ± 2,4 | 4,4 ± 4,2 | s123 : 2,9 / 9,1 / 20,5 |
| Prototypes (UniMER) | 24,6 ± 9,3 | 27,3 ± 13,2 | 17,9 ± 7,7 | 4,3 ± 1,9 | 4,0 ± 1,9 | s789 : 4,6 / 6,5 / 27,8 |
| *Article, texte seul (tab. 7, graine 42)* | *69,9* | *69,3* | *54,6* | *n.p.* | *n.p.* | |
| *Article, multimodal (meilleure graine)* | *71,1* | *70,7* | *58,7* | *39,6* | *48,1* | |
| *Référence « toujours neutral »* | *48,1* | *31,3* | *9,3* | *0* | *0* | |

*n.p. = non publié.*

### Prototypes contre multi-têtes (même capacité), graine par graine

| Graine | ΔmF1 | p (permutation appariée) | ΔF1 Fear | ΔF1 Disgust |
|---|---|---|---|---|
| 42 | +8,6 | 0,001 | +2,5 | −0,1 |
| 123 | −9,5 | 0,001 | −0,5 | −7,1 |
| 456 | +5,0 | 0,001 | −0,1 | +3,3 |
| 789 | +11,2 | 0,001 | −1,9 | −0,7 |
| 2024 | −0,1 | 0,865 | +2,6 | +2,9 |
| **Moyenne** | **+3,0 ± 8,2** | | | |

Pour chaque graine, l'écart est souvent « significatif » (p = 0,001), mais **son signe change d'une graine à l'autre**. Le test par graine mesure la différence entre deux modèles particuliers, pas entre deux méthodes. Sur les 5 graines, le gain moyen des prototypes (+3,0) est bien plus petit que son écart-type (8,2). Contre la moyenne simple, les prototypes font **moins bien** (−1,2 pp de mF1).

## Interprétation

1. **La figure 2 n'est pas reproduite à cette échelle.** F1 Fear ≈ 4 et F1 Disgust ≈ 4–5 pour toutes les variantes, contre 39,6 et 48,1 dans l'article. C'est même sous les anciennes baselines de la figure 2 (DialogueRNN : 10,8 pour Fear ; LR-GCN : 10,7 pour Disgust).
2. **Aucun pooling ne se distingue.** Les écarts entre variantes (≤ 4,3 pp de mF1) sont dominés par la variance entre graines (4 à 8 pp). Le pooling par prototypes n'apporte pas de gain robuste face à une ablation de même capacité, ni face à une simple moyenne.
3. **Le modèle sous-apprend et s'effondre sur une classe rare, au lieu de s'effondrer sur neutral.** Toutes les exactitudes (≈ 24 %) sont sous la référence « toujours neutral » (48 %). Dans les prédictions de test :
   - neutral n'est prédit que pour 0 à 40 % des énoncés (contre 48 % de neutres réels) ; la graine 2024 des prototypes ne prédit **jamais** neutral ;
   - disgust, qui représente 2,6 % du test, est prédit pour jusqu'à **46 %** des énoncés selon la graine. La matrice de confusion (fig. 3, à droite) montre une colonne « dis » sur-prédite pour toutes les vraies classes (+19 à +30 pp).
   - Explication probable : avec β=0,9999, le poids de disgust est ~14× celui de neutral. Avec seulement ~209 pas d'optimisation, il domine l'apprentissage, et le KL vers l'uniforme pousse dans le même sens. Le checkpoint choisi sur le dev est parfois celui du **pas 20** (prototypes s123, multi-têtes s456, moyenne s123), c'est-à-dire un modèle quasiment non entraîné. L'apprentissage est donc instable : le dev ne s'améliore presque plus après quelques dizaines de pas.
4. **Ce qui ne permet pas de conclure contre l'article :** un backbone 44× plus petit, le texte seul et 1 époque. L'article montre lui-même qu'enlever la description multimodale coûte −2,7 pp de mF1. Le gros de l'écart vient sans doute de la taille du modèle.
5. **Ce qui est solide :** à cette échelle, les mécanismes « anti-déséquilibre » de l'article (pondération effective + KL) **ne suffisent pas** et déstabilisent l'entraînement. Le choix du pooling est un effet de second ordre, noyé dans la variance des graines. Cela rejoint notre critique principale : l'article justifie les prototypes par une ablation sur une seule graine (−1,4 pp de mF1, alors que l'écart-type est de ±1,3 pp).

## Écarts au protocole

- Backbone 270M au lieu de 12B, texte seul, fp32 sur MPS.
- Meilleure graine choisie sur le dev, alors que l'article ne précise pas le jeu utilisé (probablement le test).
- Pas de variante à 3 époques : annulée faute de temps.

## Suite recommandée

1. **Ablation de la perte** (le plus urgent, environ 2 h 20 sur le Mac) : sans poids de classes, sans KL, et *logit adjustment* post-hoc à la place des poids. Objectif : vérifier si l'effondrement sur disgust vient bien de la pondération.
2. **Plus d'entraînement :** 3 époques ou lr 1e-4, au moins pour les prototypes et la moyenne.
3. **Backbone plus grand sur GPU** (Kaggle, Colab Pro ou Jean Zay) : Gemma-3-1B et 4B, puis 12B pour le point de comparaison avec l'article.
