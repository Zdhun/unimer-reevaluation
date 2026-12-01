# Reproduction du notebook CPU (MELD, sous-ensemble 800/200)

**Protocole :** MELD en texte seul, 800 énoncés d'entraînement et 200 de test (graine de tirage 42). Contexte k=3, max_len 128, LoRA r=8 α=16 sur q/k/v/o, 3 époques, batch 8, lr 1e-4 en cosinus. Perte : CE pondérée β=0,9999, lissage 0,15, λ_KL 0,02. Graines 42/123/456/789/2024, MPS, float32. Chaque run est enregistré dans un JSON (y_true/y_pred) dans `gemma-3-270m-it/` et `qwen2.5-0.5b-instruct/`. L'agrégation se fait avec `analysis/summarize_cpu.py <dossier>`.

## Sous-ensemble

| | neutral | joy | surprise | anger | sadness | disgust | fear |
|---|---|---|---|---|---|---|---|
| Train | 385 | 137 | 90 | 97 | 52 | 21 | 18 |
| Test | 97 | 24 | 24 | 31 | 20 | 2 | 2 |

Le test ne contient que 2 exemples de peur et 2 de dégoût : le F1 de ces deux classes n'est pas interprétable.

Référence « toujours neutral » : acc 48,5 · wF1 31,7 · mF1 9,3.

## Gemma-3-270M-it (référence principale)

Moyenne ± écart-type sur 5 graines, en %.

| Variante | Acc | wF1 | mF1 | Paramètres entraînables |
|---|---|---|---|---|
| Gelé + logreg | **39,5 ± 0,0** | **38,6 ± 0,0** | **23,5 ± 0,0** | 4,5 k |
| LoRA + moyenne | 11,1 ± 2,4 | 13,8 ± 3,3 | 10,1 ± 2,8 | ≈0,78 M |
| LoRA + une tête | 12,0 ± 3,0 | 14,9 ± 3,4 | 11,0 ± 1,9 | 0,78 M (0,29 %) |
| LoRA + prototypes | 21,3 ± 3,2 | 26,8 ± 3,8 | 18,8 ± 2,0 | 4,06 M (1,49 %) |

Les prototypes battent la tête unique de **+7,8 ± 3,0 pp** de mF1. Écart par graine : +9,9 / +4,2 / +8,4 / +11,3 / +5,4. Le test de permutation apparié donne p < 0,01 pour 3 graines sur 5 (p = 0,18 et 0,12 pour les deux autres). Le Wilcoxon sur les graines donne p = 0,062, ce qui est le minimum possible avec n = 5.

## Qwen2.5-0.5B-Instruct (repli)

| Variante | Acc | wF1 | mF1 |
|---|---|---|---|
| Gelé + logreg | **45,5** | **43,7** | 23,9 |
| LoRA + moyenne | 16,7 ± 3,8 | 20,8 ± 4,4 | 13,7 ± 3,1 |
| LoRA + une tête | 15,8 ± 2,1 | 18,7 ± 2,5 | 14,2 ± 1,9 |
| LoRA + prototypes | 29,1 ± 2,2 | 33,9 ± 2,7 | **24,6 ± 1,8** |

Les prototypes battent la tête unique de **+10,3 ± 3,4 pp** de mF1. Le test de permutation donne p < 0,03 sur les 5 graines.

Diversité des têtes de prototype (écart L1 moyen entre têtes, échelle de 0 à 2) : 0,13 pour Gemma et 0,16 pour Qwen. Les têtes regardent des tokens légèrement différents, mais restent très proches.

## Comparaison avec l'article

| | Acc | wF1 | mF1 |
|---|---|---|---|
| Article, meilleure graine | 71,1 | 70,7 | 58,7 |
| Article, moyenne de 5 graines | 70,7 ± 0,4 | 70,3 ± 0,5 | 57,3 ± 1,3 |
| Nous, Gemma-270M, prototypes | 21,3 | 26,8 | 18,8 |
| Nous, Gemma-270M, logreg | 39,5 | 38,6 | 23,5 |

L'écart était attendu : modèle 44 fois plus petit, 12 fois moins de données, pas de description multimodale, contexte de 3 énoncés au lieu de 40, rang LoRA de 8 au lieu de 64. Il ne permet de conclure ni pour ni contre la méthode.

## Interprétation

1. **Avec ce budget, LoRA dégrade les résultats.** Toutes les variantes LoRA restent sous la sonde gelée, et leur exactitude est bien inférieure à celle de « toujours neutral ». Le modèle prédit surtout les classes rares : avec Gemma et les prototypes, seuls 19 % des énoncés neutres sont prédits neutres. Cause probable : avec ~300 pas seulement, les poids effectifs (×21 entre fear et neutral) et le terme KL vers l'uniforme éloignent le modèle de la classe majoritaire avant qu'il apprenne des frontières utiles. Il faudra tester plus d'époques, une sélection sur le dev, et une ablation des poids et du KL.
2. **Le gain des prototypes (+8 à +10 pp) est confondu avec la capacité.** Le MLP K·d → d → d multiplie par 5 à 7 le nombre de paramètres entraînables. Il faut deux contrôles : une tête unique suivie du même MLP, et K têtes non ancrées (le vrai « w/o Proto Pool »).
3. **L'avantage des prototypes vient surtout d'un effondrement moindre vers les classes rares** (F1 neutral 30,8 contre 17,1), pas d'un meilleur score sur les classes rares elles-mêmes.
4. **Q1 :** Qwen-0.5B fait mieux que Gemma-270M sur toutes les variantes (+4 à +6 pp de mF1). Le classement des variantes est le même pour les deux modèles.
5. **La variance est sous-estimée.** Le sous-ensemble étant fixe, l'écart entre graines ne reflète que l'initialisation et l'ordre des lots. L'IC bootstrap de chaque run (±5 à 6 pp de mF1) est plus large que tous les écarts entre graines.

## Écarts de protocole et réserves

- Logreg (lbfgs) est déterministe : son écart-type nul ne mesure pas sa stabilité.
- La troncature à droite coupe l'énoncé cible (0,1 % des exemples à k=3). Ce n'est pas corrigé ici ; c'est corrigé en option pour MELD complet.
- Il n'y a ni dev ni early stopping : 3 époques fixes, comme dans le notebook.
- Dans le tableau 7 de l'article, l'ablation compare une meilleure graine à une graine unique (voir `analysis/official_code_audit.md`). Ici, la comparaison se fait graine par graine.
