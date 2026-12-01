Backbone : `google/gemma-3-270m-it` | test n=200

### Classifieur « toujours neutral »

acc=48.5 | wF1=31.7 | mF1=9.3

### Moyenne ± écart-type sur les graines (%)

| Variante | n graines | Acc | wF1 | mF1 | neutral | joy | surprise | anger | sadness | disgust | fear | diversité têtes (L1) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 5 | 39.5 ± 0.0 | 38.6 ± 0.0 | 23.5 ± 0.0 | 59.6 ± 0.0 | 30.5 ± 0.0 | 12.8 ± 0.0 | 16.3 ± 0.0 | 16.7 ± 0.0 | 28.6 ± 0.0 | 0.0 ± 0.0 | – |
| mean | 5 | 11.1 ± 2.4 | 13.8 ± 3.3 | 10.1 ± 2.8 | 14.9 ± 6.2 | 17.4 ± 18.1 | 9.5 ± 4.4 | 15.9 ± 6.8 | 8.2 ± 8.7 | 2.5 ± 2.4 | 2.3 ± 2.3 | – |
| single | 5 | 12.0 ± 3.0 | 14.9 ± 3.4 | 11.0 ± 1.9 | 17.1 ± 5.6 | 16.5 ± 7.3 | 16.6 ± 9.5 | 9.5 ± 1.5 | 11.4 ± 7.6 | 2.9 ± 2.6 | 2.8 ± 1.6 | – |
| prototype | 5 | 21.3 ± 3.2 | 26.8 ± 3.8 | 18.8 ± 2.0 | 30.8 ± 5.3 | 36.1 ± 5.3 | 28.3 ± 5.3 | 17.9 ± 9.3 | 12.9 ± 2.2 | 5.4 ± 1.3 | 0.0 ± 0.0 | 0.130 |

### Prototype vs une tête : par graine (mF1, test de permutation apparié, IC bootstrap 95 %)

| Graine | mF1 proto | IC95 proto | mF1 single | IC95 single | Δ (pp) | p |
|---|---|---|---|---|---|---|
| 42 | 20.5 | [15.1, 25.4] | 10.6 | [6.0, 14.7] | +9.9 | 0.001 |
| 123 | 18.1 | [13.2, 22.5] | 14.0 | [9.4, 18.8] | +4.2 | 0.183 |
| 456 | 17.3 | [12.2, 21.7] | 8.9 | [4.8, 13.4] | +8.4 | 0.009 |
| 789 | 21.3 | [15.6, 25.8] | 10.0 | [5.8, 14.4] | +11.3 | 0.000 |
| 2024 | 16.7 | [11.7, 21.0] | 11.3 | [7.1, 15.9] | +5.4 | 0.116 |

Δ moyen = +7.83 pp (écart-type 2.98) ; Wilcoxon sur les graines : p = 0.062

Meilleure variante (mF1 moyenne) : **prototype** ; matrice de confusion (graine 789) : `figs/confusion_prototype_s789.png`

Confusion agrégée (toutes graines, lignes = vraie classe, en % de la ligne) :

| vrai \ prédit | neutral | joy | surprise | anger | sadness | disgust | fear |
|---|---|---|---|---|---|---|---|
| neutral | 19 | 11 | 8 | 8 | 10 | 17 | 27 |
| joy | 7 | 37 | 14 | 0 | 6 | 19 | 18 |
| surprise | 3 | 6 | 28 | 15 | 8 | 15 | 24 |
| anger | 3 | 14 | 10 | 15 | 11 | 25 | 23 |
| sadness | 4 | 2 | 12 | 15 | 13 | 17 | 37 |
| disgust | 0 | 0 | 0 | 0 | 50 | 50 | 0 |
| fear | 0 | 0 | 0 | 70 | 30 | 0 | 0 |