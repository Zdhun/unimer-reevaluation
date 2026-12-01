Backbone : `Qwen/Qwen2.5-0.5B-Instruct` | test n=200

### Classifieur « toujours neutral »

acc=48.5 | wF1=31.7 | mF1=9.3

### Moyenne ± écart-type sur les graines (%)

| Variante | n graines | Acc | wF1 | mF1 | neutral | joy | surprise | anger | sadness | disgust | fear | diversité têtes (L1) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 5 | 45.5 ± 0.0 | 43.7 ± 0.0 | 23.9 ± 0.0 | 63.2 ± 0.0 | 30.2 ± 0.0 | 26.7 ± 0.0 | 27.5 ± 0.0 | 20.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | – |
| mean | 5 | 16.7 ± 3.8 | 20.8 ± 4.4 | 13.7 ± 3.1 | 26.2 ± 6.3 | 19.9 ± 8.5 | 18.0 ± 6.8 | 15.1 ± 9.2 | 11.8 ± 6.2 | 4.2 ± 4.0 | 0.6 ± 1.3 | – |
| single | 5 | 15.8 ± 2.1 | 18.7 ± 2.5 | 14.2 ± 1.9 | 20.5 ± 6.2 | 25.9 ± 8.5 | 24.0 ± 5.5 | 10.3 ± 3.8 | 11.2 ± 11.0 | 5.2 ± 5.1 | 2.4 ± 3.7 | – |
| prototype | 5 | 29.1 ± 2.2 | 33.9 ± 2.7 | 24.6 ± 1.8 | 37.8 ± 3.4 | 37.8 ± 7.1 | 32.8 ± 4.9 | 29.2 ± 2.9 | 24.3 ± 6.0 | 6.5 ± 0.9 | 3.4 ± 3.1 | 0.156 |

### Prototype vs une tête : par graine (mF1, test de permutation apparié, IC bootstrap 95 %)

| Graine | mF1 proto | IC95 proto | mF1 single | IC95 single | Δ (pp) | p |
|---|---|---|---|---|---|---|
| 42 | 22.2 | [16.5, 27.8] | 14.9 | [10.2, 19.6] | +7.2 | 0.029 |
| 123 | 24.9 | [18.9, 30.1] | 16.0 | [10.9, 20.9] | +8.9 | 0.023 |
| 456 | 23.4 | [17.1, 28.4] | 15.5 | [10.7, 20.1] | +7.9 | 0.022 |
| 789 | 25.9 | [19.6, 31.7] | 13.3 | [8.8, 17.6] | +12.5 | 0.001 |
| 2024 | 26.4 | [20.4, 31.8] | 11.3 | [7.3, 15.4] | +15.1 | 0.001 |

Δ moyen = +10.34 pp (écart-type 3.38) ; Wilcoxon sur les graines : p = 0.062

Meilleure variante (mF1 moyenne) : **prototype** ; matrice de confusion (graine 2024) : `figs/confusion_prototype_s2024.png`

Confusion agrégée (toutes graines, lignes = vraie classe, en % de la ligne) :

| vrai \ prédit | neutral | joy | surprise | anger | sadness | disgust | fear |
|---|---|---|---|---|---|---|---|
| neutral | 26 | 14 | 12 | 8 | 9 | 11 | 20 |
| joy | 18 | 41 | 9 | 4 | 8 | 10 | 11 |
| surprise | 6 | 5 | 35 | 14 | 11 | 20 | 9 |
| anger | 10 | 6 | 11 | 26 | 12 | 24 | 11 |
| sadness | 5 | 10 | 10 | 11 | 27 | 13 | 24 |
| disgust | 0 | 0 | 0 | 0 | 50 | 50 | 0 |
| fear | 0 | 0 | 0 | 50 | 20 | 0 | 30 |