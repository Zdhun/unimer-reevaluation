# Niveau A (backbone gelé) — synthèse automatique

203 runs. mF1 = macro-F1 sur les classes présentes dans le jeu (EmoryNLP : 5 classes), en %, moyenne ± écart-type sur les graines.


## akace

|                             | multihead   | prototype   |
|:----------------------------|:------------|:------------|
| ('gemma-3-1b-it', 'ce')     | 15.2 ± 0.7  | 14.7 ± 0.5  |
| ('gemma-3-1b-it', 'unimer') | 13.7 ± 0.6  | 13.7 ± 1.3  |

## emorynlp

|                             | multihead   | prototype   |
|:----------------------------|:------------|:------------|
| ('gemma-3-1b-it', 'ce')     | 41.3 ± 1.4  | 39.5 ± 1.1  |
| ('gemma-3-1b-it', 'unimer') | 42.4 ± 1.7  | 41.2 ± 0.7  |

## m3ed

|                             | multihead   | prototype   |
|:----------------------------|:------------|:------------|
| ('gemma-3-1b-it', 'ce')     | 26.3 ± 0.3  | 25.7 ± 0.4  |
| ('gemma-3-1b-it', 'unimer') | 27.1 ± 1.7  | 26.7 ± 1.1  |

## meld

|                                     | mean       | meanmlp    | multihead   | prototype   | single     |
|:------------------------------------|:-----------|:-----------|:------------|:------------|:-----------|
| ('Qwen2.5-0.5B-Instruct', 'ce')     | 26.0 ± 0.3 | nan        | 38.6 ± 1.5  | 38.8 ± 0.5  | nan        |
| ('Qwen2.5-0.5B-Instruct', 'unimer') | 23.2 ± 0.4 | nan        | 39.1 ± 1.6  | 38.1 ± 0.5  | nan        |
| ('Qwen2.5-1.5B-Instruct', 'ce')     | 26.9 ± 0.8 | nan        | 40.9 ± 1.2  | 40.0 ± 0.6  | nan        |
| ('Qwen2.5-1.5B-Instruct', 'unimer') | 25.3 ± 0.4 | nan        | 42.1 ± 0.8  | 40.6 ± 1.0  | nan        |
| ('gemma-3-1b-it', 'ce')             | 25.6 ± 0.8 | nan        | 42.7 ± 1.0  | 40.6 ± 2.0  | 41.6 ± 1.1 |
| ('gemma-3-1b-it', 'la')             | nan        | nan        | 43.1 ± 0.8  | 40.8 ± 1.0  | nan        |
| ('gemma-3-1b-it', 'unimer')         | 23.2 ± 0.7 | nan        | 41.8 ± 1.3  | 39.9 ± 1.5  | 39.3 ± 0.2 |
| ('gemma-3-1b-it', 'wce')            | nan        | nan        | nan         | 39.6 ± 1.0  | nan        |
| ('gemma-3-270m-it', 'ce')           | 23.5 ± 0.6 | 21.9 ± 1.2 | 38.9 ± 0.7  | 37.6 ± 0.4  | 38.9 ± 0.9 |
| ('gemma-3-270m-it', 'unimer')       | 22.0 ± 0.7 | 21.9 ± 1.0 | 38.0 ± 1.1  | 36.0 ± 1.1  | 36.4 ± 1.0 |
| ('xlm-roberta-large', 'ce')         | 27.0 ± 0.2 | nan        | 38.6 ± 1.9  | 35.3 ± 0.9  | nan        |
| ('xlm-roberta-large', 'unimer')     | 26.6 ± 0.8 | nan        | 37.2 ± 1.1  | 35.4 ± 1.2  | nan        |

## Écarts appariés entre poolings (pp de mF1)

| model                 | dataset   | loss   |   delta |    sd |   n_seeds |   wins |   p_wilcoxon | comparison            |
|:----------------------|:----------|:-------|--------:|------:|----------:|-------:|-------------:|:----------------------|
| Qwen2.5-0.5B-Instruct | meld      | ce     |   0.231 | 1.188 |         3 |      1 |        1     | prototype − multihead |
| Qwen2.5-0.5B-Instruct | meld      | unimer |  -1.069 | 1.855 |         3 |      1 |        0.5   | prototype − multihead |
| Qwen2.5-1.5B-Instruct | meld      | ce     |  -0.906 | 1.767 |         3 |      1 |        0.75  | prototype − multihead |
| Qwen2.5-1.5B-Instruct | meld      | unimer |  -1.462 | 0.344 |         3 |      0 |        0.25  | prototype − multihead |
| gemma-3-1b-it         | akace     | ce     |  -0.527 | 0.951 |         3 |      1 |        0.5   | prototype − multihead |
| gemma-3-1b-it         | akace     | unimer |  -0.053 | 0.872 |         3 |      2 |        1     | prototype − multihead |
| gemma-3-1b-it         | emorynlp  | ce     |  -1.831 | 2.469 |         3 |      1 |        0.5   | prototype − multihead |
| gemma-3-1b-it         | emorynlp  | unimer |  -1.137 | 2.332 |         3 |      1 |        0.75  | prototype − multihead |
| gemma-3-1b-it         | m3ed      | ce     |  -0.641 | 0.351 |         3 |      0 |        0.25  | prototype − multihead |
| gemma-3-1b-it         | m3ed      | unimer |  -0.386 | 2.678 |         3 |      1 |        0.75  | prototype − multihead |
| gemma-3-1b-it         | meld      | ce     |  -2.081 | 2.843 |         3 |      0 |        0.25  | prototype − multihead |
| gemma-3-1b-it         | meld      | la     |  -2.29  | 0.371 |         3 |      0 |        0.25  | prototype − multihead |
| gemma-3-1b-it         | meld      | unimer |  -1.908 | 0.888 |         3 |      0 |        0.25  | prototype − multihead |
| gemma-3-270m-it       | meld      | ce     |  -1.687 | 0.55  |         3 |      0 |        0.25  | prototype − multihead |
| gemma-3-270m-it       | meld      | unimer |  -1.961 | 1.286 |         5 |      0 |        0.062 | prototype − multihead |
| xlm-roberta-large     | meld      | ce     |  -3.266 | 1.712 |         3 |      0 |        0.25  | prototype − multihead |
| xlm-roberta-large     | meld      | unimer |  -1.794 | 0.106 |         3 |      0 |        0.25  | prototype − multihead |
| Qwen2.5-0.5B-Instruct | meld      | ce     |  12.796 | 0.839 |         3 |      3 |        0.25  | prototype − mean      |
| Qwen2.5-0.5B-Instruct | meld      | unimer |  14.879 | 0.616 |         3 |      3 |        0.25  | prototype − mean      |
| Qwen2.5-1.5B-Instruct | meld      | ce     |  13.074 | 0.268 |         3 |      3 |        0.25  | prototype − mean      |
| Qwen2.5-1.5B-Instruct | meld      | unimer |  15.38  | 0.675 |         3 |      3 |        0.25  | prototype − mean      |
| gemma-3-1b-it         | meld      | ce     |  14.931 | 2.757 |         3 |      3 |        0.25  | prototype − mean      |
| gemma-3-1b-it         | meld      | unimer |  16.709 | 1.848 |         3 |      3 |        0.25  | prototype − mean      |
| gemma-3-270m-it       | meld      | ce     |  13.739 | 0.755 |         3 |      3 |        0.25  | prototype − mean      |
| gemma-3-270m-it       | meld      | unimer |  14.019 | 1.216 |         5 |      5 |        0.062 | prototype − mean      |
| xlm-roberta-large     | meld      | ce     |   8.311 | 0.838 |         3 |      3 |        0.25  | prototype − mean      |
| xlm-roberta-large     | meld      | unimer |   8.802 | 1.863 |         3 |      3 |        0.25  | prototype − mean      |
| gemma-3-1b-it         | meld      | ce     |  -1.033 | 1.004 |         3 |      0 |        0.25  | prototype − single    |
| gemma-3-1b-it         | meld      | unimer |   0.587 | 1.363 |         3 |      1 |        1     | prototype − single    |
| gemma-3-270m-it       | meld      | ce     |  -1.465 | 0.967 |         3 |      0 |        0.25  | prototype − single    |
| gemma-3-270m-it       | meld      | unimer |  -0.384 | 1.523 |         5 |      2 |        0.812 | prototype − single    |
| Qwen2.5-0.5B-Instruct | meld      | ce     |  12.564 | 1.678 |         3 |      3 |        0.25  | multihead − mean      |
| Qwen2.5-0.5B-Instruct | meld      | unimer |  15.948 | 2.043 |         3 |      3 |        0.25  | multihead − mean      |
| Qwen2.5-1.5B-Instruct | meld      | ce     |  13.98  | 1.972 |         3 |      3 |        0.25  | multihead − mean      |
| Qwen2.5-1.5B-Instruct | meld      | unimer |  16.842 | 0.449 |         3 |      3 |        0.25  | multihead − mean      |
| gemma-3-1b-it         | meld      | ce     |  17.012 | 0.184 |         3 |      3 |        0.25  | multihead − mean      |
| gemma-3-1b-it         | meld      | unimer |  18.617 | 1.865 |         3 |      3 |        0.25  | multihead − mean      |
| gemma-3-270m-it       | meld      | ce     |  15.405 | 0.638 |         5 |      5 |        0.062 | multihead − mean      |
| gemma-3-270m-it       | meld      | unimer |  15.98  | 1.522 |         5 |      5 |        0.062 | multihead − mean      |
| xlm-roberta-large     | meld      | ce     |  11.577 | 1.996 |         3 |      3 |        0.25  | multihead − mean      |
| xlm-roberta-large     | meld      | unimer |  10.596 | 1.793 |         3 |      3 |        0.25  | multihead − mean      |

## Perte UniMER contre alternatives (pp de mF1)

| dataset   | model                 | pool      | comparison   |   delta |   wins_unimer |   n |
|:----------|:----------------------|:----------|:-------------|--------:|--------------:|----:|
| akace     | gemma-3-1b-it         | multihead | unimer − ce  |   -1.52 |             0 |   3 |
| akace     | gemma-3-1b-it         | prototype | unimer − ce  |   -1.04 |             1 |   3 |
| emorynlp  | gemma-3-1b-it         | multihead | unimer − ce  |    1.02 |             2 |   3 |
| emorynlp  | gemma-3-1b-it         | prototype | unimer − ce  |    1.71 |             3 |   3 |
| m3ed      | gemma-3-1b-it         | multihead | unimer − ce  |    0.8  |             2 |   3 |
| m3ed      | gemma-3-1b-it         | prototype | unimer − ce  |    1.06 |             3 |   3 |
| meld      | Qwen2.5-0.5B-Instruct | mean      | unimer − ce  |   -2.83 |             0 |   3 |
| meld      | Qwen2.5-0.5B-Instruct | multihead | unimer − ce  |    0.55 |             2 |   3 |
| meld      | Qwen2.5-0.5B-Instruct | prototype | unimer − ce  |   -0.75 |             0 |   3 |
| meld      | Qwen2.5-1.5B-Instruct | mean      | unimer − ce  |   -1.62 |             0 |   3 |
| meld      | Qwen2.5-1.5B-Instruct | multihead | unimer − ce  |    1.25 |             3 |   3 |
| meld      | Qwen2.5-1.5B-Instruct | prototype | unimer − ce  |    0.69 |             2 |   3 |
| meld      | gemma-3-1b-it         | mean      | unimer − ce  |   -2.46 |             0 |   3 |
| meld      | gemma-3-1b-it         | multihead | unimer − ce  |   -0.85 |             1 |   3 |
| meld      | gemma-3-1b-it         | multihead | unimer − la  |   -1.25 |             0 |   3 |
| meld      | gemma-3-1b-it         | prototype | unimer − ce  |   -0.68 |             2 |   3 |
| meld      | gemma-3-1b-it         | prototype | unimer − la  |   -0.87 |             1 |   3 |
| meld      | gemma-3-1b-it         | prototype | unimer − wce |    0.29 |             2 |   3 |
| meld      | gemma-3-1b-it         | single    | unimer − ce  |   -2.3  |             0 |   3 |
| meld      | gemma-3-270m-it       | mean      | unimer − ce  |   -1.52 |             0 |   5 |
| meld      | gemma-3-270m-it       | meanmlp   | unimer − ce  |   -0    |             3 |   5 |
| meld      | gemma-3-270m-it       | multihead | unimer − ce  |   -0.95 |             1 |   5 |
| meld      | gemma-3-270m-it       | prototype | unimer − ce  |   -1.86 |             0 |   3 |
| meld      | gemma-3-270m-it       | single    | unimer − ce  |   -2.49 |             0 |   5 |
| meld      | xlm-roberta-large     | mean      | unimer − ce  |   -0.4  |             1 |   3 |
| meld      | xlm-roberta-large     | multihead | unimer − ce  |   -1.38 |             0 |   3 |
| meld      | xlm-roberta-large     | prototype | unimer − ce  |    0.09 |             2 |   3 |

## Q3 a posteriori : mF1 de test par groupe (modèles entraînés sur tout le train)

|                                                                            | child      | female     | male       | mid        | old        | young      |
|:---------------------------------------------------------------------------|:-----------|:-----------|:-----------|:-----------|:-----------|:-----------|
| ('m3ed', 'speaker_age', 'gemma-3-1b-it', 'multihead', 'ce')                | 20.2 ± 3.4 | nan        | nan        | 26.2 ± 0.6 | 26.5 ± 0.8 | 26.7 ± 0.8 |
| ('m3ed', 'speaker_age', 'gemma-3-1b-it', 'multihead', 'unimer')            | 24.0 ± 2.1 | nan        | nan        | 26.0 ± 1.9 | 24.2 ± 3.9 | 28.0 ± 1.9 |
| ('m3ed', 'speaker_age', 'gemma-3-1b-it', 'prototype', 'ce')                | 17.7 ± 3.7 | nan        | nan        | 25.9 ± 0.8 | 21.5 ± 2.5 | 25.9 ± 1.0 |
| ('m3ed', 'speaker_age', 'gemma-3-1b-it', 'prototype', 'unimer')            | 20.4 ± 4.5 | nan        | nan        | 27.7 ± 0.1 | 21.2 ± 5.4 | 26.5 ± 1.2 |
| ('m3ed', 'speaker_gender', 'gemma-3-1b-it', 'multihead', 'ce')             | nan        | 25.8 ± 0.1 | 26.6 ± 0.6 | nan        | nan        | nan        |
| ('m3ed', 'speaker_gender', 'gemma-3-1b-it', 'multihead', 'unimer')         | nan        | 26.7 ± 1.9 | 27.3 ± 1.5 | nan        | nan        | nan        |
| ('m3ed', 'speaker_gender', 'gemma-3-1b-it', 'prototype', 'ce')             | nan        | 26.0 ± 0.5 | 24.7 ± 0.6 | nan        | nan        | nan        |
| ('m3ed', 'speaker_gender', 'gemma-3-1b-it', 'prototype', 'unimer')         | nan        | 26.6 ± 1.3 | 26.7 ± 0.9 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'Qwen2.5-0.5B-Instruct', 'mean', 'ce')          | nan        | 28.8 ± 0.6 | 22.0 ± 0.2 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'Qwen2.5-0.5B-Instruct', 'mean', 'unimer')      | nan        | 25.8 ± 0.7 | 20.1 ± 0.7 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'Qwen2.5-0.5B-Instruct', 'multihead', 'ce')     | nan        | 40.1 ± 1.1 | 37.3 ± 2.1 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'Qwen2.5-0.5B-Instruct', 'multihead', 'unimer') | nan        | 40.8 ± 1.0 | 37.9 ± 2.0 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'Qwen2.5-0.5B-Instruct', 'prototype', 'ce')     | nan        | 40.5 ± 1.5 | 37.2 ± 1.0 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'Qwen2.5-0.5B-Instruct', 'prototype', 'unimer') | nan        | 39.6 ± 0.8 | 36.8 ± 1.3 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'Qwen2.5-1.5B-Instruct', 'mean', 'ce')          | nan        | 28.2 ± 0.3 | 24.6 ± 1.4 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'Qwen2.5-1.5B-Instruct', 'mean', 'unimer')      | nan        | 27.3 ± 0.5 | 22.7 ± 0.2 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'Qwen2.5-1.5B-Instruct', 'multihead', 'ce')     | nan        | 43.3 ± 1.0 | 38.2 ± 1.6 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'Qwen2.5-1.5B-Instruct', 'multihead', 'unimer') | nan        | 43.7 ± 0.4 | 40.5 ± 1.4 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'Qwen2.5-1.5B-Instruct', 'prototype', 'ce')     | nan        | 41.7 ± 1.2 | 38.1 ± 0.3 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'Qwen2.5-1.5B-Instruct', 'prototype', 'unimer') | nan        | 41.9 ± 1.1 | 39.2 ± 1.4 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'gemma-3-1b-it', 'mean', 'ce')                  | nan        | 28.6 ± 0.3 | 21.6 ± 1.5 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'gemma-3-1b-it', 'mean', 'unimer')              | nan        | 25.3 ± 1.1 | 20.5 ± 0.6 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'gemma-3-1b-it', 'multihead', 'ce')             | nan        | 43.6 ± 0.6 | 41.1 ± 1.0 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'gemma-3-1b-it', 'multihead', 'la')             | nan        | 43.9 ± 1.4 | 41.9 ± 0.3 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'gemma-3-1b-it', 'multihead', 'unimer')         | nan        | 43.5 ± 1.8 | 40.2 ± 1.8 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'gemma-3-1b-it', 'prototype', 'ce')             | nan        | 41.2 ± 3.3 | 39.2 ± 1.7 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'gemma-3-1b-it', 'prototype', 'la')             | nan        | 41.7 ± 1.9 | 39.7 ± 1.2 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'gemma-3-1b-it', 'prototype', 'unimer')         | nan        | 42.2 ± 1.7 | 37.4 ± 1.5 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'gemma-3-1b-it', 'prototype', 'wce')            | nan        | 41.3 ± 1.0 | 37.9 ± 1.0 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'gemma-3-1b-it', 'single', 'ce')                | nan        | 42.7 ± 1.6 | 40.1 ± 1.2 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'gemma-3-1b-it', 'single', 'unimer')            | nan        | 40.7 ± 0.1 | 37.9 ± 0.1 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'gemma-3-270m-it', 'mean', 'ce')                | nan        | 25.4 ± 0.6 | 20.6 ± 0.8 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'gemma-3-270m-it', 'mean', 'unimer')            | nan        | 24.2 ± 0.9 | 19.2 ± 0.7 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'gemma-3-270m-it', 'meanmlp', 'ce')             | nan        | 22.6 ± 2.2 | 20.9 ± 0.7 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'gemma-3-270m-it', 'meanmlp', 'unimer')         | nan        | 24.8 ± 1.0 | 18.8 ± 1.1 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'gemma-3-270m-it', 'multihead', 'ce')           | nan        | 39.4 ± 1.0 | 38.3 ± 1.0 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'gemma-3-270m-it', 'multihead', 'unimer')       | nan        | 39.6 ± 1.1 | 36.5 ± 1.2 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'gemma-3-270m-it', 'prototype', 'ce')           | nan        | 38.1 ± 0.4 | 36.7 ± 0.5 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'gemma-3-270m-it', 'prototype', 'unimer')       | nan        | 37.5 ± 1.0 | 34.7 ± 1.3 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'gemma-3-270m-it', 'single', 'ce')              | nan        | 39.9 ± 1.4 | 37.8 ± 1.2 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'gemma-3-270m-it', 'single', 'unimer')          | nan        | 38.1 ± 1.5 | 34.7 ± 1.0 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'xlm-roberta-large', 'mean', 'ce')              | nan        | 28.0 ± 0.4 | 25.4 ± 0.8 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'xlm-roberta-large', 'mean', 'unimer')          | nan        | 28.2 ± 0.8 | 24.7 ± 0.8 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'xlm-roberta-large', 'multihead', 'ce')         | nan        | 40.0 ± 1.9 | 36.9 ± 2.0 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'xlm-roberta-large', 'multihead', 'unimer')     | nan        | 38.5 ± 1.5 | 36.3 ± 1.3 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'xlm-roberta-large', 'prototype', 'ce')         | nan        | 36.7 ± 0.6 | 33.4 ± 1.2 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'xlm-roberta-large', 'prototype', 'unimer')     | nan        | 36.4 ± 1.3 | 34.2 ± 1.0 | nan        | nan        | nan        |

## Q3 : entraînement par groupe (effectif égal) × groupe de test

|                                                                                         | child      | female     | male       | mid        | old        | young      |
|:----------------------------------------------------------------------------------------|:-----------|:-----------|:-----------|:-----------|:-----------|:-----------|
| ('m3ed', 'speaker_age', 'gemma-3-1b-it', 'prototype', 'ce', 'speaker_age-mid')          | 19.2 ± 1.9 | nan        | nan        | 23.9 ± 1.0 | 22.2 ± 4.9 | 23.3 ± 1.6 |
| ('m3ed', 'speaker_age', 'gemma-3-1b-it', 'prototype', 'ce', 'speaker_age-young')        | 18.8 ± 2.2 | nan        | nan        | 23.0 ± 1.4 | 19.4 ± 4.6 | 23.2 ± 1.9 |
| ('m3ed', 'speaker_gender', 'gemma-3-1b-it', 'prototype', 'ce', 'all')                   | nan        | 24.7 ± 1.1 | 24.8 ± 1.3 | nan        | nan        | nan        |
| ('m3ed', 'speaker_gender', 'gemma-3-1b-it', 'prototype', 'ce', 'speaker_gender-female') | nan        | 23.0 ± 0.5 | 24.9 ± 0.4 | nan        | nan        | nan        |
| ('m3ed', 'speaker_gender', 'gemma-3-1b-it', 'prototype', 'ce', 'speaker_gender-male')   | nan        | 22.2 ± 0.5 | 23.7 ± 2.0 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'gemma-3-1b-it', 'prototype', 'ce', 'all')                   | nan        | 37.9 ± 1.2 | 35.5 ± 1.0 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'gemma-3-1b-it', 'prototype', 'ce', 'speaker_gender-female') | nan        | 40.1 ± 1.1 | 36.1 ± 1.1 | nan        | nan        | nan        |
| ('meld', 'speaker_gender', 'gemma-3-1b-it', 'prototype', 'ce', 'speaker_gender-male')   | nan        | 37.3 ± 3.2 | 34.6 ± 0.7 | nan        | nan        | nan        |
