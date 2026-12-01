# Statistiques des jeux normalisés

Généré par `scripts/data/build_processed.py` (ne pas éditer à la main). Schéma JSONL : `dataset, split, dialogue_id, utt_idx, speaker, text, label, label_orig, lang` + champs spécifiques.
Étiquettes Ekman-7 : neutral, joy, surprise, anger, sadness, disgust, fear. `label = null` = non mappable vers Ekman (à exclure ou traiter à part).

## meld

- Langue : EN — Licence : GPL-3.0
- Source : https://github.com/declare-lab/MELD

| Classe | Train | Dev | Test | Total | % | Article (train/dev/test) | Écart total |
|---|---|---|---|---|---|---|---|
| neutral | 4710 | 470 | 1256 | 6436 | 47.0 | 4710/470/1256 | +0 |
| joy | 1743 | 163 | 402 | 2308 | 16.8 | 1743/163/402 | +0 |
| surprise | 1205 | 150 | 281 | 1636 | 11.9 | 1205/150/281 | +0 |
| anger | 1109 | 153 | 345 | 1607 | 11.7 | 1109/153/345 | +0 |
| sadness | 683 | 111 | 208 | 1002 | 7.3 | 683/111/208 | +0 |
| disgust | 271 | 22 | 68 | 361 | 2.6 | 271/22/68 | +0 |
| fear | 268 | 40 | 50 | 358 | 2.6 | 268/40/50 | +0 |
| **Total** | 9989 | 1109 | 2610 | 13708 | | 9989/1109/2610 | |

Ratio de déséquilibre (max/min, classes Ekman présentes, tous splits) : **18.0:1** ; train seul : 17.6:1 ; dialogues/unités : 1432

## m3ed

- Langue : ZH — Licence : termes de diffusion d'origine (recherche)
- Source : https://github.com/aim3-ruc/RUCM3ED

| Classe | Train | Dev | Test | Total | % |
|---|---|---|---|---|---|
| neutral | 7130 | 1043 | 1855 | 10028 | 41.0 |
| joy | 1626 | 303 | 358 | 2287 | 9.4 |
| surprise | 696 | 120 | 235 | 1051 | 4.3 |
| anger | 3816 | 682 | 736 | 5234 | 21.4 |
| sadness | 2734 | 489 | 734 | 3957 | 16.2 |
| disgust | 1145 | 134 | 218 | 1497 | 6.1 |
| fear | 280 | 50 | 65 | 395 | 1.6 |
| **Total** | 17427 | 2821 | 4201 | 24449 | |

Ratio de déséquilibre (max/min, classes Ekman présentes, tous splits) : **25.4:1** ; train seul : 25.5:1 ; dialogues/unités : 990

- Découpage **officiel** (par série, `splitInfo/movie_list_{train,val,test}.txt`).
- Étiquette = `final_main_emo` ; `label_multi` = `final_mul_emo`. Métadonnées locuteur **âge (young/mid/old) et genre** disponibles (`SpeakerInfo`) — contrairement à ce qu'affirme la section Limitations de l'article.

## m3ed_chrono

- Langue : ZH — Licence : idem M3ED
- Source : https://github.com/aim3-ruc/RUCM3ED

| Classe | Train | Dev | Test | Total | % | Article (train/dev/test) | Écart total |
|---|---|---|---|---|---|---|---|
| neutral | 7297 | 1403 | 1328 | 10028 | 41.0 | 6821/1462/1463 | +282 |
| joy | 1524 | 376 | 387 | 2287 | 9.4 | 2199/471/472 | -855 |
| surprise | 768 | 143 | 140 | 1051 | 4.3 | 1542/331/331 | -1153 |
| anger | 3444 | 811 | 979 | 5234 | 21.4 | 2576/552/553 | +1553 |
| sadness | 2751 | 627 | 579 | 3957 | 16.2 | 2028/435/435 | +1059 |
| disgust | 1038 | 268 | 191 | 1497 | 6.1 | 1299/278/279 | -359 |
| fear | 292 | 39 | 64 | 395 | 1.6 | 649/138/135 | -527 |
| **Total** | 17114 | 3667 | 3668 | 24449 | | 17114/3667/3668 | |

Ratio de déséquilibre (max/min, classes Ekman présentes, tous splits) : **25.4:1** ; train seul : 25.0:1 ; dialogues/unités : 990

- Reconstruction du découpage « chronologique 70/15/15 » de l'article : coupure au niveau de l'énoncé, ordre du fichier `annotation.json` (séries) puis tri naturel dialogue/énoncé, floor(0,70N)/floor(0,15N)/reste. Les **totaux** 17114/3667/3668 sont retrouvés exactement, **pas les effectifs par classe**.
- Un dialogue est coupé à une frontière de split : oui (fuite de contexte possible).

## akace

- Langue : Akan (Twi) — Licence : licence AkaCE : non commerciale, **redistribution interdite** (même transformée)
- Source : https://github.com/sasudavid/AkaCE

| Classe | Train | Dev | Test | Total | % | Article (train/dev/test) | Écart total |
|---|---|---|---|---|---|---|---|
| neutral | 2241 | 515 | 225 | 2981 | 48.5 | 1945/452/411 | +173 |
| joy | 466 | 73 | 29 | 568 | 9.2 | 390/73/68 | +37 |
| surprise | 240 | 95 | 55 | 390 | 6.3 | 210/95/26 | +59 |
| anger | 715 | 113 | 275 | 1103 | 17.9 | 614/113/177 | +199 |
| sadness | 649 | 58 | 103 | 810 | 13.2 | 570/58/128 | +54 |
| disgust | 69 | 66 | 27 | 162 | 2.6 | 86/15/11 | +50 |
| fear | 105 | 15 | 14 | 134 | 2.2 | 93/15/16 | +10 |
| **Total** | 4485 | 935 | 728 | 6148 | | 3908/821/837 | |

Ratio de déséquilibre (max/min, classes Ekman présentes, tous splits) : **22.2:1** ; train seul : 32.5:1 ; dialogues/unités : 384

- Fichier `Akan Speech Emotion Dataset cleaned.csv` : 6162 lignes ; colonne `split` utilisée (valeurs : {'train': 4498, 'val': 935, 'test': 729}) ; découpage alternatif `split1` (valeurs : {'train': 4305, 'test': 944, 'val': 913}) conservé dans le champ `split1`. Le dev de l'article coïncide avec `split`=val pour Anger 113, Sadness 58, Joy 73, Surprise 95, Fear 15, mais pas pour Neutral/Disgust ; son test Disgust=11 coïncide avec `split1` : le découpage exact de l'article n'est pas reconstructible depuis le CSV public.
- Lignes écartées (split ou émotion invalide, texte vide) : 14 — détail : {"('train', 'nan', True)": 6, "('train', 'Anger', False)": 5, "('train', 'Frustration', True)": 1, "('train', 'Confusion', True)": 1, "('test', 'nan', True)": 1}
- Étiquettes brutes : {'Neutral': 2981, 'Anger': 1108, 'Sadness': 810, 'Joy': 568, 'Surprise': 390, 'Disgust': 162, 'Fear': 134, nan: 7, 'Frustration': 1, 'Confusion': 1}
- `speaker_gender` déduit du champ `Speaker` (ex. « Speaker one man »).
- ⚠️ Licence : ne pas redistribuer `data/processed/akace/` (ni dans un dépôt public, ni en annexe).

## dailydialog

- Langue : EN — Licence : CC BY-NC-SA 4.0
- Source : http://yanran.li/dailydialog (copie Parquet : huggingface.co/datasets/li2017dailydialog/daily_dialog, refs/convert/parquet)

| Classe | Train | Dev | Test | Total | % |
|---|---|---|---|---|---|
| neutral | 72143 | 7108 | 6321 | 85572 | 83.1 |
| joy | 11182 | 684 | 1019 | 12885 | 12.5 |
| surprise | 1600 | 107 | 116 | 1823 | 1.8 |
| anger | 827 | 77 | 118 | 1022 | 1.0 |
| sadness | 969 | 79 | 102 | 1150 | 1.1 |
| disgust | 303 | 3 | 47 | 353 | 0.3 |
| fear | 146 | 11 | 17 | 174 | 0.2 |
| **Total** | 87170 | 8069 | 7740 | 102979 | |

Ratio de déséquilibre (max/min, classes Ekman présentes, tous splits) : **491.8:1** ; train seul : 494.1:1 ; dialogues/unités : 13118

- Dialogues identiques présents dans deux splits (fuite connue de DailyDialog) : {"('train', 'dev')": 69, "('train', 'test')": 94, "('dev', 'test')": 4}.
- « no emotion » → neutral ; « happiness » → joy. Locuteurs A/B alternés (pas d'identité).

## emorynlp

- Langue : EN — Licence : Apache-2.0
- Source : https://github.com/emorynlp/emotion-detection

| Classe | Train | Dev | Test | Total | % |
|---|---|---|---|---|---|
| neutral | 3034 | 393 | 349 | 3776 | 30.0 |
| joy | 2184 | 289 | 282 | 2755 | 21.9 |
| anger | 1076 | 143 | 113 | 1332 | 10.6 |
| sadness | 671 | 75 | 98 | 844 | 6.7 |
| fear | 1285 | 178 | 182 | 1645 | 13.0 |
| *(null, non mappable)* | 1684 | 266 | 304 | 2254 | 17.9 |
| **Total** | 9934 | 1344 | 1328 | 12606 | |

Ratio de déséquilibre (max/min, classes Ekman présentes, tous splits) : **4.5:1** ; train seul : 4.5:1 ; dialogues/unités : 897

- Taxonomie Willcox à 7 classes : Joyful→joy, Mad→anger, Sad→sadness, Scared→fear, Neutral→neutral ; **Peaceful et Powerful → null** (pas d'équivalent Ekman) ; pas de surprise ni de dégoût.

## goemotions

- Langue : EN — Licence : CC BY 4.0
- Source : https://github.com/google-research/google-research/tree/master/goemotions

| Classe | Train | Dev | Test | Total | % |
|---|---|---|---|---|---|
| neutral | 12823 | 1592 | 1606 | 16021 | 29.5 |
| joy | 15216 | 1941 | 1863 | 19020 | 35.1 |
| surprise | 3858 | 459 | 488 | 4805 | 8.9 |
| anger | 4293 | 555 | 572 | 5420 | 10.0 |
| sadness | 2326 | 266 | 283 | 2875 | 5.3 |
| disgust | 498 | 61 | 76 | 635 | 1.2 |
| fear | 541 | 72 | 80 | 693 | 1.3 |
| *(null, non mappable)* | 3855 | 480 | 459 | 4794 | 8.8 |
| **Total** | 43410 | 5426 | 5427 | 54263 | |

Ratio de déséquilibre (max/min, classes Ekman présentes, tous splits) : **30.0:1** ; train seul : 30.6:1 ; dialogues/unités : 54263

- Mapping Ekman officiel (`ekman_mapping.json`). Exemples multi-classes après mapping → `label=null` : {'train': 3855, 'dev': 480, 'test': 459}. Pas de dialogue (commentaires Reddit isolés).

## cremad

- Langue : EN (12 phrases fixes) — Licence : ODbL 1.0 / DbCL 1.0
- Source : https://github.com/CheyneyComputerScience/CREMA-D

| Classe | Train | Dev | Test | Total | % |
|---|---|---|---|---|---|
| neutral | 752 | 168 | 167 | 1087 | 14.6 |
| joy | 879 | 196 | 196 | 1271 | 17.1 |
| anger | 879 | 196 | 196 | 1271 | 17.1 |
| sadness | 879 | 196 | 196 | 1271 | 17.1 |
| disgust | 879 | 196 | 196 | 1271 | 17.1 |
| fear | 879 | 196 | 196 | 1271 | 17.1 |
| **Total** | 5147 | 1148 | 1147 | 7442 | |

Ratio de déséquilibre (max/min, classes Ekman présentes, tous splits) : **1.2:1** ; train seul : 1.2:1 ; dialogues/unités : 7442

- **Métadonnées seulement** (pas de médias) : `text` = l'une des 12 phrases fixes, donc le texte ne porte pas l'émotion ; les médias (audio/vidéo, ~7,5 Go via git-lfs) restent à télécharger pour la piste « description multimodale ».
- Découpage **indépendant du locuteur** créé ici (aucun découpage officiel) : acteurs mélangés (graine 42), 70/15/15.
- Pas de surprise (6 classes). `perceived_{voice,face,av}` = vote majoritaire des annotateurs (null si égalité).
- Acteurs : 91 — Sexe : {'Male': 48, 'Female': 43} — Race : {'Caucasian': 61, 'African American': 22, 'Asian': 7, 'Unknown': 1} — Ethnicité : {'Not Hispanic': 81, 'Hispanic': 10} — Âge : 20–74 (médiane 33).

## IEMOCAP (non téléchargé)

- Licence requise : formulaire sur https://sail.usc.edu/iemocap/iemocap_release.htm (signature d'un accord, réponse de l'USC SAIL en général sous quelques jours à semaines, adresse institutionnelle exigée).
- Contenu utile : 10 acteurs (5 F / 5 H, 5 sessions), transcriptions, étiquettes catégorielles (dont excited/frustrated à fusionner ou exclure pour Ekman). Genre du locuteur déductible de l'identifiant (Ses0xF/M).

## Écarts avec le Tableau 2 de l'article

- **MELD** : effectifs identiques (voir colonne « Écart »).
- **M3ED** : les totaux (24 449 énoncés, 990 dialogues) concordent, mais la **répartition par classe ne correspond à aucune** des lectures testées des annotations officielles (`final_main_emo`, 1re étiquette de `final_mul_emo`, chaque annotateur). Avec `final_main_emo`, Fear = 395 (article : 922), Anger = 5 234 (article : 3 681), Surprise = 1 051 (article : 2 204) ; le ratio de déséquilibre réel est ≈ 25:1, pas 11:1. Cela fragilise l'argument « gains qui croissent avec le déséquilibre » (M3ED serait aussi déséquilibré qu'AkaCE). À vérifier dans le code officiel (agent E).
- **AkaCE** : voir la colonne « Écart » ; l'article annonce 5 566 énoncés après retrait de 596 invalides.
