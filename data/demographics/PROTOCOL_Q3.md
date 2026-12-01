# Protocole Q3 : les groupes démographiques jouent-ils un rôle dans le pipeline UniMER ?

Fichiers produits par l'agent C (scripts dans `scripts/demographics/`, à lancer avec `python -I`) :

| Fichier | Contenu |
|---|---|
| `meld_speaker_gender.csv` | 304 locuteurs : genre, source de l'annotation, effectifs par split et par émotion |
| `emotion_by_gender.csv` | distribution des émotions par genre, par split |
| `chi2_emotion_gender.csv` | χ² émotion × genre et personnage × émotion à l'intérieur de chaque genre |
| `emotion_by_main_character.csv`, `main_character_share_by_class.csv` | confusion genre = personnage |
| `test_group_sizes.csv`, `power_mf1.csv` | effectifs de test et puissance statistique |

## 1. Annotation du genre dans MELD (constat)

- **Règles :** `main6` (les 6 personnages principaux), `canon` (personnages récurrents dont le genre est sans ambiguïté dans la série), `role` (titre ou rôle explicitement genré : Mr., Mrs., Woman, Policeman…), `group` (locuteurs multiples), `unknown` (tout le reste : Director, Nurse, Dana…). « Mr. Bing » est classé `unknown`, car le personnage est présenté comme une femme trans.
- Il s'agit du genre **des personnages de fiction tel que la série le présente**. Aucune inférence d'âge ni d'origine ethnique.
- **Couverture : 96,7 % des 13 708 énoncés** (female 46,8 %, male 49,9 %, group 0,5 %, unknown 2,8 %). Les 6 personnages principaux représentent 83,3 % des énoncés.
- **Limite :** l'annotation `canon` repose sur la connaissance de la série. Il faut faire vérifier à la main par un second annotateur les ~100 locuteurs `canon` (1 562 énoncés) et calculer l'accord.

## 2. Constats statistiques (MELD, tous splits)

| Genre | n | neutral | joy | surprise | anger | sadness | disgust | fear |
|---|---|---|---|---|---|---|---|---|
| female | 6 417 | 43,5 % | 17,4 % | 13,0 % | 12,5 % | 8,5 % | 2,8 % | 2,5 % |
| male | 6 835 | 49,3 % | 16,4 % | 11,2 % | 11,3 % | 6,4 % | 2,5 % | 2,9 % |

- **Émotion × genre :** χ²(6) = 60,6, p = 3·10⁻¹¹, **V de Cramér = 0,068** (effet faible mais réel : les personnages masculins sont plus souvent étiquetés neutres, les personnages féminins plus souvent tristes ou surpris).
- **Confusion genre = personnage :** à l'intérieur d'un même genre, l'effet du personnage est **du même ordre** : V = 0,059 (personnages féminins) et 0,057 (masculins), p < 2·10⁻⁴. Un « effet du genre » observé sur MELD peut donc refléter l'écriture de 3 personnages par genre.
- **Dans le test,** le contraste est très marqué pour les classes rares : Chandler porte 26 % de la peur et 20,6 % du dégoût, Rachel 6 % de la peur seulement. Avec 22 à 35 exemples de peur ou de dégoût par genre, le F1 de ces classes par genre est très instable.

## 3. Puissance statistique (point bloquant pour ACL)

Simulation (`power_mf1.py`) : un classifieur ayant la matrice de confusion de l'article (Fig. 3), avec bootstrap des effectifs réels.

| Scénario | SE(mF1) | Écart minimal détectable (α = 0,05, puissance 80 %) |
|---|---|---|
| Test MELD, un genre (n ≈ 1 200–1 300) | 2,1 pp | – |
| **Écart female − male sur le test MELD** | 3,0 pp | **≈ 8,5 pp** |
| Groupes équilibrés, n = 1 000 par groupe | 2,4 pp | 9,4 pp |
| n = 2 000 par groupe | 1,6 pp | 6,5 pp |
| n = 5 000 par groupe | 1,0 pp | 4,1 pp |

**Conclusion : un écart de 3 pp de mF1 entre genres n'est pas détectable sur le test officiel de MELD.** Il faudrait environ 9 000 énoncés de test par groupe. Ce sont les classes rares qui dominent la variance de la mF1. Les parades, à appliquer toutes :
1. **Validation croisée sur tout MELD** (train, dev et test réunis, 13 252 énoncés genrés), avec plis groupés par dialogue. Chaque énoncé est prédit une fois hors entraînement, soit ~6 400 énoncés par genre et un MDE ≈ 3,5–4 pp.
2. Rapporter aussi des métriques à plus forte puissance : accuracy, wF1, et **TPR par classe pour les grosses classes** (neutral, joy, surprise, anger).
3. Pré-enregistrer l'hypothèse principale (une seule comparaison : l'écart de mF1 entre genres, avec et sans prototypes) pour éviter la correction pour comparaisons multiples sur 7 classes × 3 poolings.
4. Annoncer honnêtement le MDE dans l'article. Un « pas d'écart détecté » doit toujours être accompagné de l'IC.

## 4. Protocole expérimental

Mêmes code, hyperparamètres et graines (5) que Q1/Q2. Les poolings comparés sont mean, single et prototype. La sortie de chaque run contient `y_true`, `y_pred` et `test_index`, ce qui permet de faire toute l'analyse stratifiée a posteriori.

### 4.1 Évaluation stratifiée (modèle entraîné sur tous les groupes)
- Par groupe g ∈ {female, male} : acc, wF1, mF1, F1 par classe, avec un IC bootstrap à 95 % (1 000 tirages, **rééchantillonnage par dialogue**, car les énoncés d'un même dialogue ne sont pas indépendants).
- **Écart corrigé de la distribution des étiquettes :** on repondère le test de chaque groupe pour qu'il ait la distribution d'étiquettes commune (poids d'importance p_commune(y)/p_g(y)). On rapporte l'écart brut et l'écart corrigé.
- **Equal opportunity :** pour chaque classe k, ΔTPR_k = TPR_k(female) − TPR_k(male). On rapporte le maximum et la moyenne de |ΔTPR_k|, ainsi que l'écart de taux de faux positifs pour les classes rares (« predictive equality »).
- **Hypothèse originale :** le pooling par prototypes réduit-il les écarts entre groupes comme il réduit l'effondrement des classes rares ? On fait un test apparié prototype vs single sur la **différence** d'écarts, avec permutation par dialogue et sur les 5 graines.

### 4.2 Entraînement par groupe (« appliquer le pipeline dans chaque classe »)
- Pour chaque groupe, on tire un sous-ensemble d'entraînement de **même taille N** et de **même distribution d'étiquettes** (rééchantillonnage stratifié sans remise). N est fixé par le groupe limitant pour chaque classe : en train, female ≈ 4 200 et male ≈ 4 700 énoncés genrés, donc N ≈ 4 000 avec la distribution commune. On fait 5 tirages × 5 graines.
- Courbe d'apprentissage : N ∈ {500, 1 000, 2 000, 4 000}, pour séparer l'effet du groupe de l'effet de la taille.
- **Matrice de transfert 2×2 :** entraîné sur A, testé sur A et sur B. La « perte de transfert » vaut mF1(A→B) − mF1(B→B).
- Contrôle : un entraînement sur un mélange de même taille N (50/50).

### 4.3 Analyse au niveau du locuteur (contrôle de la confusion genre = personnage)
- Modèle à effets mixtes sur la justesse de chaque énoncé : `correct ~ genre × pooling + classe + (1 | locuteur) + (1 | dialogue)` (régression logistique mixte, `statsmodels` ou `lme4` via R). L'effet du genre n'est interprétable qu'**au-delà de la variance entre locuteurs**.
- **Leave-one-character-out :** on retire un personnage principal de l'entraînement et on le teste. Il y a 6 plis, ce qui mesure la généralisation à un locuteur nouveau.
- **Noms masqués :** on remplace le nom du locuteur et les noms propres du contexte par `[SPK]`, pour mesurer la part de la performance due à l'identité du personnage (lien avec la piste P5 du plan).
- Avec 3 personnages principaux par genre, **l'unité statistique effective pour le genre est le personnage**. Toute conclusion sur le « genre » dans MELD doit donc être formulée comme une conclusion sur des personnages de fiction écrits par des scénaristes, et non comme une conclusion sur l'expression émotionnelle des femmes et des hommes.

## 5. CREMA-D : un jeu de données conçu pour la démographie

- 7 442 clips, **91 acteurs**. Métadonnées fournies par le jeu (`VideoDemographics.csv`) : âge, sexe, origine ethnique (« Race » : African American, Asian, Caucasian, Unspecified ; « Ethnicity » : Hispanic / Not Hispanic). Ce sont des **attributs auto-déclarés fournis par le jeu**, pas des inférences. Licence ODbL.
- 6 émotions : anger, disgust, fear, happy, neutral, sad (pas de surprise ; correspondance happy → joy). Distribution quasi équilibrée (~1 270 clips par émotion, ~1 087 pour neutral). Les 12 phrases sont lues avec plusieurs niveaux d'intensité.
- **Particularité clé :** le texte (12 phrases fixes) ne porte aucune information émotionnelle. **Toute l'information passe par la description multimodale** (audio + visage). C'est le test idéal de l'hypothèse « le texte est une interface universelle neutre ».
- **Unité d'analyse = l'acteur** (91). Les découpages train/dev/test se font **par acteur**, stratifiés par sexe × groupe déclaré. On utilise une validation croisée à 5 plis groupés par acteur, pour que chaque clip soit prédit une fois. Groupes réalistes : environ 48 hommes et 43 femmes ; le groupe déclaré majoritaire est Caucasian, suivi de African American, Asian et Unspecified (effectifs exacts à vérifier dans `VideoDemographics.csv` au téléchargement). Les petits groupes ne permettent qu'une analyse descriptive avec IC par bootstrap **sur les acteurs**.
- Âge : tranches pré-enregistrées (20–29, 30–44, 45–59, 60+), pour limiter les degrés de liberté du chercheur.
- Protocole : comme en 4.1–4.2, plus un modèle mixte `correct ~ groupe × pooling × modalité + émotion + (1 | acteur) + (1 | phrase)`.

## 6. Biais des descriptions multimodales (« texte comme interface universelle »)

Hypothèse : le LLM multimodal (Gemma-3n-E4B dans l'article) produit des descriptions dont le **lexique émotionnel dépend du groupe** à émotion jouée constante. Ces biais se propageraient ensuite au classifieur textuel. Le passage au texte pourrait ainsi « blanchir » un biais visuel en le rendant moins visible.

1. **Génération :** on suit l'algorithme 1 de l'article (audio, image du pic AU, vidéo, puis synthèse), avec des prompts identiques et un décodage glouton. On fait aussi une variante **audio seul** et une variante **visage seul**, pour localiser l'origine du biais.
2. **Mesures sur les descriptions** (sans classifieur) : pour chaque émotion jouée, fréquence des termes NRC EmoLex par catégorie, par groupe ; score d'émotion d'un classifieur de texte externe gelé appliqué à la description ; mentions explicites d'attributs démographiques (« a young Black man », etc.), qui indiquent une fuite directe. Test : modèle mixte avec `(1 | acteur)`, sur des différences à émotion et intensité constantes.
3. **Effet aval :** on compare, par groupe, le classifieur avec description, sans description (texte seul, donc niveau du hasard sur CREMA-D) et avec description **neutralisée** (attributs démographiques retirés ou remplacés). La différence d'écarts entre groupes mesure la contribution de la description.
4. **Transposition à MELD :** on génère des descriptions pour le test MELD et on répète l'analyse par genre des personnages (avec les mêmes réserves sur la confusion genre = personnage).
5. **Contrôle de l'humain :** les étiquettes CREMA-D incluent des votes de perception par annotateurs. On compare le biais du LLM au biais de perception humaine **par groupe** (le jeu fournit les réponses des annotateurs). Un biais du modèle supérieur au biais humain est un résultat fort.

## 7. Autres jeux pour l'axe genre (robustesse)
- **IEMOCAP** : 10 acteurs (5 F, 5 M), 5 sessions. Validation croisée leave-one-session-out. Licence à demander à USC SAIL.
- **RAVDESS** : 24 acteurs (12 F, 12 M), 8 émotions, licence CC BY-NC-SA. Comme CREMA-D, le texte est fixe.
- **Axe langue et culture** : EN (MELD), ZH (M3ED), Akan (AkaCE), déjà prévu dans Q2. Il est interprété avec les mêmes contrôles (distribution des étiquettes, taille).

## 8. Éthique (à reprendre dans l'article)
- Uniquement des attributs **fournis par les jeux** (CREMA-D) ou le **genre de personnages fictifs** tel que présenté (MELD). Aucune inférence d'attribut sur des personnes réelles, et aucun modèle de prédiction démographique entraîné ou publié.
- Les catégories binaires F/M sont une simplification imposée par les données. Elle doit être signalée, et les cas ambigus sont laissés en `unknown`.
- Les écarts entre groupes sont rapportés comme des propriétés du système et des données, jamais comme des différences d'expression émotionnelle entre populations.
