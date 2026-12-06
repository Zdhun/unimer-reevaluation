# Vérification de nouveauté et positionnement (agent D)

Toutes les références citées ici figurent dans `paper/refs.bib`. Elles ont été vérifiées par recherche web en novembre 2026. Les entrées ACL Anthology reprennent le BibTeX officiel. Aucun chiffre de baseline n'a été ajouté au-delà de ceux de l'article UniMER.

## 1. UniMER : ce qui est nouveau et ce qui existait déjà

| Composant d'UniMER | Déjà fait ? | Antécédents | Verdict |
|---|---|---|---|
| Une tête d'attention par classe, avec une requête apprise (« class-prototype attention pooling ») | **Oui, en grande partie** | CAML (Mullenbach et al., NAACL 2018) et LAAT (Vu et al., IJCAI 2020) : une attention par étiquette, justifiée par les étiquettes rares, en codage ICD multi-étiquette | La nouveauté se réduit à l'**application** à un LLM décodeur en ERC mono-étiquette. L'article UniMER ne cite ni CAML ni LAAT : un relecteur peut le relever, et nous devons le dire |
| Prototypes d'émotion | Oui | SPCL (Song et al., EMNLP 2022), EACL (Yu et al., Findings NAACL 2024), VEGA (Hu et al., ACM MM 2025), ProEmoTrans (cité par UniMER) | Le mécanisme est différent (prototype utilisé comme requête d'attention), mais l'idée de fond est connue |
| Multimodal converti en texte par un LLM | Oui | SpeechCueLLM (Wu et al., Findings NAACL 2025), BeMERC, MERITS-L | La combinaison vidéo + AU + audio sur 3 langues est plus large, mais le paradigme existe |
| Perte : CE pondérée (Cui 2019), lissage, KL vers l'uniforme | Oui | Cui et al. 2019 ; KL vers l'uniforme ≈ pénalité de confiance ou d'entropie | Pas de nouveauté. Non comparée à *logit adjustment*, *Balanced Softmax* ni LDAM |
| Évaluation sur EN, ZH et Akan avec la même taxonomie | Partiellement nouveau | AkaCE est récent (Findings ACL 2025) | C'est leur contribution la plus solide (étendue de l'évaluation) |

**Conséquence pour nous :** une réévaluation est légitime. La revendication technique centrale, l'apport du pooling par prototypes, est à la fois peu nouvelle et mal étayée statistiquement : ablations sur une graine, gain du même ordre que l'écart-type.

## 2. Notre plan (PLAN_ACL.md) : ce qui est nouveau

| Notre axe | Déjà fait ? | Nouveauté |
|---|---|---|
| Ablations multi-graines + ASO + IC bootstrap sur UniMER | Non, pour UniMER | Moyenne. Pratique recommandée (Reimers & Gurevych 2017 ; Dror et al. 2018, 2019 ; Ulmer et al. 2022) mais jamais appliquée à cette méthode |
| Plusieurs backbones à taille égale (Q1) | Pas pour cette méthode | Moyenne. Utile si le résultat est net (« le gain disparaît / dépend du backbone ») |
| Déséquilibre contrôlé sur un même jeu (Q2-c) | Non à notre connaissance en ERC | **Bonne**. Teste directement l'affirmation « les gains croissent avec le déséquilibre », tirée de 3 points confondus avec d'autres facteurs |
| Prototypes contre *logit adjustment* / *Balanced Softmax* en ERC | Rarement fait avec un protocole commun | **Bonne**, et peu coûteuse. C'est probablement le résultat le plus « citable » |
| Les prototypes aident-ils les **groupes** minoritaires (genre, origine) ? | Non trouvé | **Forte**, originale |
| Le biais des descriptions générées se propage-t-il à la classification (CREMA-D) ? | Biais de description : oui (Zhao et al. 2021 ; Hendricks et al. 2018 ; Kamruzzaman et al. 2025). Propagation dans un pipeline ERC « texte comme interface » : **non trouvé** | **Forte**. Kamruzzaman et al. (Findings EMNLP 2025) est le plus proche : à citer et à distinguer (eux étudient l'attribution d'émotion par le MLLM, nous l'effet en aval sur un classifieur entraîné) |
| Biais de genre en SER | Oui (Gorrostieta 2019 ; Lin et al. 2024) | Faible seul. Lin et al. 2024 montrent déjà que la distribution des étiquettes par genre explique le biais. **Il faut donc contrôler la distribution des étiquettes**, comme le prévoit déjà Q3-3 |
| Généralisation à DailyDialog, EmoryNLP, IEMOCAP, GoEmotions | Ces jeux sont standard | Faible seule. Elle sert de robustesse |

## 3. Risques de rejet (point de vue d'un relecteur ARR)

1. **« Simple reproduction, pas de contribution »** : réduit si l'article porte 2 ou 3 messages nets. Par exemple : (a) le gain des prototypes n'est pas significatif ou n'apparaît que sans *logit adjustment* ; (b) il ne croît pas, ou croît, avec le déséquilibre contrôlé ; (c) le captioning propage ou non un biais démographique.
2. **Échelle insuffisante** : un sous-ensemble de 800 énoncés et des modèles ≤1B ne suffisent pas. Il faut au minimum MELD complet et au moins un backbone de 7–12B pour les conclusions clés, sinon on reprochera « vos résultats ne s'appliquent pas au régime de l'article ».
3. **Écart de protocole** : il faut utiliser le code officiel (`github.com/davidanastasiu/unimer`) et documenter chaque différence, sinon « vous n'avez pas reproduit la même méthode ».
4. **Démographie fragile** : sur MELD, genre = personnage (6 personnages principaux). Le risque de confusion est fort, d'où la nécessité d'une analyse au niveau du locuteur et d'une formulation prudente. CREMA-D ne contient que 12 phrases : la tâche y devient de la reconnaissance acoustique et visuelle, ce qui demande des descriptions multimodales (calcul important).
5. **Nouveauté vis-à-vis de Kamruzzaman et al. 2025 et Lin et al. 2024** : à expliciter dès l'introduction.
6. **Éthique** : inférence d'attributs démographiques. On n'utilise que les métadonnées fournies (CREMA-D) ou une annotation de personnages fictifs (MELD), avec une section éthique complète.

## 4. Positionnement et track recommandés

- **Titre de travail :** *Do Class Prototypes Really Rescue Rare Emotions? A Controlled, Multi-Backbone and Demographically Stratified Re-evaluation of Caption-Based ERC*.
- **Track ACL principal :** *Resources and Evaluation*. Track secondaire : *Interpretability and Analysis of Models for NLP*. Si l'axe biais domine les résultats : *Ethics, Bias, and Fairness*. Les noms exacts des tracks changent d'un cycle à l'autre : à vérifier dans l'appel ARR en vigueur.
- **Format :** article long (8 pages). En cas de résultats démographiques faibles, l'axe démographie passe en annexe et l'article se recentre sur F1, F3, F4 et P1. Un article court (4 pages) est possible sur le seul axe « prototypes contre *logit adjustment* + déséquilibre contrôlé ».
- **À citer obligatoirement :** CAML et LAAT (nouveauté du pooling), Menon et al. 2021 (baseline gratuite), Kamruzzaman et al. 2025 et Lin et al. 2024 (axe biais), Dror et al. 2019 (ASO).

## 5. Points non vérifiés (à compléter)

- Les scores MELD macro-F1 / par classe des méthodes LLM (InstructERC, LaERC-S, BiosERC) n'ont pas été extraits des PDF. Les recherches ne remontaient que des résumés. À relever dans les tableaux originaux avant de les citer.
- CKERC (arXiv 2403.07260 v1) est devenu LaERC-S (même identifiant arXiv, v2, COLING 2025) : citer uniquement LaERC-S.
- Pages exactes de Gorrostieta et al. 2019 et de Xu et al. 2020 (ECCV Workshops) : non renseignées dans le .bib.

## 6. Réorientation « petits modèles » (décembre 2026)

Recherche rapide (deux requêtes web, non exhaustive) sur les petits LLM en ERC : aucun article trouvé qui étudie comment des petits modèles réagissent à une recette ERC conçue pour de grands LLM.

- **Le plus proche : Kashif et al. (2026), atelier CAS, ACL Anthology `2026.cas-1.8`.** Étude des choix d'entraînement de transformers en ERC (longueur et direction du contexte, gel de couches, PEFT, déséquilibre des classes). Texte complet non lu : à lire, ajouter à `refs.bib` avec le BibTeX officiel de l'Anthology, et distinguer (eux : choix d'entraînement génériques ; nous : les composants d'une méthode publiée, l'effet de la taille, des tests valides sur les énoncés).
- BERT-ERC (Qu et al., arXiv 2301.06745) : RoBERTa-base partiellement gelé, focal loss, motivé par les ressources limitées. Utile pour la motivation « petits modèles ».
- Kaplan et al. (arXiv 2508.05474) : un petit LLM pour générer des données ERC, pas pour classer. À citer en passant.

À refaire avant soumission : recherche ACL Anthology et arXiv sur « small language model » ou « sub-billion » avec « emotion recognition in conversation ».
