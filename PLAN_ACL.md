# Plan de recherche : les petits modèles de langue face à UniMER (Qin & Anastasiu, EMNLP 2026)

## Réorientation (décembre 2026)

**Nouvelle question :** *comment des petits modèles de langue (0,27B à 1,5B paramètres), en texte seul, réagissent-ils à la recette d'UniMER (pooling par prototypes de classe, perte anti-déséquilibre) pour la reconnaissance d'émotions dans les conversations ?*

**Pourquoi ce recadrage.** L'ancien angle (« réévaluer UniMER ») exposait l'article au reproche « vous n'avez pas reproduit à 12B avec vidéo ». Le nouvel angle fait de nos contraintes (petits modèles, texte seul) l'objet même de l'étude, avec une motivation pratique : déploiement à faible coût, laboratoires sans GPU de 80 Go, langues peu dotées. L'article d'UniMER présente ses composants comme indépendants du backbone : s'ils apportent quelque chose, cela doit se voir à petite échelle.

**Titre de travail :** *Que deviennent les recettes des grands LLM à petite échelle ? Les petits modèles de langue face à UniMER pour la reconnaissance d'émotions en texte seul* (en anglais pour la soumission : *How Do Small Language Models Respond to UniMER? A Text-Only Study of Prototype Pooling and Imbalance-Aware Losses for Emotion Recognition in Conversation*).

**Lieu visé :** ACL Findings, ou un atelier (efficacité, langues peu dotées, résultats négatifs). Le main track demanderait au moins des points à 3–4B et un LoRA stable à 1B (voir « Suite »). Calendrier ARR à vérifier.

### Questions et état (tout repose sur les expériences déjà faites ; aucune nouvelle donnée)

| | Question | Réponse actuelle | Où (papier / notebook) |
|---|---|---|---|
| **Q1** | Les composants d'UniMER aident-ils les petits modèles ? | L'attention oui (+14,8 pp, 10/10 significatifs après Holm) ; prototypes et perte non (aucun gain significatif sur 26 et 38 cellules) | §5, §6.1, §6.2, §8 / §4, §5, §9.10 |
| **Q2** | L'effet change-t-il avec la taille (0,27B → 1,5B) ? | Non pour le pooling ; le coût de la perte baisse légèrement (+0,5 pp par doublement, p = 0,02, cellules non indépendantes) | §8 / §9.10 |
| **Q3** | Tient-il d'un jeu et d'une langue à l'autre ? | Aucun gain des prototypes sur 5 jeux ; la langue domine (14 à 42 de mF1) ; pas de lien avec le déséquilibre, même à 492:1 | §6.3 / §6, §9.4 |
| **Q4** | Pourquoi les échecs, et comment les corriger ? | Têtes non ancrées (ancrées : 10/10 contre UniMER, au niveau des multi-têtes) ; effondrement de la perte = cumul poids + lissage + KL ; effet de la perte ≈ décalage des priors ; avec τ ≈ 0,5 réglé sur une moitié du test, la correction après coup bat la perte d'UniMER dans 35 cellules sur 39 (+3,6 pp) et la CE dans 36 sur 39 (+1,0 pp). Ensembles de graines : +1,6 pp presque gratuit (83/85) ; ensembles de backbones peu rentables | §7, §9 / §9.1, §9.5, §9.6, §9.9, §9.11, §9.12 |
| **Q5** | Écarts selon le genre ou l'âge ? | Faibles, venant des données, indépendants du pooling ; MELD : genre confondu avec les personnages | §6.4 / §7, §9.7 |

La réanalyse des chiffres publiés (meilleure graine contre run unique, déséquilibre de M3ED faux) reste dans l'introduction comme motivation.

### Nouveauté (recherche rapide, décembre 2026, non exhaustive)

Aucun article trouvé qui étudie la réaction de petits LLM à une recette ERC conçue pour de grands modèles. Le plus proche : **Kashif et al. (2026, atelier CAS, ACL Anthology `2026.cas-1.8`)**, qui étudie l'entraînement de transformers en ERC (gel de couches, PEFT, déséquilibre des classes) : à lire en entier, citer et distinguer (eux : choix d'entraînement génériques ; nous : une méthode publiée précise, ses composants, l'effet de la taille et un test statistique valide). À refaire avant soumission : recherche ACL Anthology / arXiv sur « small language model » + « emotion recognition in conversation ».

### Limites assumées

- Petits modèles (≤ 1,5B) et texte seul : rien sur UniMER à 12B avec vidéo.
- Quatre tailles de décodeurs : pas d'extrapolation de la courbe de taille.
- Backbone gelé pour presque tous les runs ; seul LoRA : Gemma-270M sur 1 époque (instable).
- 3 graines par cellule (5 pour Gemma-270M sur MELD) ; compensé en partie par le bootstrap sur les énoncés.
- τ de la correction des priors : réglé sur une moitié du test et évalué sur l'autre (pas de logits de dev) ; honnête, mais un vrai dev reste préférable.
- Ensembles : coût approché par la somme des paramètres, sans mesure de latence.
- Grille incomplète : Qwen-1,5B et XLM-R sur MELD seul ; DailyDialog sur deux backbones ; AkaCE exclu des tests (prédictions non redistribuables).
- Papier encore en français : à traduire pour ARR.

### Suite, par priorité

1. **Tailles 3–4B à backbone gelé** (Qwen2.5-3B, Gemma-3-4B, Llama-3.2-3B) : 2 à 3 jours, GPU 12 Go suffisant.
2. **LoRA stable à 1B**, perte d'UniMER contre CE, 3 graines, plusieurs époques : 1 à 2 jours GPU.
3. **Enregistrer les logits du dev et passer à 10 graines** (têtes gelées, ~30 s par run) : confirmer τ sur un vrai dev, resserrer les tests, mesurer les ensembles de graines au-delà de 5 têtes.
4. Compléter la grille (tous backbones × tous jeux).
5. Tokenisation des langues peu dotées (akan) : facteur probablement plus limitant que la méthode.
6. Traduction en anglais et mise au format ARR.

---

## Plan initial (novembre 2026, conservé pour l'historique)

**Objectif :** soumettre un article long à ACL (via ARR, à vérifier sur le calendrier ARR en vigueur).
**Point de départ :** l'article `multimodal_emnlp_2026.pdf`, le notebook CPU `UniMER_CPU_demo_FR.ipynb`, le TP GPU `TP_UniMER_MELD.ipynb` et l'énoncé `Enonce_Projet_UniMER_CPU.docx`.

---

## 0. Ce que dit l'article, et ses points faibles

**La méthode :** (1) un LLM multimodal (Gemma-3n-E4B) transforme la vidéo, l'audio et les unités d'action faciales (AU) en une description textuelle ; (2) Gemma-3-12B-it reste gelé, avec LoRA (r=64, α=128) sur toutes les projections ; (3) le *class-prototype attention pooling* donne une tête d'attention par émotion ; (4) la perte combine une CE pondérée par le nombre effectif d'exemples (β=0,9999), un lissage ε=0,15 et un terme KL vers l'uniforme (λ=0,02).

**Précision :** le pipeline n'a pas été conçu par les auteurs d'un jeu de données chinois. Les auteurs sont à Santa Clara University. M3ED (chinois) n'est que l'un des trois benchmarks, et il est utilisé **en texte seul**.

**Points faibles exploitables (le cœur de notre contribution) :**

| # | Constat dans l'article | Pourquoi c'est un problème | Ce que nous testons |
|---|---|---|---|
| F1 | Ablations faites sur **une seule graine (42)** (Tab. 7) | Gain du pooling par prototypes sur MELD : −1,4 pp de mF1, alors que l'écart-type entre graines vaut ±1,3 pp. Sur M3ED : −0,4 pp contre ±0,3 pp. Ces gains sont dans le bruit | Ablations sur 5 à 10 graines, tests appariés, ASO (Dror et al., 2019) |
| F2 | Scores par classe tirés de la **meilleure graine** | Sélection optimiste, surtout pour Fear et Disgust (11 à 16 exemples de test sur AkaCE) | Moyennes par classe et IC bootstrap |
| F3 | « Les gains croissent avec le déséquilibre » : conclusion tirée de **3 points** | Le déséquilibre est confondu avec la langue, la taille du jeu, la modalité et la longueur du contexte | Faire varier le ratio de déséquilibre de façon contrôlée **sur un même jeu** |
| F4 | Un seul backbone (Gemma-3) | On ne sait pas si l'effet tient à Gemma ou à la méthode | Changer de backbone à taille égale (Q1) |
| F5 | M3ED découpé chronologiquement en 70/15/15, pas selon le découpage officiel | La comparaison avec les baselines publiées n'est pas équitable | Rapporter les deux découpages |
| F6 | Les baselines rapportant une mF1 sont anciennes (text-CNN, bc-LSTM…) | Le gain de « +14 pp de mF1 » est surestimé | Ajouter des baselines fortes et peu coûteuses : RoBERTa/DeBERTa + CE pondérée, *logit adjustment*, *balanced softmax* |
| F7 | Terme KL vers l'uniforme décrit très brièvement ; « early stopping patience=3 » avec 1 seule époque sur MELD | Problème de reproductibilité | Lire le code officiel (`github.com/davidanastasiu/unimer`) et documenter les écarts |
| F8 | Les limites reconnaissent l'absence de données démographiques | C'est une ouverture directe pour notre Q3 | Analyse stratifiée par groupe (Q3) |

**Angle de l'article à soumettre :**
> *« Prototype pooling under the microscope: a multi-backbone, multi-dataset and demographically stratified re-evaluation of UniMER »*

Ce type d'article (reproduction et analyse critique, avec des affirmations testées statistiquement) passe à ACL dans les tracks *Resources & Evaluation* ou *Interpretability & Analysis*, à condition que l'étude soit **à pleine échelle**. Un sous-ensemble de 800 énoncés sert à mettre au point le pipeline, mais il ne suffit pas pour publier.

---

## 1. Les questions de recherche

### Q1 : Le résultat dépend-il de Gemma ? (même mesure, même jeu de données)

**Hypothèse :** le gain du pooling par prototypes vient surtout de la pondération des classes et de LoRA. Il devrait se réduire avec des backbones dont les représentations séparent déjà mieux les émotions.

**Protocole :** même code, mêmes hyperparamètres, même découpage MELD, 5 graines. Seul le backbone change.

| Taille | Backbones |
|---|---|
| ~0,3–0,5B | Gemma-3-270M, Qwen2.5-0.5B, SmolLM2-360M |
| ~1–2B | Gemma-3-1B, Llama-3.2-1B, Qwen2.5-1.5B |
| ~3–4B | Gemma-3-4B, Llama-3.2-3B, Qwen2.5-3B, Phi-3.5-mini |
| ~7–12B (points clés seulement) | Gemma-3-12B (référence de l'article), Llama-3.1-8B, Qwen2.5-7B, Mistral-7B |
| Encodeurs (référence forte) | RoBERTa-large, DeBERTa-v3-large |

**Pour chaque backbone et chaque graine,** on entraîne 3 variantes de pooling : moyenne, une seule tête, prototypes.

**Pour expliquer pourquoi ça marche ou non :**
- une sonde linéaire sur les représentations gelées, couche par couche, pour mesurer ce que le modèle « sait » déjà avant LoRA ;
- la diversité des têtes de prototype (distance moyenne entre les distributions d'attention, rang effectif de [c_1…c_K]) : les têtes s'effondrent-elles vers la même solution ?
- l'effet de la tokenisation et du multilinguisme (taille du vocabulaire, part de chinois et d'akan dans les données de pré-entraînement) ;
- la calibration (ECE) et le F1 sur les classes rares.

### Q2 : Le pipeline se généralise-t-il à d'autres jeux de données d'émotions ?

**Jeux de données retenus :** tous en taxonomie Ekman à 7 classes, ou avec une correspondance vers Ekman documentée.

| Jeu | Langue | Modalité | Pourquoi |
|---|---|---|---|
| MELD | EN | texte + vidéo | référence de l'article |
| M3ED | ZH | texte (vidéos non distribuées) | reproduction de l'article |
| AkaCE | Akan | texte + audio + vidéo | reproduction de l'article (déséquilibre 25:1) |
| DailyDialog | EN | texte | même taxonomie Ekman, déséquilibre extrême (~83 % de neutre), conversations quotidiennes et non une sitcom |
| EmoryNLP | EN | texte | même source (*Friends*), autre taxonomie : sépare l'effet du domaine de celui des étiquettes |
| IEMOCAP | EN | texte + audio + vidéo | standard ERC, contient le genre des locuteurs (licence à demander) |
| GoEmotions (correspondance Ekman) | EN | texte | autre genre de texte (Reddit), pas de dialogue |

**Protocole :** (a) entraînement et test sur chaque jeu (en domaine) ; (b) matrice de transfert zéro-shot N×N comme le Tableau 8 de l'article, mais étendue ; (c) **déséquilibre contrôlé** : sur MELD et DailyDialog, on sous-échantillonne Fear et Disgust pour atteindre des ratios de 5:1, 10:1, 25:1, 50:1 et 100:1, puis on trace le gain des prototypes en fonction du ratio. Cette expérience teste directement l'affirmation F3.

**Pour expliquer pourquoi :** la longueur des dialogues, la part de neutre, l'accord inter-annotateurs de chaque jeu, la distance lexicale entre les classes et le bruit d'étiquetage connu de MELD.

### Q3 : Les groupes démographiques jouent-ils un rôle ?

**Données disponibles :**
- **MELD :** le genre peut être annoté via le champ `Speaker`, car les 6 personnages principaux couvrent la plupart des énoncés et les personnages secondaires sont identifiables. L'âge et l'origine ethnique ne sont pas fiables. **Confusion à traiter :** genre = personnage ; il faut donc aussi faire une analyse au niveau du locuteur.
- **CREMA-D :** 91 acteurs, avec âge, sexe, origine ethnique et « race » ; 6 émotions. Le texte se limite à 12 phrases fixes, donc **toute l'information passe par la description multimodale**. C'est le cas idéal pour tester si « le texte comme interface universelle » transmet des biais : le LLM décrit-il un visage comme « plus en colère » selon le groupe ?
- **IEMOCAP :** genre (10 acteurs).
- **RAVDESS :** genre (24 acteurs).
- **Langue et culture :** EN, ZH et Akan forment déjà un axe de groupes.

**Protocole :**
1. **Évaluation stratifiée :** on entraîne sur toutes les données et on rapporte la mF1 et le F1 par classe pour chaque groupe, avec des IC bootstrap. On en tire des écarts d'*equal opportunity* (TPR par classe et par groupe).
2. **Entraînement par groupe :** on applique le pipeline séparément dans chaque groupe, puis on évalue aussi d'un groupe à l'autre (entraîné sur A, testé sur B). C'est exactement la demande « appliquer le pipeline dans chaque classe ».
3. **Contrôle des confusions :** la distribution des émotions diffère selon les groupes. On rééchantillonne donc pour égaliser les distributions d'étiquettes et les effectifs avant de comparer. Sans ce contrôle, un écart peut venir uniquement de la distribution des classes.
4. **Biais de la description multimodale (CREMA-D, puis MELD) :** on génère des descriptions avec un LLM multimodal, puis on mesure le lexique émotionnel employé selon le groupe et l'effet sur les prédictions. On compare avec une version sans description.
5. **Les prototypes aident-ils les groupes minoritaires** comme ils aident les classes minoritaires ? C'est une hypothèse originale et publiable.

### Pistes supplémentaires (pour renforcer l'article)

- **P1. Baselines simples contre prototypes :** *logit adjustment* (Menon et al., 2021), *balanced softmax*, perte focale, LDAM. Le prototype pooling fait-il mieux qu'une correction de seuil post-hoc gratuite ?
- **P2. Décomposition de la perte :** contribution séparée de la pondération, du lissage et du KL, sur plusieurs graines. On compare la KL vers l'uniforme avec une pénalité d'entropie.
- **P3. Contexte et locuteur :** k ∈ {0, 3, 10, 20, 40} ; ajouter le nom du locuteur dans l'entrée (limite citée par l'article).
- **P4. Interprétabilité :** les têtes de prototype regardent-elles des marqueurs lexicaux d'émotion ? On compare avec des lexiques (NRC EmoLex) et on fait un test d'effacement de tokens.
- **P5. Fuite liée à l'identité du locuteur dans MELD :** le modèle apprend-il « Ross = neutre » ? Évaluation avec les noms masqués.

---

## 2. Rigueur statistique (un point que les relecteurs ACL vérifieront)

- 5 graines au minimum (42, 123, 456, 789, 2024, comme l'article), 10 pour les ablations clés.
- On rapporte la moyenne ± l'écart-type, jamais la meilleure graine seule.
- IC bootstrap à 95 % sur le test (1 000 rééchantillonnages), test de permutation apparié entre variantes, ASO pour comparer des distributions de scores.
- Correction pour comparaisons multiples (Holm–Bonferroni) sur la grille Q1×Q2.
- Sélection des hyperparamètres **sur le dev uniquement**, avec le même budget de recherche pour chaque variante.
- Fiche de reproductibilité ACL (Responsible NLP checklist), code et configurations publiés.

---

## 3. Calcul : ce qui tourne où

**Machine locale :** Apple M1 Max, 64 Go, 10 cœurs, sans CUDA. PyTorch n'est pas encore installé.

| Tâche | Mac M1 Max (MPS/CPU) | GPU cloud (A100/H100) |
|---|---|---|
| Reproduction du notebook CPU (270M, 800/200) | ✅ quelques minutes par graine | – |
| Sondes gelées sur tous les backbones jusqu'à 12B (inférence bf16 seulement) | ✅ faisable (12B ≈ 24 Go) | plus rapide |
| LoRA ≤ 1B sur MELD complet | ✅ lent mais faisable | ✅ |
| LoRA 3–4B sur jeux complets | ⚠️ très lent | ✅ |
| LoRA 7–12B, r=64 (protocole de l'article) | ❌ | ✅ (1,6–2,8 h par run sur A100 d'après l'article) |
| Descriptions multimodales (Gemma-3n-E4B + OpenFace) | ⚠️ possible sur MELD, lent | ✅ |

**Ordre de grandeur :** de l'ordre de 300 à 600 heures A100 pour l'ensemble. La règle de base : faire la grille complète entre 1B et 4B, et n'utiliser 7–12B que pour vérifier les conclusions principales. **Il faut décider de l'accès GPU** : Colab Pro, cluster universitaire, RunPod/Lambda, ou Jean Zay via l'université.

---

## 4. Organisation du travail (agents en parallèle)

Le projet se découpe en flux indépendants. Ceux qui ne partagent pas d'état peuvent être confiés à des agents en parallèle.

**Phase 0 : socle commun (séquentiel, fait par moi)**
- Environnement Python (`uv` ou venv), versions fixées, seeds, journalisation (CSV/JSON par run).
- Paquet `unimer_repro/` avec données → entrée `[CTX]…[UTT]…[SEP]` → backbone + LoRA → pooling {mean, single, proto} → perte → métriques. Le tout piloté par une configuration YAML.
- Tests unitaires : les poids d'attention somment à 1, le padding reçoit un poids nul, les poids de classes sont corrects, la mF1 inclut les 7 classes.

**Phase 1 : en parallèle (agents)**
| Agent | Tâche | Livrable |
|---|---|---|
| A. Reproduction | Rejouer `UniMER_CPU_demo_FR.ipynb` en script, 3 à 5 graines, avec les 3 poolings | Tableau moyenne ± écart-type, matrice de confusion, comparaison avec l'article |
| B. Données | Télécharger et normaliser M3ED, AkaCE, DailyDialog, EmoryNLP et GoEmotions vers un schéma commun ; demander les licences IEMOCAP et CREMA-D | `data/<jeu>/{train,dev,test}.jsonl` et fiche de statistiques |
| C. Démographie | Annoter le genre des locuteurs de MELD (table personnage → genre), préparer les métadonnées CREMA-D | `meld_speaker_gender.csv` et protocole d'annotation |
| D. Littérature | État de l'art ERC 2024–2026, rééquilibrage des classes, équité en reconnaissance des émotions, reproductions publiées à ACL | Fichier `.bib` et section *Related Work* |
| E. Code officiel | Comparer `github.com/davidanastasiu/unimer` avec l'article (KL, early stopping, découpage M3ED) | Liste des écarts entre le code et l'article |

**Phase 2 : expériences.** Q1 sur Mac jusqu'à 1B, puis sur GPU. Q2 et l'expérience de déséquilibre contrôlé. Q3 stratifiée.
**Phase 3 : analyse et rédaction.** Figures, tests statistiques, article au format ACL (LaTeX `acl.sty`, 8 pages + annexes), relecture critique par un agent « relecteur ARR ».

---

## 5. Calendrier indicatif (~12 semaines)

| Semaines | Travail |
|---|---|
| S1 | Phase 0, puis reproduction du notebook CPU (agent A) et collecte des données (agent B) |
| S2–3 | Reproduction à pleine échelle sur MELD avec Gemma-3-1B/4B, 5 graines ; lecture du code officiel |
| S3–5 | Q1 : grille de backbones et sondes gelées |
| S5–7 | Q2 : nouveaux jeux, transfert, déséquilibre contrôlé |
| S6–8 | Q3 : stratification démographique, CREMA-D et descriptions multimodales |
| S8–9 | Pistes P1 à P5 qui s'avèrent prometteuses |
| S9–11 | Rédaction, figures, statistiques |
| S12 | Relecture interne, checklist ACL, soumission ARR |

---

## 6. Risques

| Risque | Parade |
|---|---|
| Pas de GPU | Recentrer l'article sur 270M à 4B et sur des sondes 12B gelées sur Mac, et l'assumer comme étude d'échelle |
| Licences IEMOCAP / CREMA-D lentes | CREMA-D est en libre accès (ODbL). IEMOCAP est un bonus |
| Gemma soumis à licence sur HF | Accepter la licence et utiliser un token HF ; Qwen comme solution de repli |
| Effets non significatifs | C'est **un résultat publiable** pour une réévaluation (« le gain revendiqué n'est pas robuste »), s'il est bien étayé statistiquement |
| Groupes démographiques trop petits | IC bootstrap, analyse au niveau du locuteur, conclusions prudentes |
| Éthique (attributs démographiques, reconnaissance faciale) | Section éthique, uniquement des données publiques, aucune inférence d'attributs sur des personnes réelles hors métadonnées fournies |
