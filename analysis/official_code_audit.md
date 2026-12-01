# Audit : article UniMER contre code officiel contre `unimer_repro`

*Agent E, 2026-11-25*

## 0. État du code officiel

- `github.com/davidanastasiu/unimer` a été cloné dans `external/unimer/`. Le dépôt ne contient que 2 commits, un `README.md` et un fichier `LICENSE` (MIT). Le README indique : **« 🚧 Code is not yet available »**, avec une publication annoncée « en même temps que la conférence (octobre 2026) ». Au 25/11/2026, rien n'a été publié.
- **HF Hub :** aucun modèle ni jeu de données des auteurs (recherches `author=anastasiu`, `search=anastasiu`, `search=yinghua`, `search=unimer`). Les résultats « UniMER* » correspondent à UniMERNet, un modèle d'OCR de formules mathématiques sans rapport.
- **Conséquence :** la seule spécification disponible est l'article, en particulier l'**annexe C (tableaux 9 et 10, p. 36659)**, plus détaillée que les sections 3 et 4. La colonne « code officiel » ci-dessous est donc vide. À revérifier avant la soumission, et à citer dans l'article : *« code not released at time of writing »*. C'est un argument de plus pour une réévaluation indépendante.

## 1. Tableau comparatif (article contre `unimer_repro`)

| Élément | Article (section / tableau) | Code officiel | `unimer_repro` (actuel) | Écart |
|---|---|---|---|---|
| Énergie du prototype | `e = p_kᵀ tanh(W_h h_t + b_h)` (éq. 3) | n/d | identique | ✅ |
| Dimension de projection `W_h` | **256** (tab. 10) | n/d | 64 | ❌ |
| Masquage du remplissage | non précisé | n/d | `-1e4` avant softmax | ✅ (choix raisonnable) |
| Proj. après concaténation (éq. 6) | MLP « K×3840 → **256** (GELU) → 3840 » (tab. 10) : **goulot d'étranglement de 256** | n/d | `K·d → d → d` (GELU, dropout) | ❌ largeur cachée d au lieu de 256 ; nombre de paramètres de la tête très différent |
| Dropout du prototype | 0,3 (tab. 10) | n/d | 0,3 dans le MLP | ✅ (position exacte non précisée) |
| Initialisation | Xavier uniforme, biais = 0 ; prototypes ~ N(0, 0,02) | n/d | prototypes N(0, 0,02) ✅ ; linéaires initialisés par défaut (Kaiming) | ⚠️ mineur |
| Tête de classification | `softmax(W_c s + b_c)`, `W_c ∈ R^{K×d}` | n/d | `Linear(d, K)` | ✅ |
| « w/o Proto Pool » | « **standard multi-head pooling** », nombre de têtes **non précisé** | n/d | `single` : **une seule tête** | ❌ ce n'est pas la même ablation. Ajouter `multihead` avec H = K = 7 têtes non ancrées (même capacité, sans le lien classe-tête) |
| États cachés | « token representations H » de la dernière couche (implicite) | n/d | `last_hidden_state` | ✅ |
| Tokens sur lesquels on pool | tous les tokens (contexte compris), implicite | n/d | tous les tokens non remplis | ✅ |
| Poids de classes | nombre effectif, β = 0,9999 ; normalisation non précisée | n/d | normalisés à une moyenne de 1 | ✅ L'échelle n'a pas d'effet : `CrossEntropyLoss(weight)` divise déjà par la somme des poids du lot |
| Terme « KL » | Sec. 3.3 : `E[KL(p_θ ‖ Uniform)]`, λ = 0,02. **Mais le tab. 10 indique « KL loss type : Label smoothing »** | n/d | `KL(p ‖ U)` = entropie négative + log K | ⚠️ **contradiction interne**. « Label smoothing » renvoie plutôt à `KL(U ‖ p)` (= terme de lissage de la CE). Les deux pénalisent la sur-confiance, mais leurs gradients diffèrent. Il faut implémenter les deux et faire une ablation |
| Lissage des étiquettes | ε = 0,15 | n/d | 0,15 | ✅ |
| LR / scheduler | 5e-5, cosinus, warmup 0,1, WD 0,01, norme max du gradient 1,0, AdamW (0,9 ; 0,999) | n/d | **1e-4**, cosinus, warmup 0,1, WD 0,01, clip 1,0 | ⚠️ LR ×2 (choix assumé du notebook CPU) |
| Batch effectif | MELD 48 (2 × 24 accumulations) ; M3ED et AkaCE 24 (2 × 12) | n/d | 8, sans accumulation | ⚠️ |
| Époques | MELD **1**, M3ED et AkaCE 3 | n/d | 3 | ⚠️ |
| Early stopping | patience 3 « **on eval macro F1** » (tab. 10) | n/d | aucun (nombre d'époques fixe, `dev` inutilisé) | ⚠️ Avec 1 époque sur MELD, la patience 3 n'a de sens que si l'évaluation est faite **par pas** au sein de l'époque. Le jeu d'évaluation (dev ou test) n'est **pas précisé** |
| Format d'entrée | `[CTX] ctx [UTT] utt [MMS] summary [SEP]`, sans instruction | n/d | `[CTX] ctx [UTT] utt [SEP]` (pas de MMS, texte seul) ; `none` si contexte vide | ✅ texte seul. Ajout de tokens spéciaux ou texte brut : non précisé |
| Locuteurs | non mentionnés. Les limites parlent de « speaker profile » et non du nom du locuteur | n/d | désactivés par défaut (`--speaker` en option) | ✅ |
| Contexte | MELD 40, M3ED 20, AkaCE 2 | n/d | 3 | assumé |
| Longueur max | **1024** tokens | n/d | **128**, `truncation_side="right"` | ❌ **bug latent**, voir §3 |
| LoRA | r = 64, α = 128, dropout 0,05, Q/K/V/O **+ FFN** (gate/up/down), 48 couches | n/d | r = 8, α = 16, dropout 0,05, Q/K/V/O seulement | assumé (énoncé CPU) |
| Précision | bf16, `cudnn.deterministic=True` | n/d | fp32 sur MPS/CPU | ✅ |
| Découpage M3ED | « chronologique 70/15/15 » et **non le découpage officiel** | n/d | n/a (MELD seul) | ⚠️ les comparaisons avec les baselines M3ED (tab. 4) portent sur des découpages différents (à vérifier par l'agent B) |
| Graines | {42, 123, 456, 789, 2024} | n/d | 42 par défaut, CLI `--seed` | ✅ |
| Graine des tableaux SOTA | « **best-performing seed from 5-seed evaluation** » : MELD 42, M3ED 789, AkaCE 42 (tab. 9) | n/d | aucune sélection | ⚠️ sélection sur le **test**, voir §2 |
| Graine des ablations | 42 pour les trois jeux (tab. 9) | n/d | n/a | ⚠️ voir §2 |
| Macro-F1 | non précisée | n/d | `labels=range(7)`, `zero_division=0` | ✅ (à documenter : sur un sous-ensemble, une classe absente compte pour 0) |

## 2. Fuites et biais d'évaluation repérés dans l'article

1. **Choix de la meilleure graine sur le test (tab. 3, 4, 5 et 8, ligne « All » du tab. 7).** Le tableau 9 dit explicitement que la graine SOTA est « la meilleure des 5 ». Rien n'indique une sélection sur le dev, donc elle s'est très probablement faite sur le test. C'est un biais optimiste, fort sur les classes rares (AkaCE : 11 et 16 exemples de test).
2. **Les ablations mélangent la meilleure graine et une graine unique : le biais le plus grave.** La graine d'ablation (42) est **aussi** la graine SOTA, donc la meilleure des 5, pour MELD et AkaCE. La ligne « All » du tableau 7 est donc un maximum sur 5 graines, tandis que « w/o Proto Pool » est un run unique de la graine 42. Les Δ comparent un maximum à un tirage isolé :
   - **MELD :** All 58,7 (meilleure) ; **moyenne sur 5 graines 57,3** ; w/o Proto 57,3. **Par rapport à la moyenne, le gain des prototypes est de 0,0 pp de mF1.**
   - **AkaCE :** All 45,0 (meilleure) ; moyenne 43,2 ± 1,5 ; w/o Proto 41,0. On passe de +4,0 pp affiché à **+2,2 pp** par rapport à la moyenne, soit à peu près 1,5 écart-type.
   - **M3ED :** ici la graine 42 n'est pas la meilleure (SOTA = 789). All(42) = 45,7 ; moyenne 45,9 ± 0,3 ; w/o 45,3. On obtient Δ ≈ +0,4 à +0,6 pp, au niveau du bruit.
   - **Conséquence :** l'affirmation « les gains croissent avec le déséquilibre » (AkaCE > MELD > M3ED) repose sur ce mélange. **Ce résultat est central pour notre article** : il faut refaire chaque variante de l'ablation sur 5 à 10 graines.
3. **L'early stopping sur « eval macro F1 »** se fait peut-être sur le test si « eval » désigne le test. C'est à clarifier avec les auteurs (ouvrir une issue GitHub). Pour notre part, on utilise **uniquement le dev**.
4. **Contradiction KL / « Label smoothing »** (sec. 3.3 contre tab. 10). Ce n'est pas une fuite, mais c'est un problème de reproductibilité.
5. **Contradiction « 1 époque + patience 3 » sur MELD.** Elle n'est cohérente que si l'évaluation se fait par pas. La fréquence d'évaluation n'est pas indiquée.
6. **« Multi-head pooling » :** le nombre de têtes n'est pas précisé. Sans contrôle à capacité égale (H = K têtes libres), on ne peut pas attribuer le gain à l'ancrage par classe plutôt qu'à la capacité de la tête : le MLP K×3840 → 256 ajoute environ 6,9M de paramètres que la référence n'a peut-être pas.

## 3. Bug latent dans `unimer_repro` : la troncature coupe l'énoncé cible

Mesure faite avec le tokenizer Qwen2.5-0.5B sur 800 énoncés MELD d'entraînement :

| k | médiane | p95 | max | > 128 tokens | > 1024 |
|---|---|---|---|---|---|
| 3 | 48 | 81 | 130 | 0,1 % | 0 % |
| 10 | 79 | 163 | 209 | **18,1 %** | 0 % |
| 40 | 79 | 196 | 321 | **23,0 %** | 0 % |

`truncation_side="right"` supprime la fin de la séquence, c'est-à-dire `[UTT] énoncé [SEP]`. Avec k = 3 et une longueur max de 128, l'impact est négligeable (0,1 %). En revanche, **toute expérience sur le contexte (piste P3, k ≥ 10) serait faussée** : environ 20 % des exemples perdraient l'énoncé à classer. Il faut aussi noter que les dialogues MELD sont courts : passer de k = 10 à k = 40 ne change presque rien, la médiane reste à 79.

## 4. Corrections proposées, par priorité (non appliquées : à intégrer par l'agent A)

**P0 : correction et équité des comparaisons**

1. Troncature à gauche, ou mieux, retirer du contexte avant de toucher à l'énoncé :
```diff
# train.py, load_backbone()
     tok.padding_side = "right"
+    tok.truncation_side = "left"   # garde [UTT] énoncé [SEP] ; le contexte ancien est coupé en premier
```
   et passer `--max-len` à 512 par défaut dès que k > 3.

2. Ajouter une référence `multihead` à capacité égale (H = K têtes **libres**, même MLP), c'est la vraie ablation « w/o Proto Pool » :
```diff
# model.py
+class MultiHeadAttentionPooling(PrototypeAttentionPooling):
+    """Référence « standard multi-head pooling » : K têtes, même MLP, mais aucune tête n'est liée à une classe.
+    Architecturalement identique aux prototypes. La seule différence est le rôle : sans perte ni lecture
+    par classe, les requêtes sont de simples têtes. Pour une version strictement « non ancrée »,
+    remplacer la concaténation par une moyenne des têtes (variante `multihead_avg`)."""
+    pass
+POOLINGS["multihead"] = MultiHeadAttentionPooling
```
   ⚠️ **Constat important pour l'article :** tel que décrit (éq. 3 à 6), le pooling par prototypes **n'a aucun mécanisme qui lie la tête k à la classe k**. Aucune perte n'associe `c_k` à `y = k`, et `W_c` est dense sur `s`. Il est donc **mathématiquement équivalent** à un pooling multi-têtes avec K requêtes apprises suivi d'un MLP. L'« ancrage » n'existe que par le nom. Un vrai test de l'ancrage demande une variante qui l'impose, par exemple un logit_k calculé à partir de c_k seulement (`logit_k = w_kᵀ c_k`), ou une perte auxiliaire. À ajouter :
```diff
+class AnchoredPrototypePooling(PrototypeAttentionPooling):
+    """Variante réellement ancrée : le logit de la classe k ne dépend que de c_k."""
+    def __init__(self, hidden_dim, num_classes, proj_dim=256, dropout=0.3, **_):
+        super().__init__(hidden_dim, num_classes, proj_dim, dropout)
+        self.readout = nn.Parameter(torch.randn(num_classes, hidden_dim) * 0.02)
+        self.out_dim = num_classes            # les logits sortent directement ; la tête devient l'identité
+    def forward(self, H, mask):
+        proj = torch.tanh(self.W_h(H))
+        energy = torch.einsum("btp,kp->bkt", proj, self.prototypes).masked_fill(mask.unsqueeze(1) == 0, NEG)
+        alpha = F.softmax(energy, -1)
+        c = torch.einsum("bkt,btd->bkd", alpha, H)
+        return (c * self.readout).sum(-1), alpha   # (B, K)
```
   (dans `EmotionClassifier`, utiliser `nn.Identity()` comme tête quand `out_dim == num_classes`).

3. MLP conforme au tableau 10 (goulot de 256, projection de 256, Xavier) :
```diff
-    def __init__(self, hidden_dim, num_classes, proj_dim=64, dropout=0.3, **_):
+    def __init__(self, hidden_dim, num_classes, proj_dim=256, dropout=0.3, mlp_hidden=256, **_):
         ...
-            nn.Linear(num_classes * hidden_dim, hidden_dim), nn.GELU(),
-            nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim),
+            nn.Linear(num_classes * hidden_dim, mlp_hidden), nn.GELU(),
+            nn.Dropout(dropout), nn.Linear(mlp_hidden, hidden_dim),
         )
+        for m in self.modules():
+            if isinstance(m, nn.Linear):
+                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
```
   Garder `--proj-dim` en option de la CLI : 64 pour le mode « notebook CPU », 256 pour le mode « article ».

4. Sélection **uniquement sur le dev** : early stopping et choix du checkpoint par la macro-F1 du dev (`dev_sent_emo.csv`), évaluation toutes les N étapes, patience 3. Enregistrer `dev_mf1` et `best_step` dans le JSON. Ne jamais sélectionner une graine sur le test. Rapporter moyenne ± écart-type, et indiquer à part la « meilleure graine » si on la reproduit.

**P1 : fidélité au protocole de l'article (mode `--paper-config`)**

5. Option `--kl-type {p_uniform, uniform_p, none}` pour lever la contradiction sec. 3.3 / tab. 10 :
```diff
-            kl = (logp.exp() * (logp + math.log(logits.size(-1)))).sum(-1).mean()
+            K = logits.size(-1)
+            if self.kl_type == "p_uniform":      # KL(p || U) = -H(p) + log K  (sec. 3.3)
+                kl = (logp.exp() * (logp + math.log(K))).sum(-1).mean()
+            else:                                 # KL(U || p) = -log K - mean_k log p_k  (« label smoothing », tab. 10)
+                kl = (-math.log(K) - logp.mean(-1)).mean()
```
6. Accumulation de gradient (`--grad-accum`) pour atteindre le batch effectif de 48 (MELD) ou 24 ; `--lr 5e-5` ; époques par jeu (1 / 3 / 3) ; `--lora-targets attn|all` (ajouter gate/up/down) ; `--max-len 1024`.
7. Préréglages : `--preset cpu_notebook` (valeurs actuelles) et `--preset paper` (tab. 9 et 10), pour séparer clairement « reproduction du notebook » et « fidélité à l'article ».

**P2 : instrumentation pour l'analyse**

8. Enregistrer les logits (pas seulement l'argmax) pour la calibration (ECE) et le *logit adjustment* post-hoc (piste P1 du plan).
9. Diversité des têtes : la mesurer aussi par le rang effectif de `[c_1 … c_K]` et par la similarité cosinus entre prototypes. La mesure L1 actuelle est correcte, mais elle dépend de la longueur de séquence.
10. Ouvrir une issue sur `davidanastasiu/unimer` pour poser trois questions : (a) le jeu utilisé pour sélectionner la graine et l'early stopping, (b) la forme exacte du terme KL, (c) le nombre de têtes de la référence multi-têtes.
