# Réévaluation d'UniMER (pooling par prototypes de classe pour la reconnaissance d'émotions)
Clément Morin - Victor Mazloum - Bastian Martin Dereuddre

**Point d'entrée unique : [`UniMER_reevaluation.ipynb`](UniMER_reevaluation.ipynb)** — tout le travail, figures et tableaux recalculés depuis `results/`. Le §0 résume les verdicts et les chiffres clés.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/jupyter nbconvert --to notebook --execute --inplace UniMER_reevaluation.ipynb   # < 1 min, CPU
```

Le notebook s'exécute sur un simple clone, **sans** données ni caches : ce qui en dépend est versionné sous forme agrégée dans `results/public/` (groupes démographiques du test, scores AkaCE sans étiquettes) et `paper/figs/numbers.json`. Pour régénérer ces fichiers : `python analysis/export_public.py`.

- `unimer_repro/` : code (données, poolings, pertes, entraînement LoRA, niveau gelé)
- `scripts/` : téléchargement/normalisation des données, files d'expériences
- `analysis/` : agrégations et tests statistiques
- `results/` : sorties des runs (prédictions de test, historiques)
- `paper/` : papier intermédiaire (LaTeX, style ACL) et figures
- `PLAN_ACL.md` : plan de recherche

Les jeux de données ne sont **pas** inclus (licences, notamment AkaCE : redistribution interdite) ; voir `scripts/data/`.

## Relancer les expériences (GPU NVIDIA)

Testé sur Mac M1 (MPS) ; le code choisit tout seul `cuda`, puis `mps`, puis `cpu`. Les scripts sont en bash : sous Windows, passer par **WSL2** (Ubuntu), où la carte NVIDIA est visible.

```bash
# 1. Environnement (sous Linux/WSL2, le torch de PyPI inclut CUDA)
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
.venv/bin/hf auth login          # Gemma est « gated » : accepter la licence sur huggingface.co au préalable

# 2. Données (≈ 100 Mo, sources publiques ; respecter les licences, AkaCE n'est pas redistribuable)
bash scripts/data/download.sh
.venv/bin/python -I scripts/data/build_processed.py

# 3. Features des backbones gelés (≈ 28 Go pour 5 backbones × 5 jeux ; reprend là où elle s'est arrêtée)
bash scripts/tierA_extract.sh
#    ou un seul couple :
.venv/bin/python -m unimer_repro.cache_features --model google/gemma-3-1b-it --dataset meld --dtype auto

# 4. Entraînement des têtes (quelques secondes à une minute par run)
.venv/bin/python scripts/tierA_driver.py                  # grille principale ; --extra, --extra2 : §9
.venv/bin/python -m unimer_repro.train_heads --model gemma-3-1b-it --dataset meld \
    --pooling multihead --loss ce --seed 42               # un run isolé (options : --help)

# 5. Mettre à jour le notebook avec les nouveaux runs
.venv/bin/python scripts/build_notebook.py
.venv/bin/jupyter nbconvert --to notebook --execute --inplace UniMER_reevaluation.ipynb
```

- **Résultats** : un JSON par run dans `results/tierA/<backbone>/<jeu>/<pooling>_<perte>_s<graine>.json`, avec prédictions et logits de test ; un run déjà présent n'est pas relancé. Le notebook prend en compte automatiquement tout nouveau backbone ou jeu.
- **Options utiles de `train_heads`** : `--pooling` (`mean`, `meanmlp`, `last`, `single`, `multihead`, `prototype`, `anchored`), `--loss` (`unimer`, `ce`, `wce`, `la`), `--beta`, `--mlp-hidden`, `--train-group speaker_gender=female` (Q3), `--train-n` (sous-échantillon du train, courbes d'apprentissage), `--out` (dossier séparé pour ne pas mêler une nouvelle hypothèse à la grille).
- **Nouvelle hypothèse** : un nouveau pooling s'ajoute dans `POOLINGS` (`unimer_repro/train_heads.py`, ou `EXT_POOLINGS` dans `unimer_repro/model_ext.py`) ; une nouvelle perte dans `run()` du même fichier ; une nouvelle file de runs dans `scripts/tierA_driver.py` (voir `jobs_extra2`).
- **LoRA** (fine-tuning complet du backbone) : `bash scripts/run_meld_full.sh <époques> [graines]` (`unimer_repro/train_full.py`). Sur une RTX 40xx, `--dtype bf16` est plus rapide que le `fp32` utilisé sur Mac.
- **Mémoire (12 Go de VRAM)** : extraction possible jusqu'à ≈ 4B paramètres en fp16 (`--dtype auto` choisit) ; au-delà, il faudrait une quantification 4 bits (non implémentée). Les features d'un couple backbone × jeu (≤ 4 Go) sont chargées en entier sur le GPU.
- **Reproductibilité** : un run donne le même résultat seul ou dans la file. D'une machine à l'autre (MPS contre CUDA), les chiffres d'un run peuvent varier légèrement : comparer des moyennes sur graines, pas des runs isolés.

## Calculs sur Colab

[`colab/UniMER_colab.ipynb`](colab/UniMER_colab.ipynb) : gros backbones gelés (Gemma-3-4B, Qwen2.5-3B, Llama-3.2) et vérification LoRA (Gemma-3-1B), sur GPU T4 gratuit, résultats sur Google Drive.
