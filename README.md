# Réévaluation d'UniMER (pooling par prototypes de classe pour la reconnaissance d'émotions)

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

## Calculs sur Colab

[`colab/UniMER_colab.ipynb`](colab/UniMER_colab.ipynb) : gros backbones gelés (Gemma-3-4B, Qwen2.5-3B, Llama-3.2) et vérification LoRA (Gemma-3-1B), sur GPU T4 gratuit, résultats sur Google Drive.
