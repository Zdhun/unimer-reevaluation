"""Construit colab/UniMER_colab.ipynb (exécution sur Google Colab gratuit, GPU T4)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/Zdhun/unimer-reevaluation.git"
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# UniMER — calculs sur Colab (GPU T4 gratuit)

Ce notebook fait tourner sur Colab ce que le Mac ne peut pas faire. Les résultats sont écrits **au fil de l'eau sur ton Google Drive** (`MyDrive/unimer_results/`). Si la session est coupée, relance simplement toutes les cellules : les runs déjà faits sont sautés.

**Avant de commencer (une seule fois)**
1. *Exécution → Modifier le type d'exécution → GPU T4.*
2. Sur huggingface.co, accepter les licences de **Gemma 3** (google/gemma-3-4b-it, google/gemma-3-1b-it) et de **Llama 3.2** (meta-llama/Llama-3.2-3B-Instruct).
3. Dans Colab, panneau 🔑 *Secrets* : ajouter `HF_TOKEN` (un jeton *read* créé sur huggingface.co/settings/tokens), et activer l'accès pour ce notebook.

**Ce qui tourne ici**
- **Partie A — Q1 avec de plus gros backbones (gelés)** : Gemma-3-4B, Qwen2.5-3B, Llama-3.2-3B et Llama-3.2-1B sur MELD ; Gemma-4B aussi sur M3ED, EmoryNLP, AkaCE et DailyDialog (Q2). Environ 1 h 30 à 2 h par modèle.
- **Partie B — vérification avec LoRA** (Gemma-3-1B, MELD) : la perte de l'article contre l'entropie croisée simple, prototypes contre moyenne. Environ 45 min par run sur T4 : à étaler sur plusieurs sessions.

Le quota gratuit est d'environ quelques heures de GPU par jour : chaque cellule peut être interrompue puis relancée sans rien perdre.
""")

code(r"""
# 1. Drive, dépôt, dépendances
from google.colab import drive, userdata
import os, subprocess, sys
drive.mount("/content/drive")
OUT = "/content/drive/MyDrive/unimer_results"
os.makedirs(OUT, exist_ok=True)
REPO_DIR = "/content/unimer-reevaluation"
if not os.path.exists(REPO_DIR):
    !git clone -q {REPO} {REPO_DIR}
else:
    !git -C {REPO_DIR} pull -q
%cd {REPO_DIR}
!pip -q install "transformers==5.24.1" "peft==0.22.0" "accelerate==1.16.0" "huggingface_hub==2.4.0" tabulate
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
!nvidia-smi --query-gpu=name,memory.total --format=csv
""".replace("{REPO}", REPO))

code(r"""
# 1b. Vérification de l'accès Hugging Face (modèles à licence)
from huggingface_hub import HfApi, whoami
ACCESS = set()
try:
    print("Connecté à Hugging Face :", whoami()["name"])
except Exception as e:
    print("⚠️ Jeton HF_TOKEN refusé :", repr(e)[:200])
for m in ["google/gemma-3-1b-it", "google/gemma-3-4b-it", "meta-llama/Llama-3.2-3B-Instruct",
          "meta-llama/Llama-3.2-1B-Instruct", "Qwen/Qwen2.5-3B-Instruct"]:
    try:
        HfApi().auth_check(m)
        ACCESS.add(m)
        print("OK      ", m)
    except Exception as e:
        print("REFUSÉ  ", m, "→ accepter la licence sur huggingface.co/" + m, "|", type(e).__name__)
""")

code(r"""
# 2. Données (téléchargées depuis les sources officielles, jamais redistribuées)
if not os.path.exists("data/processed/meld/train.jsonl"):
    !bash scripts/data/download.sh && python -I scripts/data/build_processed.py | tail -3
!ls data/processed
""")

md(r"""
## Partie A — gros backbones gelés (Q1, et Q2 pour Gemma-4B)

Pour chaque modèle : extraction des états cachés (cache local, effacé ensuite pour libérer le disque), puis entraînement des têtes avec `scripts/tierA_driver.py`. Le dtype est choisi automatiquement (fp16 au-dessus de ~2 milliards de paramètres sur T4) ; en cas de dépassement numérique, on repasse en bf16.
""")

code(r"""
import shutil
PLAN = [  # (modèle HF, jeux à extraire, phases du pilote)
    ("google/gemma-3-4b-it",             "meld",                                 "1"),
    ("Qwen/Qwen2.5-3B-Instruct",         "meld",                                 "1"),
    ("meta-llama/Llama-3.2-3B-Instruct", "meld",                                 "1"),
    ("meta-llama/Llama-3.2-1B-Instruct", "meld",                                 "1"),
]

def sh(cmd):
    # Lance une commande ; en cas d'échec, affiche la fin de la sortie d'erreur.
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    lines = [l for l in (r.stdout + r.stderr).splitlines() if "Warning" not in l and "warn(" not in l]
    print("\n".join(lines[-(25 if r.returncode else 4):]), flush=True)
    return r.returncode

for hf, datasets, phases in PLAN:
    short = hf.split("/")[-1]
    if hf not in ACCESS:
        print(f"⏭  {hf} : pas d'accès (licence non acceptée ou jeton refusé), modèle sauté")
        continue
    for d in datasets.split():
        extra = "--max-train 20000" if d == "dailydialog" else ""
        if sh(f"python -m unimer_repro.cache_features --model {hf} --dataset {d} --dtype auto --bs 8 {extra}"):
            sh(f"python -m unimer_repro.cache_features --model {hf} --dataset {d} --dtype bf16 --bs 8 {extra}")
    sh(f"python scripts/tierA_driver.py --models {short} --phases {phases} --fast --no-wait --out {OUT}/tierA")
    shutil.rmtree(f"cache/features/{short}", ignore_errors=True)
""")

md(r"""
## Partie B — vérification avec LoRA (Gemma-3-1B, MELD)

Question : les conclusions obtenues avec le backbone gelé (effet du pooling, effet de la perte) tiennent-elles quand le backbone est adapté par LoRA, comme dans l'article ?

Configuration : LoRA r = 64 sur toutes les projections, 1 époque, contexte de 10 énoncés (192 tokens, troncature à gauche), fp32, sélection sur le dev. Les runs sont ordonnés graine par graine, pour qu'une grille interrompue reste équilibrée.
""")

code(r"""
# Chronométrage rapide (480 exemples) : donne la durée d'un run complet ≈ temps × 21
sh("python -m unimer_repro.train_full --model google/gemma-3-1b-it --dataset meld --pooling prototype --seed 0 "
   "--context 10 --max-len 192 --dtype fp32 --grad-ckpt --max-train 480 --eval-every 1000 --out /content/tmp_timing")
""")

code(r"""
import itertools
LOSSES = {"unimer": "", "ce": "--no-class-weights --smoothing 0 --lambda-kl 0"}
for seed, pool, loss in itertools.product([42, 123, 456], ["prototype", "mean"], ["unimer", "ce"]):
    out = f"{OUT}/lora_gemma1b"
    target = f"{out}/{loss}_meld_gemma-3-1b-it_{pool}_s{seed}.json"
    if os.path.exists(target):
        continue
    sh(f"python -m unimer_repro.train_full --model google/gemma-3-1b-it --dataset meld --pooling {pool} "
       f"--seed {seed} --context 10 --max-len 192 --dtype fp32 --grad-ckpt --eval-every 20 "
       f"{LOSSES[loss]} --tag {loss}_ --out {out}")
""")

md(r"""
## Récupérer les résultats

Les fichiers sont dans `MyDrive/unimer_results/`. Télécharge le dossier (ou partage-le) : côté Mac, on les copie dans `results/tierA/` et `results/lora_gemma1b/`, puis on régénère le notebook de présentation.
""")

nb = nbf.v4.new_notebook(cells=C, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                            "accelerator": "GPU", "colab": {"gpuType": "T4"}})
(ROOT / "colab").mkdir(exist_ok=True)
nbf.write(nb, ROOT / "colab" / "UniMER_colab.ipynb")
print("écrit : colab/UniMER_colab.ipynb")
