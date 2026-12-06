"""Pilote du niveau A : construit la grille Q1/Q2/Q3 par ordre de priorité et lance chaque run
dès que le cache (modèle, jeu) est prêt. Relançable : les runs déjà faits sont sautés.

    .venv/bin/python scripts/tierA_driver.py            # tourne jusqu'à la fin de la grille
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from unimer_repro.cache_features import CACHE  # noqa: E402
from unimer_repro.train_heads import out_path, parser, run  # noqa: E402

SEEDS = [42, 123, 456, 789, 2024]
ALL = ["gemma-3-270m-it", "Qwen2.5-0.5B-Instruct", "gemma-3-1b-it", "Qwen2.5-1.5B-Instruct",
       "xlm-roberta-large", "gemma-3-4b-it", "Qwen2.5-3B-Instruct", "Llama-3.2-1B-Instruct",
       "Llama-3.2-3B-Instruct"]   # 4B/3B et Llama : extraits sur Colab
CORE = ["gemma-3-270m-it", "gemma-3-1b-it", "Qwen2.5-1.5B-Instruct", "xlm-roberta-large"]


def jobs():
    J = []
    # Phase 1 (Q1) : MELD, tous les backbones, 4 poolings × 2 pertes.
    for m in ALL:
        for p in ["mean", "meanmlp", "single", "multihead", "prototype"]:
            for l in ["unimer", "ce"]:
                J += [(1, m, "meld", f"--pooling {p} --loss {l} --seed {s}") for s in SEEDS]
    # Phase 1b : ablation de la perte et poolings supplémentaires sur 3 backbones.
    for m in ["gemma-3-270m-it", "gemma-3-1b-it", "Qwen2.5-1.5B-Instruct"]:
        for p, l in [("prototype", "wce"), ("prototype", "la"), ("mean", "la"), ("multihead", "la"),
                     ("anchored", "unimer"), ("anchored", "ce"), ("last", "ce"), ("last", "unimer")]:
            J += [(1.5, m, "meld", f"--pooling {p} --loss {l} --seed {s}") for s in SEEDS]
    # Phase 2 (Q2) : autres jeux, backbones principaux.
    for d in ["m3ed", "emorynlp", "akace", "dailydialog"]:
        for m in CORE + ["gemma-3-4b-it"]:
            for p in ["meanmlp", "multihead", "prototype"]:
                for l in ["unimer", "ce", "la"]:
                    J += [(2, m, d, f"--pooling {p} --loss {l} --seed {s}") for s in SEEDS]
    # Phase 3 (Q3) : entraînement par groupe, à effectif égal (M3ED : genre et âge ; MELD : genre).
    for m in ["gemma-3-1b-it", "Qwen2.5-1.5B-Instruct"]:
        for d, groups, n in [("m3ed", ["speaker_gender=female", "speaker_gender=male"], 8600),
                             ("m3ed", ["speaker_age=young", "speaker_age=mid"], 6200),
                             ("meld", ["speaker_gender=female", "speaker_gender=male"], 4600),
                             ("m3ed", [""], 8600), ("meld", [""], 4600)]:
            for g in groups:
                for p in ["meanmlp", "prototype"]:
                    for l in ["unimer", "ce"]:
                        for ss in range(3):
                            gg = f"--train-group {g} " if g else ""
                            J += [(3, m, d, f"{gg}--train-n {n} --subsample-seed {ss} --pooling {p} --loss {l} --seed {s}")
                                  for s in SEEDS[:2]]
    return J


def jobs_fast():
    """Grille resserrée (~3 h) : 3 graines, comparaisons décisives seulement, par ordre de priorité."""
    S3, J = SEEDS[:3], []
    for m in ["gemma-3-270m-it", "gemma-3-1b-it", "Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct",
              "xlm-roberta-large", "gemma-3-4b-it", "Qwen2.5-3B-Instruct"]:            # Q1
        for p in ["mean", "multihead", "prototype"]:
            for l in ["unimer", "ce"]:
                J += [(1, m, "meld", f"--pooling {p} --loss {l} --seed {s}") for s in S3]
    for d in ["m3ed", "emorynlp", "akace"]:                                            # Q2
        for p in ["multihead", "prototype"]:
            for l in ["unimer", "ce"]:
                J += [(2, "gemma-3-1b-it", d, f"--pooling {p} --loss {l} --seed {s}") for s in S3]
    for d, groups, n in [("m3ed", ["speaker_gender=female", "speaker_gender=male", ""], 8600),   # Q3
                         ("m3ed", ["speaker_age=young", "speaker_age=mid"], 6200),
                         ("meld", ["speaker_gender=female", "speaker_gender=male", ""], 4600)]:
        for g in groups:
            for ss in range(2):
                gg = f"--train-group {g} " if g else ""
                J += [(3, "gemma-3-1b-it", d, f"{gg}--train-n {n} --subsample-seed {ss} --pooling prototype --loss ce --seed {s}")
                      for s in S3[:2]]
    for p, l in [("prototype", "la"), ("prototype", "wce"), ("multihead", "la"), ("single", "ce"), ("single", "unimer")]:
        J += [(1.5, "gemma-3-1b-it", "meld", f"--pooling {p} --loss {l} --seed {s}") for s in S3]   # perte
    return J


def jobs_extra():
    """Questions complémentaires (3 graines), par priorité : 4 = prototypes réellement ancrés (MELD, 5 backbones) ;
    5 = Q2 sur deux backbones de plus ; 6 = DailyDialog (492:1, test extrême de l'effet du déséquilibre)."""
    S3, J = SEEDS[:3], []
    for m in ["gemma-3-270m-it", "gemma-3-1b-it", "Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct", "xlm-roberta-large"]:
        for l in ["unimer", "ce"]:
            J += [(4, m, "meld", f"--pooling anchored --loss {l} --seed {s}") for s in S3]
    for m in ["gemma-3-270m-it", "Qwen2.5-0.5B-Instruct"]:
        for d in ["emorynlp", "akace", "m3ed"]:
            for p in ["multihead", "prototype"]:
                for l in ["unimer", "ce"]:
                    J += [(5, m, d, f"--pooling {p} --loss {l} --seed {s}") for s in S3]
    for m in ["gemma-3-270m-it", "Qwen2.5-0.5B-Instruct"]:
        for p in ["multihead", "prototype"]:
            for l in ["unimer", "ce"]:
                J += [(6, m, "dailydialog", f"--pooling {p} --loss {l} --seed {s}") for s in S3]
    return J


def jobs_extra2():
    """7 = correctifs de la perte sur DailyDialog (β plus faibles, CE pondérée seule, logit adjustment) ;
    8 = contrôle à capacité égale (multi-têtes avec MLP caché 1024 ≈ paramètres des prototypes), MELD."""
    S3, J = SEEDS[:3], []
    for m in ["gemma-3-270m-it", "Qwen2.5-0.5B-Instruct"]:
        for extra in ["--loss unimer --beta 0.99", "--loss unimer --beta 0.999", "--loss wce", "--loss la"]:
            J += [(7, m, "dailydialog", f"--pooling multihead {extra} --seed {s}") for s in S3]
    for m in ["gemma-3-270m-it", "gemma-3-1b-it", "Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct", "xlm-roberta-large"]:
        for l in ["unimer", "ce"]:
            J += [(8, m, "meld", f"--pooling multihead --mlp-hidden 1024 --loss {l} --seed {s}") for s in S3]
    return J


def ready(m, d):
    return all((CACHE / m / d / s / "done").exists() for s in ["train", "dev", "test"])


def extraction_running():
    return subprocess.run(["pgrep", "-f", "tierA_extract"], capture_output=True).returncode == 0


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="", help="liste séparée par des virgules (défaut : toutes)")
    ap.add_argument("--phases", default="", help="ex. 1,1.5,2 (défaut : toutes)")
    ap.add_argument("--out", default="", help="dossier de résultats (défaut : results/tierA)")
    ap.add_argument("--no-wait", action="store_true", help="ne pas attendre une extraction en cours")
    ap.add_argument("--fast", action="store_true", help="grille resserrée (~3 h)")
    ap.add_argument("--extra", action="store_true", help="questions complémentaires (ancrage, Q2 élargi, DailyDialog)")
    ap.add_argument("--extra2", action="store_true", help="correctifs de la perte (DailyDialog) et capacité égale")
    o = ap.parse_args()
    keep_m = set(o.models.split(",")) if o.models else None
    keep_p = {float(x) for x in o.phases.split(",")} if o.phases else None
    extra = ["--out", o.out] if o.out else []
    while True:
        todo = []
        for ph, m, d, args in (jobs_extra2() if o.extra2 else jobs_extra() if o.extra else jobs_fast() if o.fast else jobs()):
            if (keep_m and m not in keep_m) or (keep_p and ph not in keep_p):
                continue
            a = parser().parse_args(["--model", m, "--dataset", d] + args.split() + extra)
            if not out_path(a).exists() and not out_path(a).with_suffix(".failed").exists():
                todo.append((ph, m, d, a))
        runnable = [t for t in todo if ready(t[1], t[2])]
        print(f"[pilote {time.strftime('%H:%M')}] restants={len(todo)} prêts={len(runnable)}", flush=True)
        if not runnable:
            if not todo or o.no_wait or not extraction_running():
                break
            time.sleep(120)
            continue
        ph0, m0, d0 = runnable[0][:3]
        for ph, m, d, a in runnable:   # un bloc (phase, modèle, jeu) à la fois, puis on recalcule
            if (ph, m, d) != (ph0, m0, d0):
                break
            try:
                run(a)
            except Exception as e:  # noqa: BLE001
                print(f"ÉCHEC {m} {d} {vars(a)} : {e!r}", flush=True)
                out_path(a).parent.mkdir(parents=True, exist_ok=True)
                out_path(a).with_suffix(".failed").write_text(repr(e))
    print("[pilote] fin", flush=True)


if __name__ == "__main__":
    main()
