"""Normalise les jeux d'émotions vers un schéma JSONL commun.

Usage (depuis la racine du projet) :
    .venv/bin/python -I scripts/data/build_processed.py

Entrée  : data/raw/<jeu>/...   (téléchargés par scripts/data/download.sh)
Sortie  : data/processed/<jeu>/{train,dev,test}.jsonl  + data/processed/STATS.md

Schéma : dataset, split, dialogue_id, utt_idx, speaker, text, label (Ekman-7 ou null),
         label_orig, lang, + champs démographiques éventuels (speaker_gender, speaker_age, ...).
Aucun script des dépôts téléchargés n'est exécuté ; on ne lit que des CSV/JSON/TSV/Parquet.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
EKMAN = ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]
SPLITS = ["train", "dev", "test"]


def write(name: str, rows_by_split: dict[str, list[dict]]):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    for s, rows in rows_by_split.items():
        with open(d / f"{s}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


def nat_key(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(s))]


# ---------------------------------------------------------------- MELD (EN)
def meld():
    m = {"train": "train", "dev": "dev", "test": "test"}
    out = {}
    for s, f in m.items():
        df = pd.read_csv(RAW / "meld" / f"{f}_sent_emo.csv", encoding="utf-8")
        df = df.sort_values(["Dialogue_ID", "Utterance_ID"])
        out[s] = [dict(dataset="meld", split=s, dialogue_id=f"{s}_{r.Dialogue_ID}", utt_idx=int(r.Utterance_ID),
                       speaker=str(r.Speaker), text=str(r.Utterance).replace("\u0092", "'").replace("\u0091", "'"),
                       label=r.Emotion, label_orig=r.Emotion, lang="en", sentiment=r.Sentiment,
                       season=int(r.Season), episode=int(r.Episode)) for r in df.itertuples()]
    write("meld", out)
    return out


# ---------------------------------------------------------------- M3ED (ZH)
M3ED_MAP = {"Neutral": "neutral", "Happy": "joy", "Surprise": "surprise", "Anger": "anger",
            "Sad": "sadness", "Disgust": "disgust", "Fear": "fear"}


def m3ed():
    ann = json.loads((RAW / "m3ed" / "repo" / "annotation.json").read_text(encoding="utf-8"))
    lists = {s: (RAW / "m3ed" / "repo" / "splitInfo" / f"movie_list_{f}.txt").read_text().split()
             for s, f in [("train", "train"), ("dev", "val"), ("test", "test")]}
    movie2split = {mv: s for s, mvs in lists.items() for mv in mvs}
    rows = []  # ordre chronologique : ordre du fichier pour les séries, puis épisode/dialogue et énoncé (tri naturel)
    for movie, dialogs in ann.items():
        for dlg in sorted(dialogs, key=nat_key):
            info = dialogs[dlg]
            spk = info["SpeakerInfo"]
            for k, (uid, u) in enumerate(sorted(info["Dialog"].items(), key=lambda kv: nat_key(kv[0]))):
                e = u["EmoAnnotation"]
                p = spk.get(u["Speaker"], {})
                rows.append(dict(dataset="m3ed", split=None, dialogue_id=dlg, utt_idx=k, speaker=p.get("Name", u["Speaker"]),
                                 text=u["Text"], label=M3ED_MAP.get(e["final_main_emo"]), label_orig=e["final_main_emo"],
                                 label_multi=e["final_mul_emo"], lang="zh", movie=movie,
                                 speaker_gender=p.get("Gender"), speaker_age=p.get("Age"),
                                 official_split=movie2split.get(movie)))
    official = {s: [dict(r, split=s) for r in rows if r["official_split"] == s] for s in SPLITS}
    write("m3ed", official)
    # Découpage « chronologique 70/15/15 » de l'article (sec. 4.1) : la description est minimale.
    # Notre lecture : coupure au niveau de l'énoncé dans l'ordre du fichier, floor(0.70 N) / floor(0.15 N) / reste.
    # Elle redonne exactement les totaux de l'article (17114/3667/3668), pas les effectifs par classe (voir STATS.md).
    n = len(rows)
    a, b = int(0.70 * n), int(0.70 * n) + int(0.15 * n)
    chrono = {"train": rows[:a], "dev": rows[a:b], "test": rows[b:]}
    chrono = {s: [dict(r, split=s) for r in rs] for s, rs in chrono.items()}
    write("m3ed_chrono", chrono)
    straddle = len({r["dialogue_id"] for r in rows[a - 1:a + 1]}) == 1 or len({r["dialogue_id"] for r in rows[b - 1:b + 1]}) == 1
    return official, chrono, straddle


# ---------------------------------------------------------------- AkaCE (Akan)
AKA_MAP = {"Neutral": "neutral", "Joy": "joy", "Happy": "joy", "Surprise": "surprise", "Anger": "anger",
           "Sadness": "sadness", "Disgust": "disgust", "Fear": "fear"}


def akace():
    df = pd.read_csv(RAW / "akace" / "repo" / "Akan Speech Emotion Dataset cleaned.csv", encoding="utf-8")
    info = {"n_raw": len(df), "split_values": df["split"].value_counts(dropna=False).to_dict(),
            "split1_values": df["split1"].value_counts(dropna=False).to_dict(),
            "emotion_values": df["Emotion"].value_counts(dropna=False).to_dict()}
    out = {s: [] for s in SPLITS}
    smap = {"train": "train", "dev": "dev", "val": "dev", "validation": "dev", "test": "test"}
    dropped = Counter()
    for r in df.itertuples():
        s = smap.get(str(r.split).strip().lower())  # colonne `split` : son dev colle à l'article pour 5/7 classes
        lab = AKA_MAP.get(str(r.Emotion).strip())
        if s is None or lab is None or not isinstance(r.Utterance, str) or not r.Utterance.strip():
            dropped[(str(r.split), str(r.Emotion), isinstance(r.Utterance, str))] += 1
            continue
        g = re.search(r"\b(man|woman|boy|girl|male|female)\b", str(r.Speaker).lower())
        gender = None if not g else ("male" if g.group(1) in ("man", "boy", "male") else "female")
        out[s].append(dict(dataset="akace", split=s, dialogue_id=f"{r._1}_{r._7}", utt_idx=int(r._2) if pd.notna(r._2) else -1,
                           speaker=str(r.Speaker), text=r.Utterance.strip(), label=lab, label_orig=r.Emotion,
                           lang="ak", movie=str(r._3), speaker_gender=gender, split1=str(r.split1)))
    for s in out:
        out[s].sort(key=lambda x: (nat_key(x["dialogue_id"]), x["utt_idx"]))
    # utt_idx = « Sentence No » (rang dans le film) ; on le ré-indexe en position dans le dialogue
    for s in out:
        pos = defaultdict(int)
        for x in out[s]:
            x["utt_idx"] = pos[x["dialogue_id"]]
            pos[x["dialogue_id"]] += 1
    write("akace", out)
    info["dropped"] = sum(dropped.values())
    info["dropped_detail"] = {str(k): v for k, v in dropped.most_common(10)}
    return out, info


# ---------------------------------------------------------------- DailyDialog (EN)
DD_MAP = {0: "neutral", 1: "anger", 2: "disgust", 3: "fear", 4: "joy", 5: "sadness", 6: "surprise"}
DD_ORIG = {0: "no emotion", 1: "anger", 2: "disgust", 3: "fear", 4: "happiness", 5: "sadness", 6: "surprise"}


def dailydialog():
    out, seen, overlap = {}, {}, Counter()
    for s, f in [("train", "train"), ("dev", "validation"), ("test", "test")]:
        df = pd.read_parquet(RAW / "dailydialog" / f"{f}.parquet")
        rows = []
        for i, r in enumerate(df.itertuples()):
            key = " ".join(t.strip() for t in r.dialog)
            if key in seen and seen[key] != s:
                overlap[(seen[key], s)] += 1
            seen.setdefault(key, s)
            for k, (t, e) in enumerate(zip(r.dialog, r.emotion)):
                rows.append(dict(dataset="dailydialog", split=s, dialogue_id=f"{s}_{i}", utt_idx=k, speaker="AB"[k % 2],
                                 text=t.strip(), label=DD_MAP[int(e)], label_orig=DD_ORIG[int(e)], lang="en"))
        out[s] = rows
    write("dailydialog", out)
    return out, {str(k): v for k, v in overlap.items()}


# ---------------------------------------------------------------- EmoryNLP (EN)
EMORY_MAP = {"Neutral": "neutral", "Joyful": "joy", "Mad": "anger", "Sad": "sadness", "Scared": "fear",
             "Peaceful": None, "Powerful": None}


def emorynlp():
    out = {}
    for s, f in [("train", "trn"), ("dev", "dev"), ("test", "tst")]:
        d = json.loads((RAW / "emorynlp" / "repo" / "json" / f"emotion-detection-{f}.json").read_text())
        rows = []
        for ep in d["episodes"]:
            for sc in ep["scenes"]:
                for k, u in enumerate(sc["utterances"]):
                    rows.append(dict(dataset="emorynlp", split=s, dialogue_id=sc["scene_id"], utt_idx=k,
                                     speaker=", ".join(u["speakers"]), text=u["transcript"],
                                     label=EMORY_MAP[u["emotion"]], label_orig=u["emotion"], lang="en"))
        out[s] = rows
    write("emorynlp", out)
    return out


# ---------------------------------------------------------------- GoEmotions (EN, Reddit)
def goemotions():
    g = RAW / "goemotions"
    names = g.joinpath("emotions.txt").read_text().split()
    fine2ek = {f: ek for ek, fs in json.loads(g.joinpath("ekman_mapping.json").read_text()).items() for f in fs}
    fine2ek["neutral"] = "neutral"
    out, multi = {}, Counter()
    for s, f in [("train", "train"), ("dev", "dev"), ("test", "test")]:
        df = pd.read_csv(g / f"{f}.tsv", sep="\t", header=None, names=["text", "labels", "id"], quoting=3)
        rows = []
        for r in df.itertuples():
            fine = [names[int(i)] for i in str(r.labels).split(",")]
            eks = sorted({fine2ek[x] for x in fine})
            lab = eks[0] if len(eks) == 1 else None  # étiquette unique seulement ; sinon null
            if lab is None:
                multi[s] += 1
            rows.append(dict(dataset="goemotions", split=s, dialogue_id=r.id, utt_idx=0, speaker=None, text=r.text,
                             label=lab, label_orig=",".join(fine), label_ekman_multi=",".join(eks), lang="en"))
        out[s] = rows
    write("goemotions", out)
    return out, dict(multi)


# ---------------------------------------------------------------- CREMA-D (métadonnées uniquement)
CREMA_SENT = {"IEO": "It's eleven o'clock.", "TIE": "That is exactly what happened.", "IOM": "I'm on my way to the meeting.",
              "IWW": "I wonder what this is about.", "TAI": "The airplane is almost full.", "MTI": "Maybe tomorrow it will be cold.",
              "IWL": "I would like a new alarm clock.", "ITH": "I think I have a doctor's appointment.", "DFA": "Don't forget a jacket.",
              "ITS": "I think I've seen this before.", "TSI": "The surface is slick.", "WSI": "We'll stop in a couple of minutes."}
CREMA_EMO = {"ANG": "anger", "DIS": "disgust", "FEA": "fear", "HAP": "joy", "NEU": "neutral", "SAD": "sadness"}
CREMA_VOTE = {"A": "anger", "D": "disgust", "F": "fear", "H": "joy", "N": "neutral", "S": "sadness"}


def cremad():
    c = RAW / "cremad"
    demo = pd.read_csv(c / "VideoDemographics.csv").set_index("ActorID")
    files = pd.read_csv(c / "SentenceFilenames.csv")["Filename"].tolist()
    summ = pd.read_csv(c / "summaryTable.csv").set_index("FileName")
    # Découpage indépendant du locuteur (aucun découpage officiel) : acteurs tirés au hasard, graine 42, 70/15/15.
    actors = sorted(demo.index.tolist())
    random.Random(42).shuffle(actors)
    a, b = int(0.70 * len(actors)), int(0.85 * len(actors))
    a2s = {x: ("train" if i < a else "dev" if i < b else "test") for i, x in enumerate(actors)}
    out = {s: [] for s in SPLITS}
    for fn in files:
        actor, sent, emo, lvl = fn.split("_")
        actor = int(actor)
        d = demo.loc[actor]
        sm = summ.loc[fn] if fn in summ.index else None

        def vote(col):
            if sm is None or pd.isna(sm[col]):
                return None
            v = str(sm[col]).split(":")
            return CREMA_VOTE.get(v[0]) if len(v) == 1 else None

        out[a2s[actor]].append(dict(dataset="cremad", split=a2s[actor], dialogue_id=fn, utt_idx=0, speaker=str(actor),
                                    text=CREMA_SENT[sent], label=CREMA_EMO[emo], label_orig=emo, lang="en",
                                    intensity=lvl, speaker_age=int(d.Age), speaker_gender=d.Sex.lower(),
                                    speaker_race=d.Race, speaker_ethnicity=d.Ethnicity,
                                    perceived_voice=vote("VoiceVote"), perceived_face=vote("FaceVote"),
                                    perceived_av=vote("MultiModalVote"), media_file=fn))
    write("cremad", out)
    return out, demo


# ---------------------------------------------------------------- Statistiques
PAPER = {  # Tableau 2 de l'article (train, dev, test) par classe
    "meld": {"neutral": (4710, 470, 1256), "joy": (1743, 163, 402), "surprise": (1205, 150, 281), "anger": (1109, 153, 345),
             "sadness": (683, 111, 208), "disgust": (271, 22, 68), "fear": (268, 40, 50)},
    "m3ed_chrono": {"neutral": (6821, 1462, 1463), "anger": (2576, 552, 553), "joy": (2199, 471, 472), "sadness": (2028, 435, 435),
                    "surprise": (1542, 331, 331), "disgust": (1299, 278, 279), "fear": (649, 138, 135)},
    "akace": {"neutral": (1945, 452, 411), "anger": (614, 113, 177), "sadness": (570, 58, 128), "joy": (390, 73, 68),
              "surprise": (210, 95, 26), "fear": (93, 15, 16), "disgust": (86, 15, 11)},
}
META = {
    "meld": ("EN", "GPL-3.0", "https://github.com/declare-lab/MELD"),
    "m3ed": ("ZH", "termes de diffusion d'origine (recherche)", "https://github.com/aim3-ruc/RUCM3ED"),
    "m3ed_chrono": ("ZH", "idem M3ED", "https://github.com/aim3-ruc/RUCM3ED"),
    "akace": ("Akan (Twi)", "licence AkaCE : non commerciale, **redistribution interdite** (même transformée)", "https://github.com/sasudavid/AkaCE"),
    "dailydialog": ("EN", "CC BY-NC-SA 4.0", "http://yanran.li/dailydialog (copie Parquet : huggingface.co/datasets/li2017dailydialog/daily_dialog, refs/convert/parquet)"),
    "emorynlp": ("EN", "Apache-2.0", "https://github.com/emorynlp/emotion-detection"),
    "goemotions": ("EN", "CC BY 4.0", "https://github.com/google-research/google-research/tree/master/goemotions"),
    "cremad": ("EN (12 phrases fixes)", "ODbL 1.0 / DbCL 1.0", "https://github.com/CheyneyComputerScience/CREMA-D"),
}


def stats_table(name, data):
    lines = []
    cnt = {s: Counter(r["label"] for r in data[s]) for s in SPLITS}
    tot = Counter()
    for s in SPLITS:
        tot.update(cnt[s])
    labs = [l for l in EKMAN if tot[l] > 0] + ([None] if tot[None] else [])
    paper = PAPER.get(name)
    hdr = "| Classe | Train | Dev | Test | Total | % |" + (" Article (train/dev/test) | Écart total |" if paper else "")
    lines += [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    N = sum(tot.values())
    for l in labs:
        row = f"| {l or '*(null, non mappable)*'} | {cnt['train'][l]} | {cnt['dev'][l]} | {cnt['test'][l]} | {tot[l]} | {100 * tot[l] / N:.1f} |"
        if paper:
            p = paper.get(l)
            row += f" {'/'.join(map(str, p))} | {tot[l] - sum(p):+d} |" if p else " – | – |"
        lines.append(row)
    lines.append(f"| **Total** | {len(data['train'])} | {len(data['dev'])} | {len(data['test'])} | {N} | |" +
                 (f" {'/'.join(str(sum(v[i] for v in paper.values())) for i in range(3))} | |" if paper else ""))
    ek = [tot[l] for l in EKMAN if tot[l] > 0]
    ndlg = len({r["dialogue_id"] for s in SPLITS for r in data[s]})
    lines.append("")
    lines.append(f"Ratio de déséquilibre (max/min, classes Ekman présentes, tous splits) : **{max(ek) / min(ek):.1f}:1** ; "
                 f"train seul : {max(cnt['train'][l] for l in EKMAN if tot[l]) / max(1, min(cnt['train'][l] for l in EKMAN if tot[l])):.1f}:1 ; "
                 f"dialogues/unités : {ndlg}")
    return "\n".join(lines)


def main():
    res = {}
    res["meld"] = meld()
    m3_off, m3_chr, m3_straddle = m3ed()
    res["m3ed"], res["m3ed_chrono"] = m3_off, m3_chr
    res["akace"], aka_info = akace()
    res["dailydialog"], dd_overlap = dailydialog()
    res["emorynlp"] = emorynlp()
    res["goemotions"], ge_multi = goemotions()
    res["cremad"], crema_demo = cremad()

    md = ["# Statistiques des jeux normalisés", "",
          "Généré par `scripts/data/build_processed.py` (ne pas éditer à la main). Schéma JSONL : "
          "`dataset, split, dialogue_id, utt_idx, speaker, text, label, label_orig, lang` + champs spécifiques.",
          "Étiquettes Ekman-7 : " + ", ".join(EKMAN) + ". `label = null` = non mappable vers Ekman (à exclure ou traiter à part).", ""]
    for name, data in res.items():
        lang, lic, url = META[name]
        md += [f"## {name}", "", f"- Langue : {lang} — Licence : {lic}", f"- Source : {url}", "", stats_table(name, data), ""]
        if name == "m3ed":
            md += ["- Découpage **officiel** (par série, `splitInfo/movie_list_{train,val,test}.txt`).",
                   "- Étiquette = `final_main_emo` ; `label_multi` = `final_mul_emo`. Métadonnées locuteur **âge (young/mid/old) et genre** disponibles "
                   "(`SpeakerInfo`) — contrairement à ce qu'affirme la section Limitations de l'article.", ""]
        if name == "m3ed_chrono":
            md += ["- Reconstruction du découpage « chronologique 70/15/15 » de l'article : coupure au niveau de l'énoncé, ordre du fichier "
                   "`annotation.json` (séries) puis tri naturel dialogue/énoncé, floor(0,70N)/floor(0,15N)/reste. Les **totaux** "
                   "17114/3667/3668 sont retrouvés exactement, **pas les effectifs par classe**.",
                   f"- Un dialogue est coupé à une frontière de split : {'oui' if m3_straddle else 'non'} (fuite de contexte possible).", ""]
        if name == "akace":
            md += [f"- Fichier `Akan Speech Emotion Dataset cleaned.csv` : {aka_info['n_raw']} lignes ; colonne `split` utilisée "
                   f"(valeurs : {aka_info['split_values']}) ; découpage alternatif `split1` (valeurs : {aka_info['split1_values']}) conservé dans le champ `split1`. "
                   "Le dev de l'article coïncide avec `split`=val pour Anger 113, Sadness 58, Joy 73, Surprise 95, Fear 15, mais pas pour Neutral/Disgust ; "
                   "son test Disgust=11 coïncide avec `split1` : le découpage exact de l'article n'est pas reconstructible depuis le CSV public.",
                   f"- Lignes écartées (split ou émotion invalide, texte vide) : {aka_info['dropped']} — détail : {aka_info['dropped_detail']}",
                   f"- Étiquettes brutes : {aka_info['emotion_values']}",
                   "- `speaker_gender` déduit du champ `Speaker` (ex. « Speaker one man »).",
                   "- ⚠️ Licence : ne pas redistribuer `data/processed/akace/` (ni dans un dépôt public, ni en annexe).", ""]
        if name == "dailydialog":
            md += [f"- Dialogues identiques présents dans deux splits (fuite connue de DailyDialog) : {dd_overlap or 'aucun détecté'}.",
                   "- « no emotion » → neutral ; « happiness » → joy. Locuteurs A/B alternés (pas d'identité).", ""]
        if name == "emorynlp":
            md += ["- Taxonomie Willcox à 7 classes : Joyful→joy, Mad→anger, Sad→sadness, Scared→fear, Neutral→neutral ; "
                   "**Peaceful et Powerful → null** (pas d'équivalent Ekman) ; pas de surprise ni de dégoût.", ""]
        if name == "goemotions":
            md += [f"- Mapping Ekman officiel (`ekman_mapping.json`). Exemples multi-classes après mapping → `label=null` : {ge_multi}. "
                   "Pas de dialogue (commentaires Reddit isolés).", ""]
        if name == "cremad":
            demo = crema_demo
            md += ["- **Métadonnées seulement** (pas de médias) : `text` = l'une des 12 phrases fixes, donc le texte ne porte pas l'émotion ; "
                   "les médias (audio/vidéo, ~7,5 Go via git-lfs) restent à télécharger pour la piste « description multimodale ».",
                   "- Découpage **indépendant du locuteur** créé ici (aucun découpage officiel) : acteurs mélangés (graine 42), 70/15/15.",
                   "- Pas de surprise (6 classes). `perceived_{voice,face,av}` = vote majoritaire des annotateurs (null si égalité).",
                   f"- Acteurs : {len(demo)} — Sexe : {demo.Sex.value_counts().to_dict()} — Race : {demo.Race.value_counts().to_dict()} — "
                   f"Ethnicité : {demo.Ethnicity.value_counts().to_dict()} — Âge : {demo.Age.min()}–{demo.Age.max()} (médiane {int(demo.Age.median())}).", ""]
    md += ["## IEMOCAP (non téléchargé)", "",
           "- Licence requise : formulaire sur https://sail.usc.edu/iemocap/iemocap_release.htm (signature d'un accord, réponse de l'USC SAIL "
           "en général sous quelques jours à semaines, adresse institutionnelle exigée).",
           "- Contenu utile : 10 acteurs (5 F / 5 H, 5 sessions), transcriptions, étiquettes catégorielles (dont excited/frustrated à fusionner "
           "ou exclure pour Ekman). Genre du locuteur déductible de l'identifiant (Ses0xF/M).", "",
           "## Écarts avec le Tableau 2 de l'article", "",
           "- **MELD** : effectifs identiques (voir colonne « Écart »).",
           "- **M3ED** : les totaux (24 449 énoncés, 990 dialogues) concordent, mais la **répartition par classe ne correspond à aucune** des "
           "lectures testées des annotations officielles (`final_main_emo`, 1re étiquette de `final_mul_emo`, chaque annotateur). "
           "Avec `final_main_emo`, Fear = 395 (article : 922), Anger = 5 234 (article : 3 681), Surprise = 1 051 (article : 2 204) ; "
           "le ratio de déséquilibre réel est ≈ 25:1, pas 11:1. Cela fragilise l'argument « gains qui croissent avec le déséquilibre » "
           "(M3ED serait aussi déséquilibré qu'AkaCE). À vérifier dans le code officiel (agent E).",
           "- **AkaCE** : voir la colonne « Écart » ; l'article annonce 5 566 énoncés après retrait de 596 invalides.", ""]
    (OUT / "STATS.md").write_text("\n".join(md), encoding="utf-8")
    print((OUT / "STATS.md").read_text())


if __name__ == "__main__":
    main()
