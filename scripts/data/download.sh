#!/usr/bin/env bash
# Télécharge les données brutes (texte + métadonnées) dans data/raw/<jeu>/, un dossier par source.
# Aucun script des dépôts téléchargés n'est exécuté. Ensuite : .venv/bin/python -I scripts/data/build_processed.py
set -euo pipefail
cd "$(dirname "$0")/../.."
R=data/raw

mkdir -p $R/meld
for s in train dev test; do
  curl -sSfL -o $R/meld/${s}_sent_emo.csv https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/${s}_sent_emo.csv
done

clone() {  # clone partiel sans médias : $1 = dossier, $2 = dépôt, $3... = fichiers à extraire
  local d=$R/$1/repo; rm -rf "$d"; mkdir -p "$R/$1"
  GIT_TERMINAL_PROMPT=0 git clone -q --depth 1 --filter=blob:none --no-checkout "https://github.com/$2.git" "$d"
  shift 2; git -C "$d" checkout -q HEAD -- "$@"
}
clone m3ed aim3-ruc/RUCM3ED README.md annotation.json relation_annotation_release.json splitInfo
clone akace sasudavid/AkaCE README.md LICENSE.txt "Akan Speech Emotion Dataset cleaned.csv" \
      "Akan Speech Emotion Dataset with Prosody Labels Consolidated.csv"
clone emorynlp emorynlp/emotion-detection README.md LICENSE.txt json

mkdir -p $R/goemotions
G=https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data
for f in train.tsv dev.tsv test.tsv emotions.txt ekman_mapping.json; do curl -sSfL -o $R/goemotions/$f $G/$f; done

mkdir -p $R/dailydialog  # le zip d'origine (yanran.li) n'est plus servi : copie Parquet officielle du Hub
H="https://huggingface.co/datasets/li2017dailydialog/daily_dialog/resolve/refs%2Fconvert%2Fparquet/default"
for s in train validation test; do curl -sSfL -o $R/dailydialog/$s.parquet "$H/$s/0000.parquet"; done

mkdir -p $R/cremad  # métadonnées seulement (médias ~7,5 Go via git-lfs, non téléchargés)
C=https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/master
for f in VideoDemographics.csv SentenceFilenames.csv processedResults/summaryTable.csv README.md LICENSE.txt; do
  curl -sSfL -o $R/cremad/$(basename $f) $C/$f
done
echo "OK"
