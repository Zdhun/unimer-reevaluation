"""Annotation du genre des locuteurs de MELD (personnages de fiction de *Friends*).

Règles (par ordre de priorité) :
  1. group   : locuteurs multiples (« All », « Both », « X and Y », « The Guys »...).
  2. main6   : les 6 personnages principaux (genre canonique de la série).
  3. canon   : personnages récurrents dont le genre est sans ambiguïté dans la série.
  4. role    : titre ou nom de rôle explicitement genré (Mr., Mrs., Ms., Woman, Man, Guy, Girl,
               Waitress, Policeman, Fireman...).
  5. unknown : tout le reste (prénoms ambigus, rôles neutres comme « Director », « Nurse », « Waiter »).
Aucune inférence d'âge ni d'origine ethnique. Il s'agit du genre des personnages fictifs tel que
présenté par la série, pas d'attributs des acteurs.

Usage : python -I scripts/demographics/annotate_meld_gender.py
"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "meld"
OUT = ROOT / "data" / "demographics"

MAIN6 = {"Joey": "male", "Ross": "male", "Chandler": "male",
         "Rachel": "female", "Phoebe": "female", "Monica": "female"}

# Personnages récurrents dont le genre est non ambigu dans la série (vérifié sur le canon de Friends).
CANON = {
    # féminins
    "Janice": "female", "Carol": "female", "Emily": "female", "Mona": "female", "Joanna": "female",
    "Susan": "female", "Elizabeth": "female", "Julie": "female", "Phoebe Sr": "female",
    "Phoebe Sr.": "female", "Lydia": "female", "Kate": "female", "Jill": "female", "Chloe": "female",
    "Bonnie": "female", "Janine": "female", "Cassie": "female", "Kristen": "female", "Katie": "female",
    "Kathy": "female", "Mischa": "female", "Ursula": "female", "Krista": "female", "Isabella": "female",
    "Estelle": "female", "Megan": "female", "Cecilia": "female", "Nancy": "female", "Sarah": "female",
    "Mindy": "female", "Alice": "female", "Lorraine": "female", "Kristin": "female", "Melissa": "female",
    "Brenda": "female", "Angela": "female", "Paula": "female", "Ronni": "female", "Trudie Styler": "female",
    "Whitney": "female", "Lauren": "female", "Molly": "female", "Sophie": "female", "Jane": "female",
    "Joanne": "female", "Annabelle": "female", "Jeannine": "female", "Marjorie": "female", "Ginger": "female",
    "Caitlin": "female", "Kiki": "female", "Bernice": "female", "Hope": "female", "Frannie": "female",
    "Erin": "female", "Jessica Lockhart": "female", "Stephanie": "female", "Helena": "female",
    "Aunt Lillian": "female", "Cookie": "female", "Dina": "female", "Fake Monica": "female",
    "Evil Bitch": "female", "Rachel/actress": "female", "Phoebe/Waitress": "female", "Kim": "female",
   
    # masculins
    "Tag": "male", "Doug": "male", "Pete": "male", "Frank": "male", "Mark": "male", "Richard": "male",
    "Paul": "male", "Gunther": "male", "Danny": "male", "Eric": "male", "Mike": "male", "David": "male",
    "Gary": "male", "Chip": "male", "Earl": "male", "Barry": "male", "Charlie": "male", "Joshua": "male",
    "Steve": "male", "Cliff": "male", "Julio": "male", "Ben": "male", "Russell": "male", "Bob": "male",
    "Duncan": "male", "Issac": "male", "Stanley": "male", "Robert": "male", "Roger": "male",
    "Larry": "male", "Tommy": "male", "Jim": "male", "Kyle": "male", "Young Ethan": "male", "Carl": "male",
    "Rick": "male", "Wayne": "male", "Bobby": "male", "Allesandro": "male", "Tony": "male", "Tom": "male",
    "Liam": "male", "Alan": "male", "Charlton Heston": "male", "Jake": "male", "Jason": "male",
    "Marc": "male", "Jay Leno": "male", "Gerston": "male", "Santos": "male", "Sergei": "male",
    "Guru Saj": "male", "Peter": "male", "Emeril": "male", "Robbie": "male", "Stu": "male",
    "Gary Collins": "male", "Raymond": "male", "Paolo": "male", "Vince": "male", "Burt": "male",
    "Petrie": "male", "Frank Sr.": "male", "Joey/Drake": "male", "Joey's Hand Twin": "male",
    "Dr. Drake Remoray": "male", "Dr. Stryker Ramoray": "male", "Dr. Green": "male", "Dr. Long": "male",
    "Dr. Baldhara": "male", "Mr. Heckles": "male", "Boy in the Cape": "male",
    "Terry": "male", "Leslie": "female",
}

# Charles Bing / Helena Handbasket : personnage présenté comme femme trans ; on ne force pas de catégorie.
OVERRIDE_UNKNOWN = {"Mr. Bing"}

FEMALE_ROLE = re.compile(r"\b(mrs|ms|miss|woman|girl|waitress|female|lady|actress|aunt|mother|mom)\b", re.I)
MALE_ROLE = re.compile(r"\b(mr|man|guy|guys?|boy|policeman|fireman|hombre|father|dad|uncle)\b", re.I)
GROUP = re.compile(r"^(all|both|the guys|her-friends)$|\band\b", re.I)


def classify(spk: str):
    s = str(spk).strip()
    if s in OVERRIDE_UNKNOWN:
        return "unknown", "unknown: genre non binaire ou présenté de façon ambiguë dans la série"
    if GROUP.search(s):
        return "group", "group: locuteurs multiples"
    if s in MAIN6:
        return MAIN6[s], "main6: personnage principal"
    if s in CANON:
        return CANON[s], "canon: personnage récurrent de la série"
    if s.lower() == "the guys":
        return "group", "group"
    f, m = bool(FEMALE_ROLE.search(s)), bool(MALE_ROLE.search(s))
    if f and not m:
        return "female", "role: titre/rôle genré"
    if m and not f:
        return "male", "role: titre/rôle genré"
    return "unknown", "unknown: nom ou rôle ambigu"


def main():
    dfs = [pd.read_csv(RAW / f"{s}_sent_emo.csv").assign(split=s) for s in ("train", "dev", "test")]
    d = pd.concat(dfs, ignore_index=True)
    rows = []
    for spk, g in d.groupby("Speaker"):
        gender, src = classify(spk)
        row = {"speaker": spk, "gender": gender, "source": src, "n_utts": len(g)}
        row.update({f"n_{s}": int((g.split == s).sum()) for s in ("train", "dev", "test")})
        row.update({f"emo_{e}": int((g.Emotion == e).sum()) for e in sorted(d.Emotion.unique())})
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("n_utts", ascending=False)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "meld_speaker_gender.csv", index=False)
    cov = out.groupby("gender").n_utts.sum() / out.n_utts.sum()
    print(out.groupby("source").n_utts.sum().to_string())
    print("Couverture par genre :\n" + cov.round(4).to_string())
    print(f"Couverture annotée (female+male) : {cov.get('female', 0) + cov.get('male', 0):.2%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
