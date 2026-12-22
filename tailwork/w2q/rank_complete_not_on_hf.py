#!/usr/bin/env python3
"""Rank complete way2quran reciters (hasCompleteQuran) that are NOT already on
the HF dataset, by listen count. Prints the ranked list and saves it."""
import json
import os
import re
import unicodedata

from huggingface_hub import HfApi
from rapidfuzz import fuzz, process

REPO = "zaibihassan/Quranic-Recitation-Data"
SRC = "/mnt/Code/qfa_work/w2q/complete_reciters.json"
OUT = "/mnt/Code/qfa_work/w2q/complete_not_on_hf.json"

# same reciter, different transliteration (way2quran slug -> HF folder base name)
ALIAS = {
    "khalid-al-galilee": "Khalid Al Jalil",
    "ali-abdul-rahman-al-hudhaifi": "Ali Abdur-Rahman al-Huthaify",
    "al-zein-muhammad-ahmed": "Alzain Mohammad Ahmad",
    "raad-al-kurdi": "Raad Mohammad Al Kurdi",
    "fatih-sefercik": "Fatih Seferagic",
    "ayman-sweid": "Ayman Suwaid",
    "mustafa-ismail": "Mostafa Ismaeel",
    "wadih-al-yamani": "Wadee Hammadi Al Yamani",
    "abdul-wadud-hanif": "AbdulWadud Haneef",
    "muhammad-jibril": "Muhammad Jibreel",
    "ahmed-al-nafis": "Ahmad Alnufais",
    "maher-almaikulai": "Maher Al Muaiqly",
    "mahmoud-ali-al-banna": "Mahmood Ali Al-Bana",
    "bandar-balila": "Bandar Baleela",
    "naser-al-katamy": "Nasser Al Qatami",
    "salah-al-badir": "Salah al-Budair",
    "khalifa-al-taniji": "Khalifa Al Tunaiji",
    "muhammad-mahmoud-al-tablawi": "Mohamed Al Tablawi",
    "yasser-al-dosary": "Yasser Al Dosari",
    "mishary-alafasy": "Mishari Rashid Al Afasy",
    "mahmoud-khalil-al-hosary": "Mahmoud Khalil Al Husary",
    "abdul-basit-abdul-samad": "Abdul Basit Abdul Samad",
    "muhammad-siddiq-al-minshawi": "Muhammad Siddiq Al Minshawi",
}


def base(n):
    return re.sub(r"\s*\([^()]*\)\s*$", "", n or "").strip()


def norm(s):
    s = unicodedata.normalize("NFKD", s or "").lower().replace("’", "'")
    s = re.sub(r"[^a-z ]", " ", s)
    s = re.sub(r"\b(al|el|ul)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def main():
    api = HfApi(token=os.environ["HF_TOKEN"])
    tree = api.list_repo_tree(REPO, repo_type="dataset")
    hf = sorted({x.path for x in tree
                 if getattr(x, "type", "") == "directory" or "/" not in x.path})
    hf_bases = [(norm(base(n)), n) for n in hf]
    names = [b for b, _ in hf_bases]
    print(f"HF reciter folders: {len(hf)}")

    data = json.load(open(SRC))
    recs = sorted(data["all"].items(), key=lambda kv: -(kv[1].get("totalListens") or 0))
    complete = [(s, m) for s, m in recs if m.get("hasCompleteQuran")]

    out, ambiguous = [], []
    for slug, meta in complete:
        en = meta.get("englishName") or slug.replace("-", " ")
        if slug in ALIAS:
            out.append({"slug": slug, "name": en, "listens": meta.get("totalListens") or 0,
                        "on_hf": True, "match": ALIAS[slug], "how": "alias"})
            continue
        r = process.extractOne(norm(en), names, scorer=fuzz.WRatio)
        if r and r[1] >= 95:
            out.append({"slug": slug, "name": en, "listens": meta.get("totalListens") or 0,
                        "on_hf": True, "match": hf_bases[r[2]][1], "how": f"fuzzy{round(r[1])}"})
        elif r and r[1] >= 88:
            ambiguous.append({"slug": slug, "name": en, "listens": meta.get("totalListens") or 0,
                              "candidate": hf_bases[r[2]][1], "score": round(r[1])})
        else:
            out.append({"slug": slug, "name": en, "listens": meta.get("totalListens") or 0,
                        "on_hf": False, "match": None,
                        "how": f"new" if not r else f"low{round(r[1])}"})

    new = [r for r in out if not r["on_hf"]]
    print(f"complete reciters: {len(complete)}, matched on HF: {sum(1 for r in out if r['on_hf'])}, "
          f"not on HF: {len(new)}, ambiguous (88-95): {len(ambiguous)}")
    print("\nTop 30 complete reciters NOT on HF:")
    for i, r in enumerate(new[:30], 1):
        print(f"{i:>2} {r['listens']:>7} {r['slug']:36} {r['name'][:38]}")
    if ambiguous:
        print("\nAmbiguous (review):")
        for a in ambiguous[:10]:
            print(f"   {a['listens']:>7} {a['slug']:36} ~ {a['candidate']} ({a['score']})")
    json.dump({"new": new, "ambiguous": ambiguous, "hf_folders": hf}, open(OUT, "w"),
              ensure_ascii=False, indent=1)
    print("\nsaved", OUT)


if __name__ == "__main__":
    main()
