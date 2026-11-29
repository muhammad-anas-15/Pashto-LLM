"""Clean raw Pashto text -> <out>/train.txt and <out>/val.txt

Usage:
  python data_prep.py                                   # data/raw/*.txt -> data/
  python data_prep.py --raw dialects/yusufzai.txt --out data/dialects/yusufzai --min_len 5
"""
import argparse
import glob
import os
import random
import re
import unicodedata

# Unify look-alike letters (Arabic/Persian/Urdu variants) to the standard Pashto forms.
_MAP = {
    ord("ك"): "ک",   # Arabic kaf   -> keheh
    ord("ی"): "ي",   # Persian yeh  -> Arabic yeh (standard in Pashto)
    ord("ى"): "ي",   # alef maksura -> yeh
    ord("ە"): "ه",   # convert this heh variant to standard heh
    ord("ہ"): "ه",   # convert this heh variant to standard heh
}
for i in range(10):  # Arabic-Indic and Persian digits -> ASCII
    _MAP[ord("٠") + i] = str(i)
    _MAP[ord("۰") + i] = str(i)

# tatweel, diacritics (harakat), zero-width / bidi control chars, BOM
_STRIP = re.compile("[\u0640\u064b-\u065f\u0670\u200b-\u200f\u202a-\u202e\ufeff]")


def normalize(text: str) -> str:
    
    # Standardize equivalent Unicode forms first
    text = unicodedata.normalize("NFKC", text)
    
    # Map variant letters and non-ASCII digits to standard forms
    text = text.translate(_MAP)
    
    # Remove diacritics, tatweel, and invisible control/formatting characters
    text = _STRIP.sub("", text)
    
    # Collapse repeated spaces, tabs, and non-breaking spaces into a single space
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    return text.strip()


def arabic_ratio(s: str) -> float:
    
    # Check only alphabetic characters so punctuation/numbers don't skew the ratio
    letters = [c for c in s if c.isalpha()]
    
    if not letters:
        return 0.0
    
    # Count characters in the Arabic and Arabic Supplement Unicode blocks
    ar = sum(("\u0600" <= c <= "\u06ff") or ("\u0750" <= c <= "\u077f") for c in letters)
    return ar / len(letters)


def main():
    
    # Parse command-line arguments for input files/folders, output path, and filters
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", nargs="+", default=["data/raw"], help="files or folders of .txt")
    ap.add_argument("--out", default="data")
    ap.add_argument("--min_len", type=int, default=20)
    ap.add_argument("--val_frac", type=float, default=0.05)
    a = ap.parse_args()

    # Collect all .txt files from passed directories or individual file paths
    files = []
    
    for p in a.raw:
        files += sorted(glob.glob(os.path.join(p, "*.txt"))) if os.path.isdir(p) else [p]
    
    assert files, f"no .txt files found in {a.raw}"

    # Track seen lines to remove duplicates and store cleaned lines in 'lines'
    seen, lines = set(), []
    
    for f in files:
        with open(f, encoding="utf-8", errors="ignore") as fh:
            for ln in fh:
                ln = normalize(ln)
                if len(ln) < a.min_len or arabic_ratio(ln) < 0.6 or ln in seen:
                    continue  # too short, mostly Latin/other script, or duplicate
                
                seen.add(ln)
                lines.append(ln)

    # Shuffle deterministically with seed 0, then carve out validation and training splits
    random.Random(0).shuffle(lines)
    n_val = max(1, int(len(lines) * a.val_frac))
    splits = {"val": lines[:n_val], "train": lines[n_val:]}

    # Create output folder and write val.txt and train.txt
    os.makedirs(a.out, exist_ok=True)
    
    for name, ls in splits.items():
        with open(os.path.join(a.out, f"{name}.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(ls) + "\n")
        print(f"{name}: {len(ls):,} lines, {sum(map(len, ls)):,} chars")
    
    # Count unique characters across all kept lines
    chars = set("".join(lines))
    print(f"unique characters: {len(chars)}")


if __name__ == "__main__":
    main()