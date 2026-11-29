"""Download Pashto Wikipedia into data/raw/wikipedia_ps.txt (one paragraph per line).

For more text, also try the 'cc100' (lang='ps') or OSCAR Pashto corpora on Hugging Face,
or your own scraped news text. Put any extra *.txt files in data/raw/.
"""
import os
from datasets import load_dataset

# Make sure the raw data folder exists before saving the file
os.makedirs("data/raw", exist_ok=True)

# Download the Pashto Wikipedia dataset split from Hugging Face
ds = load_dataset("wikimedia/wikipedia", "20231101.ps", split="train")

# Write all articles to a UTF-8 text file, removing Windows carriage returns (\r)
with open("data/raw/wikipedia_ps.txt", "w", encoding="utf-8") as f:
    for ex in ds:
        f.write(ex["text"].replace("\r", "") + "\n")
print("articles:", len(ds), "-> data/raw/wikipedia_ps.txt")