"""Which dialect does a model's output look like? (ties into your edit-distance assignment)

For every word the model generates, find the closest word in each dialect's vocabulary using
normalized Levenshtein distance (0 = identical, 1 = totally different). Lower = closer to that dialect.

  python dialect_distance.py out/bpe --ref yusufzai=data/dialects/yusufzai/train.txt \
                                     --ref kandahari=data/dialects/kandahari/train.txt
  python dialect_distance.py out/bpe_yusufzai --ref yusufzai=... --ref kandahari=...   # fine-tuned model
"""
import argparse
import re
from collections import Counter

import torch
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from data_prep import normalize
from evaluate import load_model
from tok import load_tokenizer

# Match word tokens across Unicode scripts (including Pashto)
WORD = re.compile(r"\w+", re.UNICODE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt_dir")
    ap.add_argument("--ref", action="append", required=True, help="name=path/to/text.txt")
    ap.add_argument("--n_samples", type=int, default=30)
    ap.add_argument("--max_new_tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--top_vocab", type=int, default=50_000)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer(f"{a.ckpt_dir}/tokenizer.json")
    model = load_model(a.ckpt_dir, device)

    # Generate n_samples independent continuations in parallel starting from a newline
    start = torch.tensor([tok.encode("\n")] * a.n_samples, device=device)
    out = model.generate(start, a.max_new_tokens, a.temperature, a.top_k)
    gen_words = []
    
    for row in out:
        ws = WORD.findall(tok.decode(row.tolist()))
        gen_words += ws[:-1]  # last word may be cut off
    
    print(f"generated {len(gen_words):,} words. Sample: {' '.join(gen_words[:15])}\n")

    print("dialect | mean norm. edit distance | % words found exactly")
    
    for item in a.ref:
        name, path = item.split("=", 1)
        
        # Normalize reference text and build vocabulary of top_vocab most frequent words
        with open(path, encoding="utf-8") as f:
            counts = Counter(WORD.findall(normalize(f.read())))
        
        vocab = [w for w, _ in counts.most_common(a.top_vocab)]
        
        # Find closest match in dialect vocab for each generated word (0 = exact match)
        dists = [process.extractOne(w, vocab, scorer=Levenshtein.normalized_distance)[1] for w in gen_words]
        exact = sum(d == 0 for d in dists) / len(dists)
        print(f"{name} | {sum(dists) / len(dists):.4f} | {exact:.1%}")


if __name__ == "__main__":
    main()