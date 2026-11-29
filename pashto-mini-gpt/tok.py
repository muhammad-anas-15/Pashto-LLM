"""Tokenizers: character-level and byte-level BPE (Hugging Face `tokenizers`, fast Rust trainer).

  python tok.py --kind char --out tokenizers/char.json
  python tok.py --kind bpe --vocab_size 4000 --out tokenizers/bpe.json

(For learning, also write BPE from scratch following Karpathy's minbpe -- same idea, just slower.)
"""
import argparse
import json
import os
from collections import Counter


class CharTokenizer:
   
    # Identifies this tokenizer type when saving/evaluating
    kind = "char"

    def __init__(self, itos):
       
        # Index-to-character list and reverse character-to-index lookup dict
        self.itos = itos
        self.stoi = {c: i for i, c in enumerate(itos)}

    @property
    def vocab_size(self):
       
        # Total number of tokens in the character vocabulary
        return len(self.itos)

    @classmethod
    def train(cls, text, min_count=5):
       
        # Count character frequencies and keep only frequent characters, reserving 0 for <unk>
        cnt = Counter(text)
        return cls(["<unk>"] + sorted(c for c, n in cnt.items() if n >= min_count))

    def encode(self, text):
       
        # Convert each character to its token ID (defaulting to 0 if rare/unseen)
        g = self.stoi.get
        return [g(c, 0) for c in text]

    def decode(self, ids):
       
        # Convert token IDs back into a string, skipping <unk> (id 0)
        return "".join(self.itos[i] for i in ids if i > 0)

    def save(self, path):
       
        # Save the vocabulary list to JSON while keeping non-ASCII characters readable
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"itos": self.itos}, f, ensure_ascii=False)


class BPETokenizer:
    
    # Identifies this tokenizer type as byte-level BPE
    kind = "bpe"

    def __init__(self, tk):
       
        # Wrap the underlying Hugging Face Tokenizer instance
        self.tk = tk

    @property
    def vocab_size(self):
      
        # Return vocabulary size learned by BPE
        return self.tk.get_vocab_size()

    @classmethod
    def train(cls, files, vocab_size=4000):
       
        # Lazy-import Hugging Face tokenizers components for BPE training
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

        # Create a BPE model using byte-level pre-tokenization and decoding (no <unk> needed)
        tk = Tokenizer(models.BPE())
        tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tk.decoder = decoders.ByteLevel()
       
        # Train merges up to 'vocab_size' starting from the 256-byte alphabet
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=True,
        )
       
        tk.train(files, trainer)
        return cls(tk)

    def encode(self, text):
       
        # Encode short texts directly in one call
        if len(text) < 2_000_000:
            return self.tk.encode(text).ids
       
        ids, chunk, size = [], [], 0  # chunk huge texts at line boundaries
       
        # Split on newlines so chunks stay clean and memory stays bounded
        for ln in text.split("\n"):
            chunk.append(ln)
            size += len(ln) + 1
            if size >= 1_000_000:
                ids += self.tk.encode("\n".join(chunk) + "\n").ids
                chunk, size = [], 0
       
        # Encode any remaining lines at the end of the text
        if chunk:
            ids += self.tk.encode("\n".join(chunk)).ids
        return ids

    def decode(self, ids):
       
        # Decode a list/iterable of token IDs back into text
        return self.tk.decode(list(ids))

    def save(self, path):
       
        # Save the Hugging Face BPE tokenizer configuration, merges, and vocab to JSON
        self.tk.save(path)


def load_tokenizer(path):
    
    # Inspect the JSON file to decide whether it is a CharTokenizer or BPETokenizer
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    
    if "itos" in d:
        return CharTokenizer(d["itos"])
    
    from tokenizers import Tokenizer

    return BPETokenizer(Tokenizer.from_file(path))


if __name__ == "__main__":
    
    # Parse CLI arguments for tokenizer type, BPE vocab size, data paths, and output file
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["char", "bpe"], required=True)
    ap.add_argument("--vocab_size", type=int, default=4000)
    ap.add_argument("--train", default="data/train.txt")
    ap.add_argument("--val", default="data/val.txt")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    # Ensure target directory exists and train the chosen tokenizer on training data
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    
    if a.kind == "char":
        with open(a.train, encoding="utf-8") as f:
            tok = CharTokenizer.train(f.read())
    
    else:
        tok = BPETokenizer.train([a.train], a.vocab_size)
    tok.save(a.out)

    
    # Measure compression (chars per token) on a validation slice and verify encode/decode
    with open(a.val, encoding="utf-8") as f:
        val = f.read()[:500_000]
    
    ids = tok.encode(val)
    print(f"{a.kind}: vocab={tok.vocab_size}, val chars/token={len(val) / len(ids):.2f}")
    s = val[:60]
    print("roundtrip ok:", tok.decode(tok.encode(s)) == s)