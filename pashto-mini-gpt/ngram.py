"""N-gram baseline (course material) with recursive additive (Dirichlet) smoothing.

  P_k(w|h) = (count(h,w) + alpha * P_{k-1}(w|h')) / (count(h) + alpha)

Works on any token ids, so the same code scores char-level and BPE tokens.
Metric = bits per character (BPC), which is comparable across tokenizers (perplexity is NOT).

  python ngram.py --tokenizer tokenizers/char.json --orders 1 2 3 4 5 6
  python ngram.py --tokenizer tokenizers/bpe.json  --orders 1 2 3
"""
import argparse
import math
from collections import defaultdict

from tok import load_tokenizer


class NGram:
    def __init__(self, n, vocab_size, alpha=1.0):
        self.n, self.V, self.alpha = n, vocab_size, alpha
        
        # Place-value powers in base V to pack context tokens into a single integer key
        self.pw = [vocab_size ** j for j in range(n)]
        self.cnt = [defaultdict(int) for _ in range(n)]  # (context of length k, w) counts
        self.ctx = [defaultdict(int) for _ in range(n)]  # context counts

    def fit(self, ids):
        V = self.V
        for i, w in enumerate(ids):
            key = 0
            
            # Update counts for context lengths k = 0 (unigram) up to n-1
            for k in range(self.n):
                if i - k < 0:
                    break
                if k > 0:
                    key += ids[i - k] * self.pw[k - 1]
                self.cnt[k][key * V + w] += 1
                self.ctx[k][key] += 1
        return self

    def prob(self, hist, w, order):
        
        # Start from uniform probability (order 0) and smooth upward to 'order'
        p, key = 1.0 / self.V, 0
        for k in range(order):
            if k > len(hist):
                break
            
            if k > 0:
                key += hist[-k] * self.pw[k - 1]
            
            c = self.ctx[k].get(key, 0)
            cw = self.cnt[k].get(key * self.V + w, 0)
            p = (cw + self.alpha * p) / (c + self.alpha)
        return p

    def nll(self, ids, order):
        """Total negative log-likelihood (nats) of ids."""
        total = 0.0
        
        for i, w in enumerate(ids):
            hist = ids[max(0, i - order + 1):i]
            total -= math.log(self.prob(hist, w, order))
        
        return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--orders", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--max_train_tokens", type=int, default=4_000_000)
    ap.add_argument("--max_val_chars", type=int, default=300_000)
    a = ap.parse_args()

    tok = load_tokenizer(a.tokenizer)
    
    with open(f"{a.data_dir}/train.txt", encoding="utf-8") as f:
        train_ids = tok.encode(f.read())[: a.max_train_tokens]
    
    with open(f"{a.data_dir}/val.txt", encoding="utf-8") as f:
        val_text = f.read()[: a.max_val_chars]
    
    val_ids = tok.encode(val_text)

    # Fit once up to the highest requested order, then score each order on validation
    lm = NGram(max(a.orders), tok.vocab_size, a.alpha).fit(train_ids)
    
    print(f"tokenizer={tok.kind} vocab={tok.vocab_size} val_tokens={len(val_ids):,}")
    print("order | perplexity/token | bits/char")
    
    for n in a.orders:
        nll = lm.nll(val_ids, n)
        print(f"{n:5d} | {math.exp(nll / len(val_ids)):16.2f} | {nll / math.log(2) / len(val_text):.3f}")


if __name__ == "__main__":
    main()