"""Evaluate trained GPTs on the val set with a sliding window (every token gets long context).

  python evaluate.py out/char out/bpe

Reports per-token perplexity AND bits-per-character. Compare models with BPC only:
perplexity of a char model and a BPE model is not comparable (different token units).
"""
import argparse
import math

import torch
import torch.nn.functional as F

from model import GPT, GPTConfig
from tok import load_tokenizer


def load_model(d, device):
    # Load saved checkpoint config and weights, then switch to inference mode
    ck = torch.load(f"{d}/ckpt.pt", map_location=device)
    m = GPT(GPTConfig(**ck["config"])).to(device)
    m.load_state_dict(ck["model"])
    return m.eval()


@torch.no_grad()
def sliding_nll(model, ids, device):
    """Total NLL (nats) of ids[1:], scoring each token once with up to block_size context."""
    block = model.cfg.block_size
    # Advance by half a window so newly scored tokens already have prior context
    stride = block // 2
    ids = ids.to(device)
    total, prev_end, n = 0.0, 0, len(ids) - 1
    for begin in range(0, n, stride):
        end = min(begin + block, n)
        x, y = ids[begin:end][None], ids[begin + 1:end + 1]
        logp = F.log_softmax(model(x)[0][0].float(), dim=-1)
        # Pick log-probability of the actual next token y at each position
        lp = logp.gather(1, y[:, None]).squeeze(1)
        # Only add loss for newly covered tokens (trg) to avoid double-counting
        trg = end - prev_end
        total -= lp[-trg:].sum().item()
        prev_end = end
        if end == n:
            break
    return total, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--val", default="data/val.txt")
    ap.add_argument("--max_val_chars", type=int, default=300_000)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    with open(a.val, encoding="utf-8") as f:
        text = f.read()[: a.max_val_chars]

    print("model | tokens | chars/token | perplexity/token | bits/char")
    for d in a.dirs:
        tok = load_tokenizer(f"{d}/tokenizer.json")
        model = load_model(d, device)
        ids = torch.tensor(tok.encode(text), dtype=torch.long)
        nll, n = sliding_nll(model, ids, device)
        # Subtract characters from the initial seed token ids[:1] that wasn't predicted
        chars = len(text) - len(tok.decode(ids[:1].tolist()))
        print(f"{d} | {n:,} | {chars / n:.2f} | {math.exp(nll / n):.2f} | {nll / math.log(2) / chars:.3f}")


if __name__ == "__main__":
    main()