"""Train (or fine-tune) the GPT.

  python train.py --tokenizer tokenizers/char.json --out_dir out/char
  python train.py --tokenizer tokenizers/bpe.json  --out_dir out/bpe
  # fine-tune on one dialect (keeps base tokenizer + architecture):
  python train.py --init_from out/bpe --data_dir data/dialects/yusufzai --out_dir out/bpe_yusufzai \
                  --max_iters 1000 --lr 1e-4
  # quick CPU sanity check:
  python train.py --tokenizer tokenizers/char.json --out_dir out/test --preset tiny --max_iters 200
"""
import argparse
import contextlib
import math
import os
import time
from dataclasses import asdict

import torch

from model import GPT, GPTConfig
from tok import load_tokenizer


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tokenizer", default=None, help="path to tokenizer .json (new run)")
    ap.add_argument("--init_from", default=None, help="out dir to fine-tune from")
    ap.add_argument("--preset", choices=["tiny", "small"], default="small")
    ap.add_argument("--block_size", type=int, default=256)
    ap.add_argument("--n_layer", type=int, default=6)
    ap.add_argument("--n_head", type=int, default=6)
    ap.add_argument("--n_embd", type=int, default=384)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_iters", type=int, default=5000)
    ap.add_argument("--eval_interval", type=int, default=250)
    ap.add_argument("--eval_iters", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min_lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args()
    
    # Override model/batch sizes for faster CPU training
    if a.preset == "tiny":
        a.block_size, a.n_layer, a.n_head, a.n_embd, a.batch_size = 128, 4, 4, 128, 32
    return a


def main():
    a = get_args()
    torch.manual_seed(a.seed)
    
    # Pick best available device: CUDA GPU, Apple MPS, or CPU
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    os.makedirs(a.out_dir, exist_ok=True)

    ck = None
    
    # Load existing checkpoint/tokenizer for fine-tuning, or start fresh from a tokenizer
    if a.init_from:
        ck = torch.load(os.path.join(a.init_from, "ckpt.pt"), map_location="cpu")
        cfg = GPTConfig(**ck["config"])
        tok = load_tokenizer(os.path.join(a.init_from, "tokenizer.json"))
    
    else:
        assert a.tokenizer, "pass --tokenizer or --init_from"
        tok = load_tokenizer(a.tokenizer)
        cfg = GPTConfig(tok.vocab_size, a.block_size, a.n_layer, a.n_head, a.n_embd, a.dropout)
    
    # Save a copy of the tokenizer alongside the checkpoint so out_dir is self-contained
    tok.save(os.path.join(a.out_dir, "tokenizer.json"))

    # Encode train and validation splits into 1D token tensors
    data, n_chars = {}, {}
    
    for split in ("train", "val"):
        with open(os.path.join(a.data_dir, f"{split}.txt"), encoding="utf-8") as f:
            text = f.read()
        data[split] = torch.tensor(tok.encode(text), dtype=torch.long)
        n_chars[split] = len(text)
        print(f"{split}: {len(data[split]):,} tokens, {len(text) / len(data[split]):.2f} chars/token")
    
    tokens_per_char = len(data["val"]) / n_chars["val"]

    model = GPT(cfg).to(device)
    
    if ck:
        model.load_state_dict(ck["model"])
    
    print(f"device={device}  params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    opt = model.configure_optimizers(a.weight_decay, a.lr)
    
    # Enable fp16 mixed precision only on CUDA GPUs
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ctx = (lambda: torch.autocast("cuda", dtype=torch.float16)) if use_amp else contextlib.nullcontext

    def get_batch(split):
        d = data[split]
        
        # Random start offsets; target y is input x shifted right by 1 token
        ix = torch.randint(len(d) - cfg.block_size - 1, (a.batch_size,))
        x = torch.stack([d[i:i + cfg.block_size] for i in ix])
        y = torch.stack([d[i + 1:i + 1 + cfg.block_size] for i in ix])
        return x.to(device), y.to(device)

    @torch.no_grad()
    def estimate_loss():
        
        # Average loss over eval_iters random batches without updating weights
        model.eval()
        out = {}
        for split in ("train", "val"):
            ls = torch.zeros(a.eval_iters)
            for k in range(a.eval_iters):
                x, y = get_batch(split)
                with ctx():
                    _, loss = model(x, y)
                ls[k] = loss.item()
            out[split] = ls.mean().item()
        model.train()
        return out

    def get_lr(it):
        
        # Linear warmup, then smooth cosine decay down to min_lr
        if it < a.warmup:
            return a.lr * (it + 1) / a.warmup
        
        r = (it - a.warmup) / max(1, a.max_iters - a.warmup)
        return a.min_lr + 0.5 * (1 + math.cos(math.pi * r)) * (a.lr - a.min_lr)

    best, t0 = float("inf"), time.time()
    model.train()
    for it in range(a.max_iters + 1):
        for g in opt.param_groups:
            g["lr"] = get_lr(it)
        
        if it % a.eval_interval == 0:
            L = estimate_loss()
            bpc = L["val"] / math.log(2) * tokens_per_char
            print(f"iter {it:5d} | train {L['train']:.3f} | val {L['val']:.3f} | val bpc {bpc:.3f} | {time.time() - t0:.0f}s")
            if L["val"] < best:  # keep the best checkpoint (small data overfits fast)
                best = L["val"]
                torch.save({"model": model.state_dict(), "config": asdict(cfg), "iter": it, "val_loss": best},
                           os.path.join(a.out_dir, "ckpt.pt"))
        
        if it == a.max_iters:
            break
        
        # Standard training step: forward -> backward -> clip gradients -> optimizer step
        x, y = get_batch("train")
        with ctx():
            _, loss = model(x, y)
        
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
    print(f"best val loss {best:.3f} -> {a.out_dir}/ckpt.pt")


if __name__ == "__main__":
    main()