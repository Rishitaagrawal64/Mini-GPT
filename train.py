"""
Trains a GPT model on data produced by data/prepare.py.

Examples:
    # quick sanity check on CPU, ~1 minute
    python train.py --config nano --data_dir data --max_iters 200 --device cpu

    # the classic Karpathy Shakespeare run (best on a GPU)
    python train.py --config mini --data_dir data --max_iters 5000

    # bonus: full-scale GPT-2 124M (needs a real GPU and a big dataset)
    python train.py --config gpt2 --data_dir data --max_iters 600000 --batch_size 12
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from config import get_config
from model import GPT


def get_batch(data_dir, split, block_size, batch_size, device):
    # memmap re-opened every call: keeps memory flat regardless of dataset size (nanoGPT trick)
    path = os.path.join(data_dir, f"{split}.bin")
    data = np.memmap(path, dtype=np.uint16, mode="r")
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    if device == "cuda":
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y


@torch.no_grad()
def estimate_loss(model, data_dir, block_size, batch_size, device, eval_iters):
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data_dir, split, block_size, batch_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def get_lr(it, warmup_iters, lr_decay_iters, max_lr, min_lr):
    if it < warmup_iters:
        return max_lr * (it + 1) / (warmup_iters + 1)
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # cosine decay to min_lr
    return min_lr + coeff * (max_lr - min_lr)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="mini", choices=["nano", "mini", "small", "gpt2"])
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="out")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--max_iters", type=int, default=5000)
    p.add_argument("--eval_interval", type=int, default=250)
    p.add_argument("--eval_iters", type=int, default=50)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min_lr", type=float, default=3e-5)
    p.add_argument("--warmup_iters", type=int, default=100)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--compile", action="store_true", help="use torch.compile (needs a compatible GPU setup)")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    with open(os.path.join(args.data_dir, "meta.json")) as f:
        meta = json.load(f)
    vocab_size = meta["vocab_size"]

    cfg = get_config(args.config, vocab_size=vocab_size)
    model = GPT(cfg).to(args.device)
    print(f"model: {args.config}  params: {model.num_params() / 1e6:.2f}M  vocab: {vocab_size}  "
          f"block_size: {cfg.block_size}  device: {args.device}")

    if args.compile:
        model = torch.compile(model)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95)
    )

    lr_decay_iters = args.max_iters
    best_val_loss = float("inf")
    t0 = time.time()

    for it in range(args.max_iters + 1):
        lr = get_lr(it, args.warmup_iters, lr_decay_iters, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        if it % args.eval_interval == 0 or it == args.max_iters:
            losses = estimate_loss(model, args.data_dir, cfg.block_size, args.batch_size, args.device, args.eval_iters)
            dt = time.time() - t0
            print(f"step {it}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}, "
                  f"lr {lr:.2e}, elapsed {dt:.1f}s")
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
                torch.save({
                    "model": raw_model.state_dict(),
                    "config": cfg,
                    "meta": meta,
                    "iter": it,
                    "val_loss": best_val_loss,
                }, os.path.join(args.out_dir, "ckpt.pt"))
                print(f"  -> saved checkpoint (val loss {best_val_loss:.4f})")

        if it == args.max_iters:
            break

        optimizer.zero_grad(set_to_none=True)
        for micro_step in range(args.grad_accum_steps):
            x, y = get_batch(args.data_dir, "train", cfg.block_size, args.batch_size, args.device)
            _, loss = model(x, y)
            (loss / args.grad_accum_steps).backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

    print(f"training done. best val loss: {best_val_loss:.4f}. checkpoint at {args.out_dir}/ckpt.pt")


if __name__ == "__main__":
    main()
