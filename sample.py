"""
Loads a checkpoint saved by train.py and generates text.

Usage:
    python sample.py --out_dir out --prompt "ROMEO:" --max_new_tokens 300
"""

import argparse
import json
import os

import torch

from model import GPT


def load_tokenizer(meta):
    kind = meta["tokenizer"]
    if kind == "char":
        stoi, itos = meta["stoi"], {int(k): v for k, v in meta["itos"].items()}
        encode = lambda s: [stoi[c] for c in s]
        decode = lambda ids: "".join(itos[i] for i in ids)
    elif kind == "bpe":
        from bpe import BPETokenizer
        tok = BPETokenizer()
        tok.load(os.path.join(os.path.dirname(meta["_meta_path"]), meta["bpe_path"]))
        encode, decode = tok.encode, tok.decode
    else:  # tiktoken
        import tiktoken
        enc = tiktoken.get_encoding(meta["encoding"])
        encode, decode = enc.encode_ordinary, enc.decode
    return encode, decode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="out")
    p.add_argument("--prompt", default="\n")
    p.add_argument("--max_new_tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=200)
    p.add_argument("--num_samples", type=int, default=1)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    torch.manual_seed(args.seed)

    ckpt_path = os.path.join(args.out_dir, "ckpt.pt")
    checkpoint = torch.load(ckpt_path, map_location=args.device, weights_only=False)
    cfg = checkpoint["config"]
    meta = checkpoint["meta"]
    meta["_meta_path"] = ckpt_path

    model = GPT(cfg)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    model.to(args.device)
    print(f"loaded checkpoint from step {checkpoint['iter']} (val loss {checkpoint['val_loss']:.4f})")

    encode, decode = load_tokenizer(meta)
    ids = encode(args.prompt)
    x = torch.tensor(ids, dtype=torch.long, device=args.device)[None, ...]

    for i in range(args.num_samples):
        y = model.generate(x, args.max_new_tokens, temperature=args.temperature, top_k=args.top_k)
        print("-" * 40)
        print(decode(y[0].tolist()))
    print("-" * 40)


if __name__ == "__main__":
    main()
