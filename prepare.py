"""
Prepares a raw text file for training: tokenizes it and writes train.bin /
val.bin (uint16 token-id arrays via numpy memmap, the same trick nanoGPT
uses so training never has to hold the whole dataset in RAM).

Usage:
    python data/prepare.py data/input.txt --tokenizer char
    python data/prepare.py data/input.txt --tokenizer bpe --vocab_size 512
    python data/prepare.py data/input.txt --tokenizer tiktoken

For non-English / multilingual data (bonus objective), --tokenizer bpe or
--tokenizer tiktoken both operate on raw UTF-8 bytes, so any script or
language works out of the box.
"""

import argparse
import json
import os
import pickle
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bpe import BPETokenizer  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", help="path to a raw .txt file")
    parser.add_argument("--tokenizer", choices=["char", "bpe", "tiktoken"], default="char")
    parser.add_argument("--vocab_size", type=int, default=512, help="only used for --tokenizer bpe")
    parser.add_argument("--val_fraction", type=float, default=0.1)
    parser.add_argument("--out_dir", default=None, help="defaults to the input file's directory")
    args = parser.parse_args()

    with open(args.input_file, "r", encoding="utf-8") as f:
        text = f.read()
    print(f"length of dataset in characters: {len(text):,}")

    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.input_file))
    os.makedirs(out_dir, exist_ok=True)

    if args.tokenizer == "char":
        chars = sorted(list(set(text)))
        stoi = {ch: i for i, ch in enumerate(chars)}
        itos = {i: ch for i, ch in enumerate(chars)}
        ids = [stoi[c] for c in text]
        meta = {"tokenizer": "char", "vocab_size": len(chars), "stoi": stoi, "itos": itos}
        print(f"vocab size: {len(chars)} unique characters")

    elif args.tokenizer == "bpe":
        tok = BPETokenizer()
        print(f"training BPE tokenizer to vocab_size={args.vocab_size} (this may take a bit)...")
        tok.train(text, vocab_size=args.vocab_size, verbose=True)
        ids = tok.encode(text)
        tok.save(os.path.join(out_dir, "bpe_tokenizer.json"))
        meta = {"tokenizer": "bpe", "vocab_size": tok.vocab_size, "bpe_path": "bpe_tokenizer.json"}
        print(f"vocab size: {tok.vocab_size}, encoded length: {len(ids):,} tokens "
              f"(compression ratio: {len(text) / len(ids):.2f}x)")

    else:  # tiktoken -- GPT-2's real tokenizer, fast, 50257-word vocab
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        ids = enc.encode_ordinary(text)
        meta = {"tokenizer": "tiktoken", "vocab_size": enc.n_vocab, "encoding": "gpt2"}
        print(f"vocab size: {enc.n_vocab}, encoded length: {len(ids):,} tokens")

    n = len(ids)
    split = int(n * (1 - args.val_fraction))
    train_ids = np.array(ids[:split], dtype=np.uint16)
    val_ids = np.array(ids[split:], dtype=np.uint16)

    train_ids.tofile(os.path.join(out_dir, "train.bin"))
    val_ids.tofile(os.path.join(out_dir, "val.bin"))
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f)

    print(f"train: {len(train_ids):,} tokens, val: {len(val_ids):,} tokens")
    print(f"wrote train.bin, val.bin, meta.json to {out_dir}")


if __name__ == "__main__":
    main()
