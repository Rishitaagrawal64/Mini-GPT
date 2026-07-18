# mini-gpt2: a GPT-2-style transformer, trained from scratch

A small, readable implementation of a decoder-only transformer language
model, following the GPT-2 architecture (Radford et al., 2019) and the
approach in Andrej Karpathy's ["Let's build GPT"](https://www.youtube.com/watch?v=kCc8FmEb1nY)
and [nanoGPT](https://github.com/karpathy/nanoGPT). Everything -- attention,
tokenization, the training loop -- is implemented directly with PyTorch
tensor ops, not imported from a transformers library.

## What's here

```
model.py        the transformer itself: causal self-attention, MLP, blocks, GPT class
config.py       four preset sizes, from a 0.8M-param sanity check up to real GPT-2 124M
bpe.py          a from-scratch byte-pair-encoding tokenizer (~80 lines, no external tokenizer lib)
data/prepare.py tokenizes a raw .txt file into train.bin / val.bin
train.py        training loop: AdamW, LR warmup + cosine decay, grad accumulation, checkpointing
sample.py       loads a checkpoint and generates text from a prompt
data/input.txt  tiny-shakespeare, the default dataset (see "Bonus ideas" for swapping in others)
```

## How the model works (the short version)

1. **Tokenize**: text -> integer ids. Three options are supported (`char`, `bpe`, `tiktoken`) -- see below.
2. **Embed**: each token id looks up a learned vector (`wte`), and each position looks up a
   learned positional vector (`wpe`); these are summed.
3. **Transformer blocks** (`n_layer` of them), each doing, with residual connections:
   - **Pre-LayerNorm -> causal self-attention**: every position computes a query, and attends
     to the keys/values of *all positions up to and including itself* (a triangular mask enforces
     this, which is what makes the model autoregressive / decoder-only). This is split across
     `n_head` heads that each learn different attention patterns.
   - **Pre-LayerNorm -> MLP**: a 2-layer feed-forward network (4x expansion, GELU activation)
     applied to each position independently.
4. **Final LayerNorm -> linear head** projects back to vocabulary-size logits. The output
   projection weights are *tied* to the input embedding weights (a standard GPT-2 trick).
5. **Training**: next-token prediction with cross-entropy loss -- the model is trained to predict
   token `t+1` from tokens `0..t`.
6. **Generation**: sample one token at a time from the model's output distribution (with
   temperature and top-k filtering), feed it back in, repeat.

## Quickstart

```bash
pip install -r requirements.txt

# 1. tokenize the dataset (character-level is simplest and needs no training step)
python data/prepare.py data/input.txt --tokenizer char

# 2. train (nano = ~1 min on CPU just to see the pipeline work; mini = the real run)
python train.py --config nano --data_dir data --max_iters 300           # quick CPU check
python train.py --config mini --data_dir data --max_iters 5000          # real run, use a GPU

# 3. generate
python sample.py --out_dir out --prompt "ROMEO:" --max_new_tokens 300
```

On a single GPU, `--config mini` (the classic Karpathy Shakespeare setup, ~10.7M params)
reaches a val loss around ~1.5 and produces Shakespeare-*shaped* text (correct format,
made-up words) in about 15-20 minutes. On CPU it's more like a few hours -- start with
`--config nano` to confirm everything runs, then scale up on a GPU if you have access to one
(e.g. a free Colab T4).

## Tokenizer options

| flag                  | what it does                                                     | vocab size |
|------------------------|-------------------------------------------------------------------|-----------|
| `--tokenizer char`     | one token per character                                          | ~65 (dataset-dependent) |
| `--tokenizer bpe`      | trains a from-scratch BPE tokenizer (see `bpe.py`) on your data   | you choose, e.g. 512-8192 |
| `--tokenizer tiktoken` | GPT-2's real, pretrained BPE tokenizer (via `tiktoken`)           | 50257 (fixed) |

`char` is the simplest way to see the whole pipeline work. `bpe` is the one worth reading --
it's the actual byte-pair-merging algorithm GPT-2 uses, written out by hand, and it operates on
raw UTF-8 bytes so it works on *any* language without modification. `tiktoken` is what you'd
use for a real GPT-2-scale run, since training a good BPE vocab from scratch on a small
dataset gives worse compression than GPT-2's pretrained one.

## Model sizes (`config.py`)

| name    | layers | heads | embd | context | params  | notes |
|---------|--------|-------|------|---------|---------|-------|
| `nano`  | 4      | 4     | 128  | 128     | ~0.8M   | pipeline sanity check |
| `mini`  | 6      | 6     | 384  | 256     | ~10.7M  | Karpathy's Shakespeare config |
| `small` | 8      | 8     | 512  | 512     | ~29M    | middle ground |
| `gpt2`  | 12     | 12    | 768  | 1024    | 124M    | real GPT-2 "small" |

## Bonus ideas (from the project brief)

- **Non-English / multilingual data**: swap `data/input.txt` for any UTF-8 text file (a
  Wikipedia dump in another language, a multilingual book corpus, code, etc.) and use
  `--tokenizer bpe` or `--tokenizer tiktoken` -- both operate on raw bytes, so there's no
  vocabulary mismatch to worry about.
- **Custom attention mechanisms**: `CausalSelfAttention` in `model.py` is written out
  explicitly (not hidden behind `nn.MultiheadAttention`), specifically so it's easy to swap
  in variants -- e.g. relative positional encodings, sliding-window / local attention,
  multi-query attention (share K/V across heads), or ALiBi instead of learned position embeddings.
- **Scale to full GPT-2 124M**: `--config gpt2`, trained on a larger corpus (e.g. OpenWebText)
  with `--tokenizer tiktoken`. This needs a real GPU (or several) and a lot more compute/time
  than the Shakespeare-scale runs above -- it's included as the "go all the way" option.

## A note on this sandbox

This code was written and sanity-tested end-to-end (tokenize -> train a few steps -> generate)
in a CPU-only container, which is why the sample commands above default to small
configs/iteration counts. For an actual trained model producing coherent text, run `--config
mini` or larger for thousands of iterations on a GPU (a free Colab T4 is enough for `mini`).
