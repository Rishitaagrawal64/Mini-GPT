"""
A minimal byte-pair encoding (BPE) tokenizer, implemented from scratch --
the same algorithm GPT-2 uses, in ~80 lines with no external tokenizer
library. Operates on raw UTF-8 bytes (like GPT-2's tokenizer) so it can
handle any language or script without an out-of-vocabulary problem.

This is intentionally simple/readable rather than fast: for anything beyond
a few MB of text, training this will be slow. For large-scale multilingual
runs, consider swapping in `tiktoken` (GPT-2's real, fast tokenizer) -- the
train.py script supports both via --tokenizer {bpe,tiktoken,char}.
"""

import json
from collections import Counter


class BPETokenizer:
    def __init__(self):
        self.merges = {}      # (int, int) -> int, in the order they were learned
        self.vocab = {}       # int -> bytes, the final byte-string each token id decodes to

    # ---- training ----------------------------------------------------
    def train(self, text: str, vocab_size: int, verbose: bool = False):
        assert vocab_size >= 256, "vocab_size must be at least 256 (the raw bytes)"
        ids = list(text.encode("utf-8"))  # start from raw bytes, ids 0..255

        num_merges = vocab_size - 256
        merges = {}
        vocab = {i: bytes([i]) for i in range(256)}

        for i in range(num_merges):
            pair_counts = self._count_pairs(ids)
            if not pair_counts:
                break
            top_pair = max(pair_counts, key=pair_counts.get)
            new_id = 256 + i
            ids = self._merge(ids, top_pair, new_id)
            merges[top_pair] = new_id
            vocab[new_id] = vocab[top_pair[0]] + vocab[top_pair[1]]
            if verbose and i % 100 == 0:
                print(f"merge {i}/{num_merges}: {top_pair} -> {new_id} "
                      f"({vocab[new_id]!r}) had {pair_counts[top_pair]} occurrences")

        self.merges = merges
        self.vocab = vocab

    @staticmethod
    def _count_pairs(ids):
        counts = Counter()
        for a, b in zip(ids, ids[1:]):
            counts[(a, b)] += 1
        return counts

    @staticmethod
    def _merge(ids, pair, new_id):
        out = []
        i = 0
        while i < len(ids):
            if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    # ---- encode / decode ----------------------------------------------
    def encode(self, text: str):
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            pair_counts = self._count_pairs(ids)
            # merge whichever eligible pair was learned earliest in training
            pair = min(pair_counts, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = self._merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids):
        byte_str = b"".join(self.vocab[i] for i in ids)
        return byte_str.decode("utf-8", errors="replace")

    @property
    def vocab_size(self):
        return len(self.vocab)

    # ---- persistence ----------------------------------------------------
    def save(self, path):
        data = {
            "merges": [[list(k), v] for k, v in self.merges.items()],
            "vocab": {str(k): list(v) for k, v in self.vocab.items()},
        }
        with open(path, "w") as f:
            json.dump(data, f)

    def load(self, path):
        with open(path) as f:
            data = json.load(f)
        self.merges = {tuple(k): v for k, v in data["merges"]}
        self.vocab = {int(k): bytes(v) for k, v in data["vocab"].items()}
        return self
