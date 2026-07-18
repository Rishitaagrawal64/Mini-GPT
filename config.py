"""
Preset model sizes. Pick one by name in train.py (--config nano / mini / gpt2).

Param counts below are approximate and exclude position embeddings, matching
GPT.num_params(). Use `python model_size.py <name>` to print exact counts for
your chosen vocab_size.
"""

from model import GPTConfig

PRESETS = {
    # ~0.8M params -- runs on CPU in minutes, good for sanity-checking the pipeline
    "nano": dict(n_layer=4, n_head=4, n_embd=128, block_size=128, dropout=0.0),

    # ~10.7M params -- the classic Karpathy "Let's build GPT" Shakespeare config,
    # trains on a single GPU in ~15-20 min, on CPU in a few hours
    "mini": dict(n_layer=6, n_head=6, n_embd=384, block_size=256, dropout=0.2),

    # ~29M params -- a reasonable middle ground if you have a decent GPU
    "small": dict(n_layer=8, n_head=8, n_embd=512, block_size=512, dropout=0.1),

    # 124M params -- the real GPT-2 "small" configuration (bonus: full scale)
    "gpt2": dict(n_layer=12, n_head=12, n_embd=768, block_size=1024, dropout=0.1),
}


def get_config(name: str, vocab_size: int, **overrides) -> GPTConfig:
    if name not in PRESETS:
        raise ValueError(f"Unknown config '{name}'. Choose from {list(PRESETS)}")
    cfg = dict(PRESETS[name])
    cfg["vocab_size"] = vocab_size
    cfg.update(overrides)
    return GPTConfig(**cfg)
