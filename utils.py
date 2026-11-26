"""Calibration data, activation statistics and perplexity evaluation."""

from __future__ import annotations

from functools import partial

import torch
import torch.nn as nn
import tqdm
from datasets import load_dataset

EVAL_SAMPLES = 40
EVAL_SEQ_LEN = 2048


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def evaluate(model, tokenizer) -> torch.Tensor:
    """WikiText-2 test perplexity over ``EVAL_SAMPLES`` windows of ``EVAL_SEQ_LEN`` tokens."""
    data = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    ids = tokenizer("\n\n".join(data["text"]), return_tensors="pt").input_ids.to(model.device)
    model = model.eval()
    loss_fct = nn.CrossEntropyLoss()

    nlls = []
    for i in tqdm.tqdm(range(EVAL_SAMPLES), desc="evaluating"):
        batch = ids[:, i * EVAL_SEQ_LEN : (i + 1) * EVAL_SEQ_LEN]
        logits = model(batch).logits[:, :-1, :].contiguous().float()
        labels = batch[:, 1:]
        loss = loss_fct(logits.view(-1, logits.size(-1)), labels.reshape(-1))
        nlls.append(loss.float() * EVAL_SEQ_LEN)

    return torch.exp(torch.stack(nlls).sum() / (EVAL_SAMPLES * EVAL_SEQ_LEN))


def get_calib_dataset(tokenizer, n_samples: int = 256, block_size: int = 512):
    """Sample short documents from the Pile validation set and chunk into blocks."""
    dataset = load_dataset("mit-han-lab/pile-val-backup", split="validation").shuffle(seed=42)
    samples = []
    for data in dataset:
        encoded = tokenizer.encode(data["text"].strip())
        if len(encoded) > block_size or len(encoded) == 0:
            continue
        samples.append(torch.tensor([encoded]))
        if len(samples) == n_samples:
            break

    cat = torch.cat(samples, dim=1)
    n_blocks = cat.shape[1] // block_size
    print(f" * Split into {n_blocks} blocks")
    return [cat[:, i * block_size : (i + 1) * block_size] for i in range(n_blocks)]


@torch.no_grad()
def get_calib_feat(model, tokenizer) -> dict[str, list[torch.Tensor]]:
    """Mean |activation| per input channel of every ``nn.Linear``, per calibration block."""
    stats: dict[str, list[torch.Tensor]] = {}

    def hook(module, inputs, output, name):
        x = inputs[0] if isinstance(inputs, tuple) else inputs
        mean_abs = x.view(-1, x.shape[-1]).abs().mean(dim=0).cpu().detach()
        stats.setdefault(name, []).append(mean_abs)

    handles = [
        m.register_forward_hook(partial(hook, name=name))
        for name, m in model.named_modules()
        if isinstance(m, nn.Linear)
    ]

    print("Collecting activation scales...")
    for input_ids in tqdm.tqdm(get_calib_dataset(tokenizer), desc="calibrating"):
        model(input_ids.to(model.device))

    for h in handles:
        h.remove()
    return stats
