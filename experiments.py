"""Sweep a quantization hyper-parameter and save perplexities to JSON.

Example:
    python experiments.py --method mixed --sweep salient --out results/salient_sweep.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from quantization import (
    pseudo_quantize_awq,
    pseudo_quantize_mixed_precision,
    pseudo_quantize_model_weights,
)
from utils import evaluate, get_calib_feat, get_device

SWEEPS = {
    "salient": ("salient_weight_p", [1, 2, 4, 8, 16, 32, 64]),
    "group": ("q_group_size", [16, 32, 64, 128, 256, 512]),
    "a_bits": ("a_bits", [16, 12, 10, 8, 7, 6, 5, 4, 3]),
}


def run_once(model_name, method, w_bits, a_bits, q_group_size, salient_weight_p, device):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32).to(device)

    if method == "naive_zeropoint":
        pseudo_quantize_model_weights(model, w_bit=w_bits, q_group_size=q_group_size)
    else:
        feats = get_calib_feat(model, tokenizer)
        common = dict(w_bit=w_bits, a_bit=a_bits, q_group_size=q_group_size, input_feat=feats)
        if method == "mixed":
            pseudo_quantize_mixed_precision(model, salient_weight_p=salient_weight_p, **common)
        else:
            pseudo_quantize_awq(model, **common)
    return evaluate(model, tokenizer).item()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=["mixed", "awq", "naive_zeropoint"], required=True)
    p.add_argument("--sweep", choices=list(SWEEPS), required=True)
    p.add_argument("--model_name", default="meta-llama/Meta-Llama-3-8B")
    p.add_argument("--w_bits", type=int, default=4)
    p.add_argument("--a_bits", type=int, default=4)
    p.add_argument("--q_group_size", type=int, default=128)
    p.add_argument("--salient_weight_p", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    device = get_device()
    key, values = SWEEPS[args.sweep]
    results = {}
    for value in values:
        cfg = dict(w_bits=args.w_bits, a_bits=args.a_bits,
                   q_group_size=args.q_group_size, salient_weight_p=args.salient_weight_p)
        cfg[key] = value
        ppl = run_once(args.model_name, args.method, device=device, **cfg)
        print(f"{args.method} {key}={value}: ppl={ppl:.4f}")
        results[value] = ppl

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(
        {"model": args.model_name, "method": args.method, "sweep": key, "results": results}, indent=2))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
