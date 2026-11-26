"""Quantize a Hugging Face causal LM and report WikiText-2 perplexity."""

from __future__ import annotations

import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from quantization import (
    pseudo_quantize_awq,
    pseudo_quantize_awq_naive,
    pseudo_quantize_mixed_precision,
    pseudo_quantize_model_weights,
)
from utils import evaluate, get_calib_feat, get_device

METHODS = ("mixed", "awq", "awq_naive", "naive_zeropoint")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--model_name", "--model", dest="model_name", required=True,
                   help="any Hugging Face causal LM, e.g. meta-llama/Meta-Llama-3-8B")
    p.add_argument("--a_bits", type=int, default=4, help="activation bit-width")
    p.add_argument("--w_bits", type=int, default=4, help="weight bit-width")
    p.add_argument("--q_group_size", type=int, default=128, help="quantization group size")
    p.add_argument("--salient_weight_p", type=int, default=1,
                   help="percent of salient input channels to protect (mixed / awq_naive)")
    p.add_argument("--scaling_factor", type=float, default=1.0, help="constant scale for awq_naive")
    p.add_argument("--scales_out", default=None,
                   help="optional path to dump the AWQ scales as JSON (awq only)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    print(args)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=torch.float32).to(device)

    print(f"full precision ppl: {evaluate(model, tokenizer).item():.4f}")

    if args.method == "naive_zeropoint":  # weight-only baseline
        args.a_bits = None
        pseudo_quantize_model_weights(model, w_bit=args.w_bits, q_group_size=args.q_group_size)
    else:
        feats = get_calib_feat(model, tokenizer)
        common = dict(w_bit=args.w_bits, a_bit=args.a_bits, q_group_size=args.q_group_size, input_feat=feats)
        if args.method == "mixed":
            pseudo_quantize_mixed_precision(model, salient_weight_p=args.salient_weight_p, **common)
        elif args.method == "awq_naive":
            pseudo_quantize_awq_naive(model, salient_weight_p=args.salient_weight_p,
                                      scaling_factor=args.scaling_factor, **common)
        else:
            scales = pseudo_quantize_awq(model, **common)
            if args.scales_out:
                with open(args.scales_out, "w") as f:
                    json.dump(scales, f)

    print(f"quantized (W{args.w_bits}A{args.a_bits}) ppl: {evaluate(model, tokenizer).item():.4f}")


if __name__ == "__main__":
    main()
