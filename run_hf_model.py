#!/usr/bin/env python3
"""
run_hf_model.py
───────────────
Run ANY stock HuggingFace model with our custom CUDA/C++ kernels —
**zero model changes required**.

This script demonstrates the transparent aten-override layer:
  1. Loads a stock HF model (no custom code)
  2. Activates custom_ops_aten overrides
  3. Optionally patches RMSNorm modules
  4. Optionally quantizes weights to INT8
  5. Runs text generation
  6. Prints statistics showing which aten ops were intercepted

Tested with (all fit in 16 GB RAM):
  • TinyLlama/TinyLlama-1.1B-Chat-v1.0   (~4.4 GB float32)
  • Qwen/Qwen2-0.5B                       (~1.0 GB float32)
  • Qwen/Qwen2-1.5B                       (~6.0 GB float32)
  • microsoft/phi-2                        (~5.5 GB float32)

Usage:
  # Basic — runs TinyLlama with custom kernels:
  python run_hf_model.py

  # Specify a model + prompt:
  python run_hf_model.py --model Qwen/Qwen2-0.5B \\
                         --prompt "What is deep learning?"

  # Enable INT8 quantization + RMSNorm patching:
  python run_hf_model.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \\
                         --quantize --patch-rmsnorm

  # Verbose mode (log every intercepted op):
  python run_hf_model.py --verbose

  # Environment variable (no code changes needed):
  CUSTOM_OPS_ATEN=1 python -c "
      from transformers import pipeline
      pipe = pipeline('text-generation', model='TinyLlama/TinyLlama-1.1B-Chat-v1.0')
      print(pipe('Hello world'))
  "

Prerequisites:
  pip install torch transformers
  pip install -e .          # build the custom ops extension
"""

from __future__ import annotations

import argparse
import sys
import time

import torch


def main():
    parser = argparse.ArgumentParser(
        description="Run a stock HuggingFace model with custom CUDA/C++ kernels",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        help="HuggingFace model name or local path",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Explain how GPUs accelerate deep learning in 3 sentences:",
        help="Text prompt for generation",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=100,
        help="Max new tokens to generate",
    )
    parser.add_argument(
        "--patch-rmsnorm",
        action="store_true",
        default=True,
        help="Replace RMSNorm modules with custom_ops.rms_norm (default: on)",
    )
    parser.add_argument(
        "--no-patch-rmsnorm",
        action="store_false",
        dest="patch_rmsnorm",
    )
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Quantize Linear layers to INT8 (custom_ops.quantized_matmul)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Log every intercepted aten op",
    )
    parser.add_argument(
        "--no-custom-kernels",
        action="store_true",
        help="Run with native PyTorch only (for comparison)",
    )
    args = parser.parse_args()

    # ── banner ───────────────────────────────────────────────────
    print()
    print("=" * 62)
    print("  Stock HuggingFace Model + Custom Kernel Overrides")
    print("=" * 62)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n  Device : {device}")
    if device == "cuda":
        print(f"  GPU    : {torch.cuda.get_device_name(0)}")
    print(f"  Model  : {args.model}")
    print(f"  Prompt : \"{args.prompt[:60]}{'…' if len(args.prompt)>60 else ''}\"")

    # ── load stock HF model (unmodified) ─────────────────────────
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("\n  Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("  Loading model (stock HuggingFace, no modifications)...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float32,
        device_map=device,
    )
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    mem_mb = n_params * 4 / (1024 * 1024)
    print(f"  Parameters: {n_params/1e6:.1f}M  (~{mem_mb:.0f} MB float32)")

    # ── apply custom kernel overrides ────────────────────────────
    import custom_ops_aten

    if not args.no_custom_kernels:
        print()

        # 1) Module-level patches (RMSNorm)
        if args.patch_rmsnorm:
            custom_ops_aten.patch_hf_model(
                model, verbose=args.verbose
            )

        # 2) INT8 quantization
        if args.quantize:
            custom_ops_aten.quantize_hf_model(
                model, verbose=args.verbose
            )

        # 3) Aten-level dispatch interception
        custom_ops_aten.enable_custom_kernels(verbose=args.verbose)
    else:
        print("\n  (custom kernels DISABLED — running native PyTorch)")

    # ── generate ─────────────────────────────────────────────────
    input_ids = tokenizer.encode(args.prompt, return_tensors="pt").to(device)

    print(f"\n  Generating (max {args.max_tokens} tokens)...")

    with torch.no_grad():
        t0 = time.perf_counter()
        output_ids = model.generate(
            input_ids,
            max_new_tokens=args.max_tokens,
            do_sample=True,
            temperature=0.7,
            top_k=50,
        )
        t1 = time.perf_counter()

    num_gen = output_ids.shape[1] - input_ids.shape[1]
    tok_s = num_gen / (t1 - t0) if (t1 - t0) > 0 else 0
    text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    print(f"  Generated {num_gen} tokens in {t1-t0:.2f}s "
          f"({tok_s:.1f} tok/s)")
    print()
    print("  ┌─ Output ─────────────────────────────────────────────┐")
    for line in text.split("\n"):
        print(f"  │ {line}")
    print("  └──────────────────────────────────────────────────────┘")

    # ── show interception statistics ─────────────────────────────
    if not args.no_custom_kernels:
        print()
        print(custom_ops_aten.get_override_stats())

        # Show what each override maps to
        print()
        print("  How it works (no model code was changed):")
        print("  ┌──────────────────────────────────────────────────┐")
        print("  │  HF model calls       →  aten op    →  our kernel│")
        print("  ├──────────────────────────────────────────────────┤")
        print("  │  nn.Linear            →  aten::mm     → matmul   │")
        print("  │  nn.Linear (+ bias)   →  aten::addmm  → matmul   │")
        print("  │  F.silu / nn.SiLU     →  aten::silu   → silu     │")
        print("  │  F.softmax            →  aten::_soft.. → f.soft.  │")
        if args.patch_rmsnorm:
            print("  │  LlamaRMSNorm etc.   →  (patched)   → rms_norm │")
        if args.quantize:
            print("  │  nn.Linear (INT8)     →  (replaced)  → q_matmul │")
        print("  └──────────────────────────────────────────────────┘")

        # Disable overrides
        custom_ops_aten.disable_custom_kernels()

    print()
    print("=" * 62)
    print("  Done ✅")
    print("=" * 62)


if __name__ == "__main__":
    main()
