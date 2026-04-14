#!/usr/bin/env python3
"""
run_inference.py
────────────────
End-to-end script that:

  1. Downloads a small LLaMA-architecture model from HuggingFace
  2. Loads its weights into our custom-kernel model
  3. (Optional) Quantizes weights to INT8 for 2× memory savings
  4. Runs text generation — all computation uses custom CUDA/C++ ops
  5. (Optional) Fine-tunes the HF model, then redeploys with custom ops

Tested with models that fit in 16 GB RAM:
  • TinyLlama/TinyLlama-1.1B-Chat-v1.0   (1.1B, ~4.4 GB float32)
  • openlm-research/open_llama_3b_v2      (3B,  ~12  GB float32)
  • meta-llama/Llama-2-7b-chat-hf         (7B, requires INT8 → ~7 GB)

Usage:
  # Inference (TinyLlama — fits easily on CPU or GPU)
  python run_inference.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \\
                          --prompt "Explain transformers in 3 sentences:"

  # Inference with INT8 quantization (halves memory)
  python run_inference.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \\
                          --quantize --prompt "What is CUDA?"

  # Fine-tune on a tiny dataset, then run inference with custom ops
  python run_inference.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \\
                          --finetune --prompt "Hello world"

Prerequisites:
  pip install torch transformers datasets accelerate
  pip install -e .    # build the custom ops extension
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch
import torch.nn as nn

# Our custom LLaMA model
from custom_llama import (
    CustomLlamaForCausalLM,
    LlamaConfig,
    load_hf_weights,
)


# =====================================================================
#  Helpers
# =====================================================================
def get_device() -> str:
    if torch.cuda.is_available():
        free_mem = torch.cuda.get_device_properties(0).total_mem
        print(f"  CUDA device: {torch.cuda.get_device_name(0)}")
        return "cuda"
    else:
        print("  No CUDA — running on CPU (slower, but all ops work)")
        return "cpu"


def print_banner(title: str):
    print()
    print("=" * 60)
    print(f"  {title}")
    print("=" * 60)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# =====================================================================
#  1. INFERENCE with custom ops
# =====================================================================
def run_inference(args):
    """Load model, optionally quantize, generate text."""
    print_banner("Custom-Kernel LLM Inference")
    device = get_device()

    # ── Load HuggingFace config ──
    from transformers import AutoConfig, AutoTokenizer

    print(f"\n  Model: {args.model}")
    hf_config = AutoConfig.from_pretrained(args.model)
    config = LlamaConfig.from_hf(hf_config)

    print(f"  Architecture: {config.num_hidden_layers} layers, "
          f"{config.hidden_size} hidden, "
          f"{config.num_attention_heads} Q-heads, "
          f"{config.num_key_value_heads} KV-heads")
    print(f"  Vocab: {config.vocab_size}, Max seq: {config.max_position_embeddings}")

    # ── Build custom model & load weights ──
    print("\n  Building custom-kernel model...")
    model = CustomLlamaForCausalLM(config)
    model = load_hf_weights(model, args.model, device=device)
    model.eval()

    # ── Optional INT8 quantization ──
    if args.quantize:
        print("\n  Quantizing to W8A16 INT8...")
        model.quantize_weights()
        # Report memory savings
        torch.cuda.empty_cache() if device == "cuda" else None

    # ── Tokenizer ──
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Generate ──
    prompt = args.prompt
    print(f"\n  Prompt: \"{prompt}\"")
    print(f"  Max new tokens: {args.max_tokens}")
    print(f"  Temperature: {args.temperature}")
    print()

    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

    print("  Generating", end="", flush=True)
    t0 = time.perf_counter()

    output_ids = model.generate(
        input_ids,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        eos_token_id=tokenizer.eos_token_id or 2,
    )

    t1 = time.perf_counter()
    num_generated = output_ids.shape[1] - input_ids.shape[1]
    tok_per_sec = num_generated / (t1 - t0) if (t1 - t0) > 0 else 0

    output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    print(f"\r  Generated {num_generated} tokens in {t1-t0:.2f}s "
          f"({tok_per_sec:.1f} tok/s)")
    print()
    print("  ┌─ Output ─────────────────────────────────────────┐")
    for line in output_text.split("\n"):
        print(f"  │ {line}")
    print("  └─────────────────────────────────────────────────────┘")

    # ── Show which custom ops were used ──
    print_banner("Custom Ops Used in This Run")
    ops_used = [
        ("rms_norm",          "Layer normalization (every layer, 2×)"),
        ("rope",              "Rotary position encoding (Q and K)"),
        ("flash_attention",   "Scaled dot-product attention"),
        ("swiglu",            "Gated MLP activation (fused SiLU × up)"),
        ("matmul",            "Linear projections (Q/K/V/O/gate/up/down/lm_head)"),
        ("fused_softmax",     "Token sampling from logits"),
        ("kv_cache_update",   "KV cache append (autoregressive decode)"),
    ]
    if args.quantize:
        ops_used.append(
            ("quantized_matmul", "INT8 dequant-on-the-fly linear layers"))

    for name, desc in ops_used:
        print(f"  ✓ custom_ops.{name:20s} — {desc}")


# =====================================================================
#  2. FINE-TUNE with HuggingFace, then deploy with custom ops
# =====================================================================
def run_finetune(args):
    """
    Fine-tune using HuggingFace Trainer (needs autograd), then
    load the fine-tuned weights into the custom-kernel model for
    fast inference.

    This is the realistic workflow:
      Train with autograd  →  Deploy with optimized custom kernels
    """
    print_banner("Fine-Tune → Deploy with Custom Kernels")
    device = get_device()

    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, AutoConfig,
        TrainingArguments, Trainer, DataCollatorForLanguageModeling,
    )
    from datasets import Dataset

    # ── Load HF model for training (needs autograd) ──
    print(f"\n  Loading {args.model} for fine-tuning...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    hf_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float32,
        device_map="cpu",
    )

    # Freeze most layers, only train last 2 layers + lm_head (parameter-efficient)
    for param in hf_model.parameters():
        param.requires_grad = False

    num_layers = hf_model.config.num_hidden_layers
    trainable_layers = [num_layers - 2, num_layers - 1]
    print(f"  Training layers: {trainable_layers} + lm_head "
          f"(rest frozen)")

    for idx in trainable_layers:
        for param in hf_model.model.layers[idx].parameters():
            param.requires_grad = True
    for param in hf_model.lm_head.parameters():
        param.requires_grad = True

    trainable = sum(p.numel() for p in hf_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in hf_model.parameters())
    print(f"  Trainable: {trainable/1e6:.1f}M / {total/1e6:.1f}M "
          f"({100*trainable/total:.1f}%)")

    # ── Tiny training dataset ──
    train_texts = [
        "The key innovation of transformers is the self-attention mechanism.",
        "Large language models learn patterns from vast amounts of text data.",
        "Fine-tuning adapts a pre-trained model to a specific task or domain.",
        "CUDA kernels enable parallel computation on NVIDIA GPUs.",
        "Quantization reduces model size by using lower-precision weights.",
        "Flash attention computes attention with O(N) memory instead of O(N²).",
        "RMSNorm is simpler and faster than LayerNorm for LLM training.",
        "Rotary positional embeddings encode position through rotation of Q and K.",
        "SwiGLU is a gated activation function used in modern LLM architectures.",
        "KV-caching avoids redundant computation during autoregressive generation.",
    ]

    tokenized = [tokenizer(t, truncation=True, max_length=128,
                           padding="max_length")
                 for t in train_texts]
    dataset = Dataset.from_dict({
        "input_ids": [t["input_ids"] for t in tokenized],
        "attention_mask": [t["attention_mask"] for t in tokenized],
    })

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False)

    # ── Training ──
    output_dir = os.path.join(os.path.dirname(__file__), "ft_output")
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=2,
        learning_rate=2e-5,
        weight_decay=0.01,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        fp16=False,
        dataloader_pin_memory=False,
    )

    trainer = Trainer(
        model=hf_model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )

    print("\n  Starting fine-tuning...")
    trainer.train()
    print("  ✓ Fine-tuning complete!")

    # ── Save fine-tuned model ──
    ft_path = os.path.join(output_dir, "finetuned")
    hf_model.save_pretrained(ft_path)
    tokenizer.save_pretrained(ft_path)
    print(f"  ✓ Saved fine-tuned model to {ft_path}")

    # ── Deploy with custom kernels ──
    print_banner("Deploying Fine-Tuned Model with Custom Kernels")

    hf_config = AutoConfig.from_pretrained(ft_path)
    config = LlamaConfig.from_hf(hf_config)

    custom_model = CustomLlamaForCausalLM(config)
    custom_model = load_hf_weights(custom_model, ft_path, device=device)
    custom_model.eval()

    if args.quantize:
        print("\n  Quantizing fine-tuned model to INT8...")
        custom_model.quantize_weights()

    # ── Generate with the fine-tuned custom-kernel model ──
    prompt = args.prompt
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

    print(f"\n  Generating from fine-tuned model...")
    print(f"  Prompt: \"{prompt}\"")

    t0 = time.perf_counter()
    output_ids = custom_model.generate(
        input_ids,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        eos_token_id=tokenizer.eos_token_id or 2,
    )
    t1 = time.perf_counter()

    output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    num_gen = output_ids.shape[1] - input_ids.shape[1]

    print(f"  Generated {num_gen} tokens in {t1-t0:.2f}s")
    print()
    print("  ┌─ Output (fine-tuned + custom kernels) ───────────┐")
    for line in output_text.split("\n"):
        print(f"  │ {line}")
    print("  └─────────────────────────────────────────────────────┘")

    # Cleanup
    if os.path.exists(output_dir):
        import shutil
        if args.cleanup:
            shutil.rmtree(output_dir)
            print(f"\n  Cleaned up {output_dir}")


# =====================================================================
#  3. Quick BENCHMARK — measure throughput of each custom op
# =====================================================================
def run_benchmark(args):
    """Micro-benchmark each custom op."""
    print_banner("Custom Op Micro-Benchmarks")
    device = get_device()

    B, N, H, D = 1, 128, 32, 64
    hidden = H * D
    inter = hidden * 4

    benchmarks = []

    def bench(name, fn, warmup=5, iters=50):
        for _ in range(warmup):
            fn()
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        if device == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        avg_ms = (t1 - t0) / iters * 1000
        benchmarks.append((name, avg_ms))
        print(f"  {name:25s}  {avg_ms:8.3f} ms")

    x = torch.randn(B, N, hidden, device=device)
    w = torch.ones(hidden, device=device)

    print(f"\n  Device: {device}, B={B}, N={N}, H={H}, D={D}\n")

    bench("rms_norm",
          lambda: torch.ops.custom_ops.rms_norm(x, w, 1e-5))

    from custom_llama import build_rope_cache
    cos, sin = build_rope_cache(N, D, device=torch.device(device))
    xr = torch.randn(B, N, H, D, device=device)
    bench("rope",
          lambda: torch.ops.custom_ops.rope(xr, cos, sin))

    q = torch.randn(B, H, N, D, device=device)
    k = torch.randn(B, H, N, D, device=device)
    v = torch.randn(B, H, N, D, device=device)
    bench("flash_attention",
          lambda: torch.ops.custom_ops.flash_attention(q, k, v, 1.0/8.0))

    g = torch.randn(B * N, inter, device=device)
    u = torch.randn(B * N, inter, device=device)
    bench("swiglu",
          lambda: torch.ops.custom_ops.swiglu(g, u))

    bench("silu",
          lambda: torch.ops.custom_ops.silu(g))

    a = torch.randn(B * N, hidden, device=device)
    bm = torch.randn(hidden, inter, device=device)
    bench("matmul",
          lambda: torch.ops.custom_ops.matmul(a, bm))

    bench("fused_softmax",
          lambda: torch.ops.custom_ops.fused_softmax(
              torch.randn(B, N, 32000, device=device)))

    cache = torch.zeros(B, H, 512, D, device=device)
    new_kv = torch.randn(B, H, 1, D, device=device)
    bench("kv_cache_update",
          lambda: torch.ops.custom_ops.kv_cache_update(cache, new_kv, 0))

    wi = torch.randint(-128, 127, (hidden, inter), dtype=torch.int8, device=device)
    sc = torch.randn(inter, device=device).abs() / 127.0
    bench("quantized_matmul",
          lambda: torch.ops.custom_ops.quantized_matmul(a, wi, sc))


# =====================================================================
#  Main
# =====================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Run inference / fine-tune / benchmark with custom LLM kernels",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Simple inference with TinyLlama
  python run_inference.py --prompt "What is machine learning?"

  # INT8 quantized inference (half memory)
  python run_inference.py --quantize --prompt "Explain CUDA kernels"

  # Fine-tune then deploy with custom kernels
  python run_inference.py --finetune --prompt "Tell me about attention"

  # Micro-benchmark all custom ops
  python run_inference.py --benchmark
""",
    )

    parser.add_argument(
        "--model", type=str,
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        help="HuggingFace model name or local path (default: TinyLlama-1.1B)")
    parser.add_argument(
        "--prompt", type=str,
        default="Explain the transformer architecture in simple terms:",
        help="Text prompt for generation")
    parser.add_argument(
        "--max-tokens", type=int, default=128,
        help="Maximum new tokens to generate (default: 128)")
    parser.add_argument(
        "--temperature", type=float, default=0.7,
        help="Sampling temperature (default: 0.7)")
    parser.add_argument(
        "--top-k", type=int, default=50,
        help="Top-k sampling (default: 50)")
    parser.add_argument(
        "--quantize", action="store_true",
        help="Quantize weights to INT8 (W8A16) for 2× memory savings")
    parser.add_argument(
        "--finetune", action="store_true",
        help="Fine-tune the model first, then deploy with custom kernels")
    parser.add_argument(
        "--benchmark", action="store_true",
        help="Run micro-benchmarks of each custom op")
    parser.add_argument(
        "--cleanup", action="store_true", default=True,
        help="Remove fine-tune output directory after deployment")

    args = parser.parse_args()

    # ── Route to the right mode ──
    if args.benchmark:
        run_benchmark(args)
    elif args.finetune:
        run_finetune(args)
    else:
        run_inference(args)

    print()
    print("=" * 60)
    print("  Done ✅")
    print("=" * 60)


if __name__ == "__main__":
    main()
