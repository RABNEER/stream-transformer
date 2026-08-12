"""
examples/04_llama_streaming_kv.py – Modern LLaMA-3 Block Streaming with Layer-Wise KV Cache
Demonstrates:
- LLaMA-3 Style Decoder Block with RMSNorm, RoPE, and GQA
- Layer-Wise Streaming KV-Cache (Fast O(1) Autoregressive Generation)
- CUDA Streams Double-Buffering
Author: Ranveer Kumar
"""

import os
import sys
import time
import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

from stream_transformer import StreamEngine, MemoryProfiler
from stream_transformer.models import LlamaDecoderBlock

def main():
    print("=" * 75)
    print(" 🚀 STREAMTRANSFORMER v0.2: LLAMA-3 BLOCK STREAMING & KV-CACHE")
    print("=" * 75)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dim = 512
    n_heads = 8
    n_kv_heads = 2
    head_dim = 64
    hidden_dim = 1024
    num_layers = 16
    shard_dir = "llama_test_shards"
    os.makedirs(shard_dir, exist_ok=True)

    print(f"[SETUP] Initializing {num_layers} LLaMA-style blocks in '{shard_dir}/'...")
    for i in range(num_layers):
        block = LlamaDecoderBlock(
            dim=dim, n_heads=n_heads, n_kv_heads=n_kv_heads,
            head_dim=head_dim, hidden_dim=hidden_dim
        )
        torch.save(block.state_dict(), os.path.join(shard_dir, f"layer_{i}.pt"))

    # Resident Embeddings & Head
    resident = nn.ModuleDict({
        "embed_tokens": nn.Embedding(32000, dim),
        "lm_head": nn.Linear(dim, 32000, bias=False)
    })

    # StreamEngine with CUDA Double-Buffering & KV Cache
    engine = StreamEngine(
        resident_modules=resident,
        layer_constructor=lambda: LlamaDecoderBlock(
            dim=dim, n_heads=n_heads, n_kv_heads=n_kv_heads,
            head_dim=head_dim, hidden_dim=hidden_dim
        ),
        shard_dir=shard_dir,
        num_layers=num_layers,
        device=device,
        use_double_buffer=True
    )

    # Prompt sequence
    prompt_tokens = torch.randint(0, 32000, (1, 32), device=device)

    print("[GENERATION] Launching fast autoregressive generation with KV caching...")
    t0 = time.perf_counter()
    output_tokens = engine.generate(
        prompt_tokens,
        max_new_tokens=20,
        temperature=0.7,
        pre_layer_fn=lambda x, res: res["embed_tokens"](x),
        post_layer_fn=lambda x, res: res["lm_head"](x)
    )
    total_time_ms = (time.perf_counter() - t0) * 1000

    print("-" * 75)
    print(f"✅ Success! Generated {output_tokens.shape[1] - 32} tokens.")
    print(f"• Total Generation Time: {total_time_ms:.2f} ms")
    print(f"• Throughput:             {(output_tokens.shape[1] - 32) / (total_time_ms / 1000):.2f} tokens/sec")
    MemoryProfiler.print_snapshot("After LLaMA Streaming", device=device)
    print("=" * 75)

if __name__ == "__main__":
    main()
