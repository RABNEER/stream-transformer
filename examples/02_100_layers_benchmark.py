"""
examples/02_100_layers_benchmark.py – 100-Layer GPU Depth-Invariance Benchmark
Author: Ranveer Kumar
"""

import os
import time
import torch
import torch.nn as nn
from stream_transformer import StreamEngine, MemoryProfiler

class CausalBlock(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads=12, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim)
        )
    def forward(self, x):
        norm = self.ln(x)
        attn_out, _ = self.attn(norm, norm, norm, is_causal=True)
        return x + attn_out + self.mlp(self.ln(x + attn_out))

def main():
    print("=" * 75)
    print(" 🚀 100-LAYER TRANSFORMER BENCHMARK (STREAMTRANSFORMER)")
    print(" Author: Ranveer Kumar")
    print("=" * 75)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dim = 768
    num_layers = 100
    shard_dir = "shards_100"
    os.makedirs(shard_dir, exist_ok=True)

    print(f"[SETUP] Initializing {num_layers} layers on disk...")
    for i in range(num_layers):
        p = os.path.join(shard_dir, f"layer_{i}.pt")
        if not os.path.exists(p):
            torch.save(CausalBlock(dim).state_dict(), p)

    resident = nn.ModuleDict({
        "wte": nn.Embedding(50257, dim),
        "lm_head": nn.Linear(dim, 50257, bias=False)
    })

    engine = StreamEngine(
        resident_modules=resident,
        layer_constructor=lambda: CausalBlock(dim),
        shard_dir=shard_dir,
        num_layers=num_layers,
        device=device
    )

    x = torch.randint(0, 50257, (1, 64), device=device)
    
    t0 = time.perf_counter()
    logits = engine(
        x,
        pre_layer_fn=lambda t, r: r["wte"](t),
        post_layer_fn=lambda t, r: r["lm_head"](t)
    )
    duration_ms = (time.perf_counter() - t0) * 1000

    print("-" * 75)
    print(f"• Status:           ✅ SUCCESS (100 Layers Computed with 0 Errors)")
    print(f"• Forward Latency:  {duration_ms:.2f} ms")
    MemoryProfiler.print_snapshot("100-Layer Final State", device=device)
    print("=" * 75)

if __name__ == "__main__":
    main()
