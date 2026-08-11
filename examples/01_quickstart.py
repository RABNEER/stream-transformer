"""
examples/01_quickstart.py – 3-Line StreamTransformer Quickstart
Author: Ranveer Kumar
"""

import os
import torch
import torch.nn as nn
from stream_transformer import StreamEngine, MemoryProfiler

# 1. Define your standard Transformer Layer
class SimpleTransformerBlock(nn.Module):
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
        normed = self.ln(x)
        attn_out, _ = self.attn(normed, normed, normed)
        x = x + attn_out
        return x + self.mlp(self.ln(x))

def main():
    print("=" * 65)
    print(" 🚀 STREAMTRANSFORMER (STR) QUICKSTART DEMO")
    print("=" * 65)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dim = 768
    num_layers = 24
    shard_dir = "temp_shards"
    os.makedirs(shard_dir, exist_ok=True)

    # Prepare layer weights on disk/RAM
    print(f"[SETUP] Materializing {num_layers} layer shards in '{shard_dir}/'...")
    for i in range(num_layers):
        block = SimpleTransformerBlock(dim)
        torch.save(block.state_dict(), os.path.join(shard_dir, f"layer_{i}.pt"))

    # 2. Resident modules (Embeddings & Heads)
    resident = nn.ModuleDict({
        "embedding": nn.Embedding(50257, dim),
        "head": nn.Linear(dim, 50257, bias=False)
    })

    # 3. Instantiate Universal StreamEngine
    engine = StreamEngine(
        resident_modules=resident,
        layer_constructor=lambda: SimpleTransformerBlock(dim),
        shard_dir=shard_dir,
        num_layers=num_layers,
        device=device
    )

    # 4. Stream Input Tokens with O(1) Memory!
    input_tokens = torch.randint(0, 50257, (2, 64), device=device)
    
    def pre_fn(x, res):
        return res["embedding"](x)
        
    def post_fn(x, res):
        return res["head"](x)

    print("[RUNNING] Streaming forward pass across all 24 layers...")
    output_logits = engine(input_tokens, pre_layer_fn=pre_fn, post_layer_fn=post_fn)
    
    print(f"✅ Success! Output Logits Shape: {list(output_logits.shape)}")
    MemoryProfiler.print_snapshot("After Execution", device=device)

if __name__ == "__main__":
    main()
