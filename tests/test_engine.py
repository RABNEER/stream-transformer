"""
tests/test_engine.py – Comprehensive Unit Tests for StreamTransformer v0.2.0
Author: Ranveer Kumar
"""

import os
import sys
import shutil
import unittest
import torch
import torch.nn as nn

# Ensure root directory is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from stream_transformer import StreamEngine, StreamTrainer, StreamKVCache, CheckpointSharder, MemoryProfiler
from stream_transformer.models import LlamaDecoderBlock, RMSNorm

class MockBlock(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.fc = nn.Linear(dim, dim)
    def forward(self, x):
        return self.fc(x)

class TestStreamTransformer(unittest.TestCase):
    def setUp(self):
        self.shard_dir = "test_temp_shards"
        os.makedirs(self.shard_dir, exist_ok=True)
        self.dim = 64
        self.num_layers = 4
        
        for i in range(self.num_layers):
            torch.save(MockBlock(self.dim).state_dict(), os.path.join(self.shard_dir, f"layer_{i}.pt"))

    def tearDown(self):
        if os.path.exists(self.shard_dir):
            shutil.rmtree(self.shard_dir)

    def test_forward_stream(self):
        resident = nn.ModuleDict({"head": nn.Identity()})
        engine = StreamEngine(
            resident_modules=resident,
            layer_constructor=lambda: MockBlock(self.dim),
            shard_dir=self.shard_dir,
            num_layers=self.num_layers,
            device="cpu"
        )
        x = torch.randn(2, 8, self.dim)
        out = engine(x)
        self.assertEqual(out.shape, (2, 8, self.dim))

    def test_llama_block_and_kv_cache(self):
        dim = 128
        n_heads = 4
        n_kv_heads = 2
        block = LlamaDecoderBlock(dim=dim, n_heads=n_heads, n_kv_heads=n_kv_heads, head_dim=32, hidden_dim=256)
        kv_cache = StreamKVCache(num_layers=2)

        # Prefill token sequence (length 4)
        x = torch.randn(1, 4, dim)
        out1 = block(x, layer_idx=0, kv_cache=kv_cache)
        self.assertEqual(out1.shape, (1, 4, dim))

        # Decode token sequence (length 1)
        x_new = torch.randn(1, 1, dim)
        out2 = block(x_new, layer_idx=0, kv_cache=kv_cache)
        self.assertEqual(out2.shape, (1, 1, dim))

if __name__ == "__main__":
    unittest.main()
