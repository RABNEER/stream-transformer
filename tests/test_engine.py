"""
tests/test_engine.py – Unit Test Suite for StreamTransformer
Author: Ranveer Kumar
"""

import os
import shutil
import unittest
import torch
import torch.nn as nn
from stream_transformer import StreamEngine, StreamTrainer, CheckpointSharder, MemoryProfiler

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

if __name__ == "__main__":
    unittest.main()
