"""
stream_transformer/engine.py – Universal PyTorch Layer-Streaming Engine
Decouples Transformer depth (L) from GPU VRAM, achieving O(1) memory complexity.
Author: Ranveer Kumar (Independent AI Researcher)
"""

import os
import time
import torch
import torch.nn as nn
from typing import List, Callable, Optional, Union, Dict, Any
from stream_transformer.prefetcher import AsyncLayerPrefetcher

class StreamEngine(nn.Module):
    """
    Universal Layer-Streaming Engine for any PyTorch Sequential / Decoder Transformer.
    Executes one layer block at a time on GPU, keeping peak VRAM strictly constant O(1).
    """
    def __init__(
        self,
        resident_modules: nn.ModuleDict,
        layer_constructor: Callable[[], nn.Module],
        shard_dir: str = "model_shards",
        num_layers: int = 12,
        device: Optional[str] = None,
        prefetch: bool = True
    ):
        super().__init__()
        self.resident = resident_modules
        self.layer_constructor = layer_constructor
        self.shard_dir = shard_dir
        self.num_layers = num_layers
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.prefetch = prefetch and (self.device == 'cuda')
        
        # Initialize asynchronous PCIe prefetcher
        self.prefetcher = AsyncLayerPrefetcher(self._load_shard_from_disk, enabled=self.prefetch)

    def _load_shard_from_disk(self, layer_idx: int) -> Dict[str, torch.Tensor]:
        shard_path = os.path.join(self.shard_dir, f"layer_{layer_idx}.pt")
        return torch.load(shard_path, map_location="cpu", weights_only=False)

    def forward(
        self,
        x: torch.Tensor,
        pre_layer_fn: Optional[Callable[[torch.Tensor, nn.ModuleDict], torch.Tensor]] = None,
        post_layer_fn: Optional[Callable[[torch.Tensor, nn.ModuleDict], torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Executes sequential layer streaming forward pass.
        Peak GPU VRAM is strictly O(1 layer).
        """
        # 1. Resident pre-processing (e.g. token + positional embeddings)
        if pre_layer_fn:
            x = pre_layer_fn(x, self.resident)

        # 2. Layer-by-Layer streaming execution
        if self.prefetch and self.num_layers > 1:
            self.prefetcher.prefetch(1)

        for l in range(self.num_layers):
            state_dict = self.prefetcher.fetch(l)

            # Prefetch subsequent layer asynchronously while GPU is computing
            if self.prefetch and (l + 1 < self.num_layers):
                self.prefetcher.prefetch(l + 1)

            # Stage layer on GPU
            block = self.layer_constructor().to(self.device)
            block.load_state_dict(state_dict)
            block.eval()

            # GPU Forward Computation
            with torch.no_grad():
                x = block(x)

            # Evict layer immediately from GPU VRAM
            del block, state_dict
            if self.device == 'cuda':
                torch.cuda.empty_cache()

        # 3. Resident post-processing (e.g. final LayerNorm + LM Head projection)
        if post_layer_fn:
            x = post_layer_fn(x, self.resident)

        return x

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 0.7,
        top_k: int = 40,
        pre_layer_fn: Optional[Callable] = None,
        post_layer_fn: Optional[Callable] = None,
        eos_token_id: Optional[int] = 50256
    ) -> torch.Tensor:
        """
        Autoregressive next-token generation with depth-invariant streaming.
        """
        for _ in range(max_new_tokens):
            idx_cond = input_ids if input_ids.size(1) <= 512 else input_ids[:, -512:]
            logits = self.forward(idx_cond, pre_layer_fn, post_layer_fn)
            logits = logits[:, -1, :] / temperature
            
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
                
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat((input_ids, next_token), dim=1)
            
            if eos_token_id is not None and next_token.item() == eos_token_id:
                break
                
        return input_ids

# Convenient aliases
StreamTransformer = StreamEngine
