"""
stream_transformer/kv_cache.py – Layer-Wise Streaming KV Cache Engine
Maintains past Key/Value tensors in pinned host RAM, streaming only the active layer's slice to GPU.
Eliminates O(T^2) recomputation for O(1) token decode speed.
Author: Ranveer Kumar (Independent AI Researcher)
"""

import torch
from typing import Dict, Optional, Tuple, List

class StreamKVCache:
    """
    Manages Layer-Wise Key-Value Cache stored in pinned host memory.
    Streams only the requested layer's KV slice to the compute device.
    """
    def __init__(self, num_layers: int, max_seq_len: int = 4096, pin_memory: bool = True):
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.pin_memory = pin_memory and torch.cuda.is_available()
        
        # Slices stored per layer: Dict[layer_idx, Tuple[k_tensor, v_tensor]]
        self.k_cache: List[Optional[torch.Tensor]] = [None] * num_layers
        self.v_cache: List[Optional[torch.Tensor]] = [None] * num_layers
        self.seen_tokens: int = 0

    def reset(self):
        """Resets the KV cache state."""
        self.k_cache = [None] * self.num_layers
        self.v_cache = [None] * self.num_layers
        self.seen_tokens = 0

    def update_and_fetch(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Appends new K, V projections to layer cache and returns full active K, V tensors on compute device.
        """
        # Shape of k_new, v_new: [batch_size, num_heads, seq_len, head_dim] or [batch_size, seq_len, num_heads, head_dim]
        k_past = self.k_cache[layer_idx]
        v_past = self.v_cache[layer_idx]

        if k_past is None:
            # First token / Prefill phase
            k_full = k_new
            v_full = v_new
        else:
            # Decode phase: concatenate past KV with new token KV along seq_len dimension (dim=2)
            k_past_dev = k_past.to(device, non_blocking=True)
            v_past_dev = v_past.to(device, non_blocking=True)
            k_full = torch.cat([k_past_dev, k_new], dim=2)
            v_full = torch.cat([v_past_dev, v_new], dim=2)

        # Store updated cache back to pinned CPU memory
        k_cpu = k_full.detach().to("cpu", non_blocking=True)
        v_cpu = v_full.detach().to("cpu", non_blocking=True)

        if self.pin_memory:
            if not k_cpu.is_pinned():
                k_cpu = k_cpu.pin_memory()
            if not v_cpu.is_pinned():
                v_cpu = v_cpu.pin_memory()

        self.k_cache[layer_idx] = k_cpu
        self.v_cache[layer_idx] = v_cpu

        return k_full, v_full

    def update_seen_tokens(self, num_new_tokens: int):
        self.seen_tokens += num_new_tokens
