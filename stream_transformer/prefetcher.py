"""
stream_transformer/prefetcher.py – Asynchronous PCIe / Pinned Memory Prefetch Pipeline
Author: Ranveer Kumar (Independent AI Researcher)
"""

import os
import torch
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, Any

class AsyncLayerPrefetcher:
    """
    Asynchronous layer loader using pinned host memory and multi-threading
    to overlap CPU-to-GPU PCIe transfers with active GPU tensor computation.
    """
    def __init__(self, layer_loader_fn: Callable[[int], Dict[str, torch.Tensor]], enabled: bool = True):
        self.loader = layer_loader_fn
        self.enabled = enabled and torch.cuda.is_available()
        self.executor = ThreadPoolExecutor(max_workers=1) if self.enabled else None
        self._future = None

    def prefetch(self, next_layer_idx: int):
        """Dispatches an asynchronous host-to-device preparation job for the next layer."""
        if self.enabled:
            self._future = self.executor.submit(self._load_and_pin, next_layer_idx)

    def _load_and_pin(self, layer_idx: int) -> Dict[str, torch.Tensor]:
        state_dict = self.loader(layer_idx)
        if torch.cuda.is_available():
            for k in state_dict.keys():
                if isinstance(state_dict[k], torch.Tensor) and not state_dict[k].is_pinned():
                    state_dict[k] = state_dict[k].pin_memory()
        return state_dict

    def fetch(self, layer_idx: int) -> Dict[str, torch.Tensor]:
        """Retrieves the prefetched layer state dictionary or loads synchronously."""
        if self.enabled and self._future is not None:
            state_dict = self._future.result()
            self._future = None
            return state_dict
        return self.loader(layer_idx)

    def shutdown(self):
        if self.executor is not None:
            self.executor.shutdown(wait=False)
