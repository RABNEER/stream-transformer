"""
StreamTransformer (STR): Depth-Invariant Layer-Streaming Engine for PyTorch
Author: Ranveer Kumar (Independent AI Researcher)
"""

from stream_transformer.engine import StreamEngine, StreamTransformer
from stream_transformer.trainer import StreamTrainer
from stream_transformer.sharder import CheckpointSharder
from stream_transformer.prefetcher import AsyncLayerPrefetcher
from stream_transformer.utils import MemoryProfiler

__version__ = "0.1.0"
__author__ = "Ranveer Kumar"

__all__ = [
    "StreamEngine",
    "StreamTransformer",
    "StreamTrainer",
    "CheckpointSharder",
    "AsyncLayerPrefetcher",
    "MemoryProfiler",
]
