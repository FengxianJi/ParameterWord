"""One compiler per backbone, serialized by the workbench."""

from functools import lru_cache
import torch
from parameterword_arch.models.writer import BlockWriter


@lru_cache(maxsize=2)
def get_writer(model):
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable. Start the Studio GPU worker.")
    return BlockWriter(model)
