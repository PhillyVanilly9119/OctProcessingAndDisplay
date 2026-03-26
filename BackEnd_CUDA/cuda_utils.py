"""
cuda_utils.py
=============
GPU device detection, initialisation, and memory-management helpers.

Usage
-----
    from BackEnd_CUDA.cuda_utils import (
        is_cuda_available, get_gpu_info, CudaContext
    )

    if is_cuda_available():
        ctx = CudaContext()          # initialise and activate context
        ...
        ctx.detach()
"""

from __future__ import annotations

import logging
from typing import List, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Device detection
# ---------------------------------------------------------------------------

def is_cuda_available() -> bool:
    """Return True if at least one CUDA-capable NVIDIA GPU is present
    *and* pycuda + the CUDA toolkit are installed."""
    try:
        import pycuda.driver as cuda
        cuda.init()
        return cuda.Device.count() > 0
    except Exception:
        return False


def get_gpu_info() -> List[dict]:
    """Return a list of dicts with basic info for every detected GPU.

    Each dict has keys: ``index``, ``name``, ``total_memory_mb``,
    ``compute_capability``.  Returns an empty list when no GPU is found.
    """
    try:
        import pycuda.driver as cuda
        cuda.init()
        infos = []
        for i in range(cuda.Device.count()):
            dev = cuda.Device(i)
            infos.append({
                "index": i,
                "name": dev.name(),
                "total_memory_mb": dev.total_memory() // (1024 ** 2),
                "compute_capability": dev.compute_capability(),
            })
        return infos
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Context manager
# ---------------------------------------------------------------------------

class CudaContext:
    """Thin RAII wrapper around a pyCUDA device context.

    Parameters
    ----------
    device_index : int
        Which GPU to use.  Defaults to 0 (first device).
    flags : int
        pycuda.driver context flags (default: SCHED_AUTO).
    """

    def __init__(self, device_index: int = 0, flags: int = 0):
        import pycuda.driver as cuda
        cuda.init()
        self._device  = cuda.Device(device_index)
        self._context = self._device.make_context(flags=flags)
        logger.info("CUDA context created on '%s'", self._device.name())

    # Context-manager protocol ------------------------------------------- #
    def __enter__(self) -> "CudaContext":
        return self

    def __exit__(self, *_):
        self.detach()

    # -------------------------------------------------------------------- #
    def detach(self) -> None:
        """Pop and detach the CUDA context."""
        try:
            self._context.pop()
            self._context.detach()
            logger.info("CUDA context detached.")
        except Exception as exc:
            logger.warning("Could not cleanly detach CUDA context: %s", exc)

    @property
    def device(self):
        return self._device

    @property
    def context(self):
        return self._context


# ---------------------------------------------------------------------------
# GPU memory helpers
# ---------------------------------------------------------------------------

def to_gpu(array, dtype=None):
    """Copy a NumPy array to GPU memory and return a pycuda.gpuarray.GPUArray.

    Parameters
    ----------
    array : np.ndarray
    dtype : optional numpy dtype to cast to before upload
    """
    import numpy as np
    import pycuda.gpuarray as gpuarray
    if dtype is not None:
        array = array.astype(dtype)
    arr = np.ascontiguousarray(array)
    return gpuarray.to_gpu(arr)


def from_gpu(gpu_array) -> "np.ndarray":
    """Download a pycuda.gpuarray.GPUArray to a NumPy array."""
    return gpu_array.get()


def ceil_div(n: int, d: int) -> int:
    """Integer ceiling division."""
    return (n + d - 1) // d


def launch_config(n_elements: int, threads_per_block: int = 256) -> tuple:
    """Return (grid_size, block_size) for a simple 1-D CUDA launch."""
    return ceil_div(n_elements, threads_per_block), threads_per_block
