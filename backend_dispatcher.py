"""
backend_dispatcher.py
=====================
Automatic CPU / GPU backend selection for OCT reconstruction.

Usage
-----
    from backend_dispatcher import get_reconstruction_manager

    Manager = get_reconstruction_manager()   # returns the right class
    mgr = Manager()
    result = mgr._run_reconstruction_from_json(buffer, "DefaultReconParams")

How it works
------------
1. Check whether pycuda is installed and at least one NVIDIA GPU is visible.
2. If yes  → return ``OctReconstructionManagerCUDA`` (GPU backend).
3. If no   → return ``OctReconstructionManager``     (optimised CPU backend).

The *force* parameter lets callers override the automatic selection:
    get_reconstruction_manager(force="cpu")   # always CPU
    get_reconstruction_manager(force="cuda")  # always GPU (raises if unavailable)
"""

from __future__ import annotations

import logging
import sys
from typing import Optional, Type

# typing.Literal requires Python 3.8+; use a compat shim for 3.7
if sys.version_info >= (3, 8):  # noqa: UP036
    from typing import Literal
else:
    try:
        from typing_extensions import Literal
    except ImportError:
        Literal = str  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------

def is_cuda_available() -> bool:
    """Return True if a CUDA-capable GPU is present and pycuda is installed."""
    try:
        import pycuda.driver as cuda
        cuda.init()
        available = cuda.Device.count() > 0
        if available:
            names = [cuda.Device(i).name() for i in range(cuda.Device.count())]
            logger.info("CUDA device(s) found: %s", names)
        return available
    except Exception as exc:
        logger.debug("CUDA not available: %s", exc)
        return False


def get_reconstruction_manager(
    force=None,  # Optional[Literal["cpu", "cuda"]]
) -> Type:
    """Return the appropriate reconstruction manager class.

    Parameters
    ----------
    force : {"cpu", "cuda"} or None
        Override automatic detection:
        - ``"cpu"``  → always use the CPU backend.
        - ``"cuda"`` → always use the GPU backend (raises ``RuntimeError``
                        if no GPU is available or pycuda is not installed).
        - ``None`` (default) → auto-detect.

    Returns
    -------
    type
        Either ``OctReconstructionManagerCUDA`` or ``OctReconstructionManager``.
    """
    use_cuda: bool

    if force == "cpu":
        use_cuda = False
    elif force == "cuda":
        if not is_cuda_available():
            raise RuntimeError(
                "force='cuda' requested but no CUDA-capable GPU was found "
                "or pycuda is not installed."
            )
        use_cuda = True
    else:
        use_cuda = is_cuda_available()

    if use_cuda:
        try:
            from BackEnd_CUDA.octreconstructionmanager_cuda import (
                OctReconstructionManagerCUDA,
            )
            logger.info("Using GPU backend (OctReconstructionManagerCUDA).")
            return OctReconstructionManagerCUDA
        except ImportError as exc:
            logger.warning(
                "GPU backend import failed (%s). Falling back to CPU.", exc
            )

    from BackEnd.octreconstructionmanager import OctReconstructionManager  # type: ignore
    logger.info("Using CPU backend (OctReconstructionManager).")
    return OctReconstructionManager


# ---------------------------------------------------------------------------
# Convenience singleton (module-level lazy initialisation)
# ---------------------------------------------------------------------------

_manager_instance: Optional[object] = None


def get_manager_instance(**kwargs) -> object:
    """Return a cached singleton instance of the appropriate backend manager.

    Keyword args are forwarded to the manager's ``__init__`` on first call
    and ignored on subsequent calls.
    """
    global _manager_instance
    if _manager_instance is None:
        ManagerClass = get_reconstruction_manager()
        _manager_instance = ManagerClass(**kwargs)
    return _manager_instance


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    force_arg = sys.argv[1] if len(sys.argv) > 1 else None
    Mgr = get_reconstruction_manager(force=force_arg)
    print(f"Selected backend: {Mgr.__name__}")
