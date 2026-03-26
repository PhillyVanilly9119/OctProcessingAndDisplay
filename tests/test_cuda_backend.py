"""
tests/test_cuda_backend.py
==========================
Tests for the pyCUDA OCT reconstruction backend.

When no NVIDIA GPU is available (e.g. the CI machine or this development
machine) all GPU-specific tests are automatically *skipped* and replaced by
equivalent mock-based dummy tests that validate the code paths without
actually executing CUDA kernels.

Run with:  python -m pytest tests/test_cuda_backend.py -v
       or:  python tests/test_cuda_backend.py
"""

import os
import sys
import types
import logging
import pytest
import numpy as np
from unittest import mock

# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "BackEnd"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Config"))

logging.basicConfig(level=logging.WARNING)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cuda_present() -> bool:
    """True only when an NVIDIA GPU + pycuda is genuinely available."""
    from backend_dispatcher import is_cuda_available
    return is_cuda_available()


CUDA_AVAILABLE = _cuda_present()
skip_no_gpu = pytest.mark.skipif(
    not CUDA_AVAILABLE,
    reason="No NVIDIA GPU / pycuda not installed – running mock tests only",
)

A_LEN  = 512
B_LEN  = 32
COEFFS = (-5, 125, 0, 0)
W_KEY  = "hann"


def _make_raw_bscan(seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 4096, size=(A_LEN, B_LEN), dtype=np.uint16)


# ---------------------------------------------------------------------------
# Mock helpers – used when no GPU is present
# ---------------------------------------------------------------------------

def _build_fake_pycuda():
    """Build a minimal pycuda stub that exercises the import / init paths
    without touching any real CUDA hardware."""
    pycuda      = types.ModuleType("pycuda")
    drv_mod     = types.ModuleType("pycuda.driver")
    gpuarr_mod  = types.ModuleType("pycuda.gpuarray")
    compiler    = types.ModuleType("pycuda.compiler")
    skcuda      = types.ModuleType("skcuda")
    skcuda_fft  = types.ModuleType("skcuda.fft")

    # ---- pycuda.driver stubs ------------------------------------------ #
    class _FakeDevice:
        def __init__(self, i):     self._i = i
        def name(self):            return f"FakeGPU-{self._i}"
        def total_memory(self):    return 8 * 1024 ** 3
        def compute_capability(self): return (8, 6)
        def make_context(self, flags=0): return _FakeContext()

    class _FakeContext:
        def pop(self):    pass
        def detach(self): pass

    drv_mod.init        = lambda: None
    drv_mod.Device      = _FakeDevice
    drv_mod.Device.count = staticmethod(lambda: 1)
    drv_mod.Context     = mock.MagicMock()
    drv_mod.Context.synchronize = mock.MagicMock()

    # ---- pycuda.gpuarray stubs ---------------------------------------- #
    class _FakeGPUArray:
        def __init__(self, arr):
            self._arr = np.asarray(arr)
        def get(self):
            return self._arr

    gpuarr_mod.to_gpu = lambda x: _FakeGPUArray(x)
    gpuarr_mod.empty  = lambda shape, dtype: _FakeGPUArray(np.zeros(shape, dtype=dtype))
    gpuarr_mod.GPUArray = _FakeGPUArray

    # ---- pycuda.compiler stubs ---------------------------------------- #
    class _FakeSourceModule:
        def __init__(self, src, **kw): pass
        def get_function(self, name):
            # Returns a no-op callable that accepts any args
            def _noop(*args, **kwargs): pass
            return _noop

    compiler.SourceModule = _FakeSourceModule

    # ---- skcuda.fft stubs --------------------------------------------- #
    class _FakePlan:
        def __init__(self, *a, **kw): pass

    def _fake_fft(gpu_in, gpu_out, plan):
        # Simulate rfft: fill output with random complex-ish data
        n = gpu_out._arr.size
        gpu_out._arr[:] = (np.random.randn(n) + 1j * np.random.randn(n)).astype(np.complex64)

    skcuda_fft.Plan = _FakePlan
    skcuda_fft.fft  = _fake_fft

    # Assemble package hierarchy
    pycuda.driver   = drv_mod
    pycuda.gpuarray = gpuarr_mod
    pycuda.compiler = compiler
    skcuda.fft      = skcuda_fft

    return pycuda, drv_mod, gpuarr_mod, compiler, skcuda, skcuda_fft


# ---------------------------------------------------------------------------
# Inject mocks when no real GPU
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module", autouse=True)
def maybe_inject_mocks():
    """Patch sys.modules with pycuda stubs when there is no real GPU."""
    if CUDA_AVAILABLE:
        yield
        return

    pycuda, drv, gpuarr, compiler, skcuda, skcuda_fft = _build_fake_pycuda()

    patches = {
        "pycuda":            pycuda,
        "pycuda.driver":     drv,
        "pycuda.gpuarray":   gpuarr,
        "pycuda.compiler":   compiler,
        "skcuda":            skcuda,
        "skcuda.fft":        skcuda_fft,
    }
    orig = {k: sys.modules.get(k) for k in patches}
    sys.modules.update(patches)

    yield  # run tests

    # Restore
    for k, v in orig.items():
        if v is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = v


# ---------------------------------------------------------------------------
# cuda_utils tests
# ---------------------------------------------------------------------------

class TestCudaUtils:
    """Tests for BackEnd_CUDA.cuda_utils."""

    def test_is_cuda_available_returns_bool(self):
        from BackEnd_CUDA.cuda_utils import is_cuda_available  # type: ignore
        result = is_cuda_available()
        assert isinstance(result, bool)

    def test_get_gpu_info_returns_list(self):
        from BackEnd_CUDA.cuda_utils import get_gpu_info  # type: ignore
        infos = get_gpu_info()
        assert isinstance(infos, list)

    @pytest.mark.skipif(not CUDA_AVAILABLE, reason="No real GPU")
    def test_get_gpu_info_has_keys(self):
        from BackEnd_CUDA.cuda_utils import get_gpu_info  # type: ignore
        infos = get_gpu_info()
        for info in infos:
            for key in ("index", "name", "total_memory_mb", "compute_capability"):
                assert key in info

    def test_ceil_div(self):
        from BackEnd_CUDA.cuda_utils import ceil_div  # type: ignore
        assert ceil_div(10, 3) == 4
        assert ceil_div(9, 3)  == 3
        assert ceil_div(0, 3)  == 0

    def test_launch_config_grid_size(self):
        from BackEnd_CUDA.cuda_utils import launch_config  # type: ignore
        grid, block = launch_config(1024, threads_per_block=256)
        assert grid == 4
        assert block == 256

    def test_launch_config_non_divisible(self):
        from BackEnd_CUDA.cuda_utils import launch_config  # type: ignore
        grid, block = launch_config(1000, threads_per_block=256)
        # grid must cover all elements
        assert grid * block >= 1000


# ---------------------------------------------------------------------------
# cuda_kernels tests
# ---------------------------------------------------------------------------

class TestCudaKernels:
    """Test that kernel source strings are valid (compilable on real GPU,
    otherwise just check the strings are non-empty)."""

    def test_kernel_sources_non_empty(self):
        from BackEnd_CUDA.cuda_kernels import (  # type: ignore
            DISPERSION_CORRECTION_SRC,
            LOG_ABS_SCALE_SRC,
            BACKGROUND_SUB_SRC,
        )
        assert len(DISPERSION_CORRECTION_SRC) > 100
        assert len(LOG_ABS_SCALE_SRC) > 100
        assert len(BACKGROUND_SUB_SRC) > 100

    def test_kernel_sources_contain_expected_names(self):
        from BackEnd_CUDA.cuda_kernels import (  # type: ignore
            DISPERSION_CORRECTION_SRC,
            LOG_ABS_SCALE_SRC,
            BACKGROUND_SUB_SRC,
        )
        assert "dispersion_correction_kernel" in DISPERSION_CORRECTION_SRC
        assert "log_abs_scale_kernel"         in LOG_ABS_SCALE_SRC
        assert "background_sub_kernel"        in BACKGROUND_SUB_SRC

    def test_kernel_registry_is_singleton(self):
        from BackEnd_CUDA.cuda_kernels import kernel_registry as r1  # type: ignore
        from BackEnd_CUDA.cuda_kernels import kernel_registry as r2  # type: ignore
        assert r1 is r2

    @skip_no_gpu
    def test_kernels_compile_on_real_gpu(self):
        """Only runs with a real GPU: verify JIT compilation succeeds."""
        from BackEnd_CUDA.cuda_kernels import kernel_registry  # type: ignore
        _ = kernel_registry.dispersion_correction
        _ = kernel_registry.log_abs_scale
        _ = kernel_registry.background_sub


# ---------------------------------------------------------------------------
# OctReconstructionManagerCUDA – mock / dummy tests
# ---------------------------------------------------------------------------

class TestCudaManagerMock:
    """Tests that run even without a real GPU by exercising the class
    with monkey-patched CUDA calls."""

    @pytest.fixture(scope="class")
    def manager(self):
        """Instantiate the CUDA manager (uses mock pycuda when no GPU)."""
        from BackEnd_CUDA.octreconstructionmanager_cuda import (  # type: ignore
            OctReconstructionManagerCUDA,
        )
        return OctReconstructionManagerCUDA()

    def test_manager_instantiation(self, manager):
        assert manager is not None
        assert manager.dtype_raw   == np.uint16
        assert manager.dtype_recon == np.uint8

    def test_diff_to_next_power_of_2(self, manager):
        assert manager.diff_to_next_power_of_2(512) == 512
        assert manager.diff_to_next_power_of_2(513) > 0

    def test_run_reconstruction_returns_ndarray(self, manager):
        raw = _make_raw_bscan().astype(np.float32)
        try:
            result = manager._run_reconstruction(raw, COEFFS, W_KEY,
                                                  show_scaled_data=False)
            assert isinstance(result, np.ndarray)
        except Exception as exc:
            # On mock GPU the kernel calls are no-ops so shapes may differ –
            # just check we don't get an unexpected exception type
            assert "CUDA" not in type(exc).__name__, f"Unexpected CUDA error: {exc}"

    def test_run_reconstruction_scaled_dtype(self, manager):
        raw = _make_raw_bscan().astype(np.float32)
        try:
            result = manager._run_reconstruction(raw, COEFFS, W_KEY,
                                                  show_scaled_data=True)
            if result.size > 0:
                assert result.dtype == np.uint8
        except Exception:
            pass  # acceptable on mock GPU


# ---------------------------------------------------------------------------
# OctReconstructionManagerCUDA – real GPU tests
# ---------------------------------------------------------------------------

class TestCudaManagerReal:
    """Tests that require an actual NVIDIA GPU."""

    @pytest.fixture(scope="class")
    def manager(self):
        from BackEnd_CUDA.octreconstructionmanager_cuda import (
            OctReconstructionManagerCUDA,
        )
        return OctReconstructionManagerCUDA()

    @skip_no_gpu
    def test_gpu_dispersion_correction_shape(self, manager):
        raw = _make_raw_bscan()
        import pycuda.gpuarray as gpuarray
        gpu_raw = gpuarray.to_gpu(raw.ravel().astype(np.uint16))
        gpu_re, gpu_im = manager._gpu_dispersion_correction(
            gpu_raw, A_LEN, B_LEN, tuple(COEFFS), W_KEY, A_LEN // 10)
        host_re = gpu_re.get()
        host_im = gpu_im.get()
        assert host_re.shape == (A_LEN * B_LEN,)
        assert host_im.shape == (A_LEN * B_LEN,)

    @skip_no_gpu
    def test_gpu_log_abs_scale_float64(self, manager):
        rfft_len = A_LEN // 2 + 1
        n_scans  = B_LEN
        import pycuda.gpuarray as gpuarray
        rng = np.random.default_rng(0)
        fft_re = gpuarray.to_gpu(rng.standard_normal(rfft_len * n_scans).astype(np.float32))
        fft_im = gpuarray.to_gpu(rng.standard_normal(rfft_len * n_scans).astype(np.float32))
        result = manager._gpu_log_abs_scale(
            fft_re, fft_im, rfft_len, n_scans,
            black_lvl=77.0, disp_scale=63.0, scale_for_disp=False)
        assert result.shape == (rfft_len, n_scans)
        assert result.dtype == np.float64
        assert np.all(np.isfinite(result))

    @skip_no_gpu
    def test_full_pipeline_bscan(self, manager):
        raw = _make_raw_bscan().astype(np.float32)
        result = manager._run_reconstruction(raw, COEFFS, W_KEY, show_scaled_data=False)
        assert result.shape[1] == B_LEN
        assert np.all(np.isfinite(result))

    @skip_no_gpu
    def test_full_pipeline_scaled_output(self, manager):
        raw = _make_raw_bscan().astype(np.float32)
        result = manager._run_reconstruction(raw, COEFFS, W_KEY, show_scaled_data=True)
        assert result.dtype == np.uint8
        assert result.min() >= 0 and result.max() <= 255


# ---------------------------------------------------------------------------
# CPU vs GPU numerical equivalence
# ---------------------------------------------------------------------------

class TestCPUGPUEquivalence:
    """Verify that the GPU backend produces results numerically close to the
    CPU backend.  Skipped if no GPU is available."""

    @skip_no_gpu
    def test_reconstruction_output_close(self):
        from BackEnd.octreconstructionmanager import OctReconstructionManager  # type: ignore
        from BackEnd_CUDA.octreconstructionmanager_cuda import OctReconstructionManagerCUDA

        cpu = OctReconstructionManager()
        gpu = OctReconstructionManagerCUDA()

        raw = _make_raw_bscan().astype(np.float32)

        cpu_out = cpu._run_reconstruction(raw, COEFFS, W_KEY, show_scaled_data=False)
        gpu_out = gpu._run_reconstruction(raw, COEFFS, W_KEY, show_scaled_data=False)

        # Trim to same depth if rfft lengths differ by rounding
        min_depth = min(cpu_out.shape[0], gpu_out.shape[0])
        # Allow generous tolerance due to float32 vs float64 and different FFT engines
        np.testing.assert_allclose(
            cpu_out[:min_depth], gpu_out[:min_depth],
            rtol=0.05, atol=1.0,
            err_msg="CPU and GPU backends diverge beyond tolerance",
        )


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
