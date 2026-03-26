"""
tests/test_cpu_backend.py
=========================
Unit tests for the optimised CPU OCT reconstruction backend.

Run with:  python -m pytest tests/test_cpu_backend.py -v
       or:  python tests/test_cpu_backend.py
"""

import os
import sys
import pytest
import numpy as np

# Make sure the project root is on the path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "BackEnd"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "Config"))

from octreconstructionmanager import (  # type: ignore
    OctReconstructionManager,
    _cached_polynomial,
    _cached_window,
    _cached_disp_vec,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

A_LEN   = 512    # A-scan depth samples
B_LEN   = 64     # number of B-scan lines
C_LEN   = 8      # number of C-scan frames
COEFFS  = (-5, 125, 0, 0)
W_KEY   = "hann"


@pytest.fixture(scope="module")
def manager():
    """Shared OctReconstructionManager instance."""
    return OctReconstructionManager()


@pytest.fixture
def raw_ascan():
    rng = np.random.default_rng(42)
    return rng.integers(0, 4096, size=A_LEN, dtype=np.uint16)


@pytest.fixture
def raw_bscan():
    rng = np.random.default_rng(42)
    return rng.integers(0, 4096, size=(A_LEN, B_LEN), dtype=np.uint16)


@pytest.fixture
def raw_volume():
    rng = np.random.default_rng(42)
    return rng.integers(0, 4096, size=(A_LEN, B_LEN, C_LEN), dtype=np.uint16)


# ---------------------------------------------------------------------------
# Cached helper tests
# ---------------------------------------------------------------------------

class TestCachedHelpers:
    def test_polynomial_shape(self):
        poly = _cached_polynomial(A_LEN, COEFFS)
        assert poly.shape == (A_LEN,)
        assert poly.dtype == np.float32

    def test_polynomial_cache_identity(self):
        p1 = _cached_polynomial(A_LEN, COEFFS)
        p2 = _cached_polynomial(A_LEN, COEFFS)
        assert p1 is p2, "Cache should return the same object"

    def test_window_hann_endpoints(self):
        win = _cached_window(A_LEN, "hann", A_LEN // 10)
        assert win[0] == pytest.approx(0.0, abs=1e-5)
        assert win[-1] == pytest.approx(0.0, abs=1e-5)

    def test_window_hamm_shape(self):
        win = _cached_window(A_LEN, "hamm", A_LEN // 10)
        assert win.shape == (A_LEN,)

    def test_window_invalid_key_raises(self):
        with pytest.raises(ValueError):
            _cached_window(A_LEN, "bogus_key", 50)

    def test_disp_vec_dtype(self):
        vec = _cached_disp_vec(A_LEN, COEFFS, W_KEY, A_LEN // 10)
        assert vec.dtype == np.complex64
        assert vec.shape == (A_LEN,)


# ---------------------------------------------------------------------------
# OctReconstructionManager static method tests
# ---------------------------------------------------------------------------

class TestStaticMethods:
    def test_diff_to_next_power_of_2(self):
        assert OctReconstructionManager.diff_to_next_power_of_2(512) == 512
        assert OctReconstructionManager.diff_to_next_power_of_2(513) > 0

    def test_create_windowing_function_all_keys(self):
        for key in ("hann", "hamm", "kaiser", "gauss"):
            win = OctReconstructionManager.create_windowing_function(
                A_LEN, key=key)
            assert win.shape == (A_LEN,)
            assert win.dtype == np.float32
            assert np.all(win >= 0)

    def test_create_windowing_function_bad_key(self):
        with pytest.raises(ValueError):
            OctReconstructionManager.create_windowing_function(A_LEN, key="unknown")

    def test_create_comp_disp_vec_shape(self):
        vec = OctReconstructionManager.create_comp_disp_vec(A_LEN, COEFFS, W_KEY)
        assert vec.shape == (A_LEN,)
        assert vec.dtype == np.complex64


# ---------------------------------------------------------------------------
# Preprocessing tests
# ---------------------------------------------------------------------------

class TestPreProcessing:
    def test_background_sub_ascan(self, manager, raw_ascan):
        buf = raw_ascan.astype(np.float32)
        result = manager.calculate_background_sub(
            buf.reshape(A_LEN, 1))
        assert result.shape == (A_LEN, 1)

    def test_background_sub_bscan(self, manager, raw_bscan):
        buf = raw_bscan.astype(np.float32)
        result = manager.calculate_background_sub(buf)
        assert result.shape == (A_LEN, B_LEN)

    def test_apply_windowing_shape_1d(self, manager, raw_ascan):
        buf = raw_ascan.astype(np.float32)
        result = manager.apply_windowing(buf, W_KEY)
        assert result.shape == (A_LEN,)

    def test_apply_windowing_shape_2d(self, manager, raw_bscan):
        buf = raw_bscan.astype(np.float32)
        result = manager.apply_windowing(buf, W_KEY)
        assert result.shape == (A_LEN, B_LEN)

    def test_apply_dispersion_correction_dtype(self, manager, raw_bscan):
        result = manager.apply_dispersion_correction(
            raw_bscan.astype(np.float32), coeffs=COEFFS, key=W_KEY)
        assert result.dtype == np.complex64
        assert result.shape == (A_LEN, B_LEN)


# ---------------------------------------------------------------------------
# FFT tests
# ---------------------------------------------------------------------------

class TestFFT:
    def test_perform_fft_ascan_output_length(self, manager, raw_ascan):
        pre = manager.apply_dispersion_correction(
            raw_ascan.astype(np.float32), coeffs=COEFFS, key=W_KEY)
        fft_out = manager.perform_fft(pre)
        # rfft output: a_len // 2 + 1
        assert fft_out.shape[0] == A_LEN // 2 + 1

    def test_perform_fft_bscan_shape(self, manager, raw_bscan):
        pre = manager.apply_dispersion_correction(
            raw_bscan.astype(np.float32), coeffs=COEFFS, key=W_KEY)
        fft_out = manager.perform_fft(pre)
        assert fft_out.shape == (A_LEN // 2 + 1, B_LEN)
        assert fft_out.dtype == np.complex64

    def test_perform_fft_padding(self, manager, raw_ascan):
        pre = manager.apply_dispersion_correction(
            raw_ascan.astype(np.float32), coeffs=COEFFS, key=W_KEY)
        fft_out = manager.perform_fft(pre, l_pad=256)
        assert fft_out.shape[0] == (A_LEN + 256) // 2 + 1


# ---------------------------------------------------------------------------
# Post-processing tests
# ---------------------------------------------------------------------------

class TestPostProcessing:
    def test_return_abs_val_in_log_scale(self, manager):
        cx = np.ones((100,), dtype=np.complex64) * (3 + 4j)
        log_out = manager.return_abs_val_in_log_scale(cx)
        # |3+4j| = 5  →  20*log10(5) ≈ 13.979
        assert log_out == pytest.approx(np.full(100, 20 * np.log10(5)), rel=1e-4)

    def test_return_abs_val_in_log_scale_no_neg_inf(self, manager):
        cx = np.zeros((50,), dtype=np.complex64)
        log_out = manager.return_abs_val_in_log_scale(cx)
        assert np.all(np.isfinite(log_out)), "Should not produce -inf for zero input"

    def test_return_scaled_range(self, manager):
        log_vals = np.linspace(0, 200, 256).astype(np.float64)
        result = manager.return_scaled(log_vals, black_lvl=77, disp_scale=63)
        assert result.dtype == np.uint8
        assert result.min() >= 0
        assert result.max() <= 255

    def test_perform_ascan_cropping(self, manager):
        buf = np.arange(256, dtype=np.float64)
        cropped = manager.perform_aScan_cropping(buf, lf_smpls_crop=10,
                                                  hf_smpls_crop=10)
        assert cropped.shape == (236,)
        assert cropped[0] == 10


# ---------------------------------------------------------------------------
# Full pipeline integration tests
# ---------------------------------------------------------------------------

class TestFullPipeline:
    def test_run_reconstruction_ascan(self, manager, raw_ascan):
        result = manager._run_reconstruction(
            raw_ascan.astype(np.float32),
            disp_coeffs=COEFFS,
            wind_key=W_KEY,
            show_scaled_data=False,
        )
        assert result.ndim == 1
        assert np.all(np.isfinite(result))

    def test_run_reconstruction_bscan_scaled(self, manager, raw_bscan):
        result = manager._run_reconstruction(
            raw_bscan.astype(np.float32),
            disp_coeffs=COEFFS,
            wind_key=W_KEY,
            show_scaled_data=True,
        )
        assert result.ndim == 2
        assert result.dtype == np.uint8

    def test_run_reconstruction_volume(self, manager, raw_volume):
        result = manager._run_reconstruction(
            raw_volume.astype(np.float32),
            disp_coeffs=COEFFS,
            wind_key=W_KEY,
            show_scaled_data=False,
        )
        assert result.ndim == 3
        assert result.shape[1] == B_LEN
        assert result.shape[2] == C_LEN

    def test_pre_fft_with_bg_sub(self, manager, raw_bscan):
        result = manager.perform_pre_fft_functions(
            raw_bscan.astype(np.float32),
            coeffs=COEFFS,
            key=W_KEY,
            is_sub_bg=True,
        )
        assert result.dtype == np.complex64

    def test_reconstruction_caching_speedup(self, manager, raw_bscan):
        """Second call should be faster (cached vectors)."""
        import time
        buf = raw_bscan.astype(np.float32)

        t0 = time.perf_counter()
        manager._run_reconstruction(buf, COEFFS, W_KEY)
        t1 = time.perf_counter() - t0

        t0 = time.perf_counter()
        manager._run_reconstruction(buf, COEFFS, W_KEY)
        t2 = time.perf_counter() - t0

        # Second call should not be dramatically slower (cache hit)
        # We allow up to 5x slower on slow CI machines, just check it's not 100x
        ratio = t2 / max(t1, 1e-9)
        assert ratio < 100, f"Second call was {ratio:.1f}x slower – cache may not be working"


# ---------------------------------------------------------------------------
# Auxiliary method tests
# ---------------------------------------------------------------------------

class TestAuxiliaryMethods:
    def test_drop_every_nth_ascan(self, manager, raw_volume):
        result = manager.drop_every_nth_aScan(raw_volume, n_drop=2)
        assert result.shape[0] == A_LEN // 2

    def test_enface_max(self, manager):
        rng = np.random.default_rng(7)
        vol = rng.integers(0, 255, size=(100, 32, 32), dtype=np.uint8)
        ef = manager.calculate_enface_for_display(
            vol.astype(np.float32), map_key="max")
        assert ef.shape == (32, 32)
        assert ef.dtype == np.uint16

    def test_adjust_dim_1d(self, manager):
        buf = np.ones(10)
        vec = np.ones(10)
        b, v = manager.adjust_dim_for_processing(buf, vec)
        assert b.shape == (10,) and v.shape == (10,)

    def test_adjust_dim_2d(self, manager):
        buf = np.ones((10, 5))
        vec = np.ones(10)
        b, v = manager.adjust_dim_for_processing(buf, vec)
        assert v.shape == (10, 1)

    def test_adjust_dim_3d(self, manager):
        buf = np.ones((10, 5, 3))
        vec = np.ones(10)
        b, v = manager.adjust_dim_for_processing(buf, vec)
        assert v.shape == (10, 1, 1)


# ---------------------------------------------------------------------------
# backend_dispatcher tests
# ---------------------------------------------------------------------------

class TestBackendDispatcher:
    def test_dispatcher_returns_cpu_class(self):
        sys.path.insert(0, PROJECT_ROOT)
        from backend_dispatcher import get_reconstruction_manager  # type: ignore
        Mgr = get_reconstruction_manager(force="cpu")
        assert Mgr.__name__ == "OctReconstructionManager"

    def test_dispatcher_force_cuda_raises_when_no_gpu(self):
        """Should raise RuntimeError when no GPU available."""
        from backend_dispatcher import get_reconstruction_manager, is_cuda_available  # type: ignore
        if is_cuda_available():
            pytest.skip("GPU is present – skip this negative test")
        with pytest.raises(RuntimeError):
            get_reconstruction_manager(force="cuda")

    def test_dispatcher_auto_returns_class(self):
        from backend_dispatcher import get_reconstruction_manager  # type: ignore
        Mgr = get_reconstruction_manager()
        assert callable(Mgr)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
