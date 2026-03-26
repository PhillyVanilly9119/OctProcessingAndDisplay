"""
octreconstructionmanager_cuda.py
================================
pyCUDA-accelerated OCT reconstruction backend.

Drop-in API replacement for the CPU backend
(``BackEnd.octreconstructionmanager.OctReconstructionManager``).

GPU pipeline
------------
1. Upload raw uint16 buffer to GPU (pycuda.gpuarray).
2. Optional background subtraction (custom CUDA kernel).
3. Dispersion correction + windowing (custom CUDA kernel).
4. cuFFT rfft via scikit-cuda (skcuda.fft).
5. Log-abs scaling and optional uint8 mapping (custom CUDA kernel).
6. Download result to CPU.

All expensive vectors (dispersion, windowing) are cached on first use
so repeated calls with the same parameters incur no re-allocation cost.

Requirements
------------
  pip install pycuda scikit-cuda numpy scipy tqdm cv2
"""

from __future__ import annotations

import os
import sys
import functools
import logging
from typing import Optional

import numpy as np
from tqdm import tqdm

# custom imports – path gymnastics identical to CPU backend
sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "Config"))
)
from configdatamanager import ConfigDataManager

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "BackEnd")))
import octdatafilemanager as IO

from .cuda_utils import to_gpu, from_gpu, launch_config, CudaContext
from .cuda_kernels import kernel_registry

logger = logging.getLogger(__name__)

# Thread-block size used for all 1-D kernels
_BLOCK = 256


# ---------------------------------------------------------------------------
# Module-level vector cache (avoids redundant host→device copies)
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=64)
def _build_disp_vectors_gpu(a_len: int, coeffs: tuple, key: str, sigma: int):
    """Build and upload dispersion + windowing vectors to GPU.

    Returns (gpu_real, gpu_imag) – both float32 GPUArrays of length a_len.
    """
    # Reuse CPU helpers for vector construction
    sys.path.insert(
        0,
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "BackEnd")),
    )
    from octreconstructionmanager import _cached_disp_vec  # type: ignore

    disp = _cached_disp_vec(a_len, coeffs, key, sigma)
    gpu_real = to_gpu(np.ascontiguousarray(disp.real, dtype=np.float32))
    gpu_imag = to_gpu(np.ascontiguousarray(disp.imag, dtype=np.float32))
    return gpu_real, gpu_imag


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class OctReconstructionManagerCUDA(IO.OctDataFileManager):
    """pyCUDA-accelerated OCT reconstruction manager.

    The public API mirrors ``OctReconstructionManager`` (CPU backend) so that
    the two are interchangeable through the backend dispatcher.

    Parameters
    ----------
    dtype_loading : str
        NumPy dtype string for loading raw binary data.
    device_index : int
        CUDA device to use (0 = first GPU).
    """

    def __init__(self, dtype_loading: str = "<u2",
                 device_index: int = 0) -> None:
        super().__init__(dtype_loading=dtype_loading)
        self.dtype_raw   = np.uint16
        self.dtype_recon = np.uint8
        self._device_index = device_index

        # Initialise CUDA context eagerly
        import pycuda.driver as cuda
        cuda.init()
        self._cuda_device  = cuda.Device(device_index)
        self._cuda_context = self._cuda_device.make_context()
        logger.info("CUDA context created on '%s'", self._cuda_device.name())

    def __del__(self):
        try:
            self._cuda_context.pop()
            self._cuda_context.detach()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Internal GPU pipeline steps
    # ------------------------------------------------------------------

    def _gpu_background_sub(self, gpu_float32, a_len: int, n_scans: int):
        """Subtract mean background in-place on GPU."""
        import pycuda.gpuarray as gpuarray
        import pycuda.driver as cuda

        # Compute background on CPU (mean across A-scans) and upload
        host_data = from_gpu(gpu_float32).reshape(a_len, n_scans)
        bg = host_data.mean(axis=1).astype(np.float32)
        gpu_bg = to_gpu(bg)

        fn   = kernel_registry.background_sub
        grid, block = launch_config(a_len * n_scans, _BLOCK)
        fn(gpu_float32, gpu_bg,
           np.int32(a_len), np.int32(n_scans),
           block=(block, 1, 1), grid=(grid, 1))
        cuda.Context.synchronize()
        return gpu_float32  # in-place

    def _gpu_dispersion_correction(self, gpu_raw_u16, a_len: int, n_scans: int,
                                   coeffs: tuple, key: str, sigma: int):
        """Apply dispersion correction on GPU.

        Returns (gpu_out_re, gpu_out_im) as float32 GPUArrays.
        """
        import pycuda.gpuarray as gpuarray
        import pycuda.driver as cuda

        gpu_disp_re, gpu_disp_im = _build_disp_vectors_gpu(a_len, coeffs, key, sigma)

        total = a_len * n_scans
        gpu_out_re = gpuarray.empty(total, dtype=np.float32)
        gpu_out_im = gpuarray.empty(total, dtype=np.float32)

        fn   = kernel_registry.dispersion_correction
        grid, block = launch_config(total, _BLOCK)
        fn(gpu_raw_u16, gpu_disp_re, gpu_disp_im,
           gpu_out_re, gpu_out_im,
           np.int32(a_len), np.int32(n_scans),
           block=(block, 1, 1), grid=(grid, 1))
        cuda.Context.synchronize()
        return gpu_out_re, gpu_out_im

    def _gpu_rfft(self, gpu_re: "GPUArray", gpu_im: "GPUArray",
                  a_len: int, n_scans: int):
        """Compute rfft along A-scan axis using cuFFT via scikit-cuda.

        Returns (gpu_fft_re, gpu_fft_im) of shape (rfft_len * n_scans,).
        """
        import pycuda.gpuarray as gpuarray
        import pycuda.driver as cuda

        try:
            import skcuda.fft as cufft
        except ImportError as exc:
            raise ImportError(
                "scikit-cuda is required for GPU FFT.  "
                "Install with:  pip install scikit-cuda"
            ) from exc

        # Build complex64 input [a_len, n_scans] (column-major / Fortran order
        # so cuFFT treats each column as one A-scan)
        host_re = from_gpu(gpu_re).reshape(a_len, n_scans, order="C")
        host_im = from_gpu(gpu_im).reshape(a_len, n_scans, order="C")
        host_cx = (host_re + 1j * host_im).astype(np.complex64)

        gpu_in  = to_gpu(np.ascontiguousarray(host_cx))
        rfft_len = a_len // 2 + 1
        gpu_out = gpuarray.empty((rfft_len, n_scans), dtype=np.complex64)

        # Batch rfft: n_scans transforms of length a_len each
        plan = cufft.Plan(a_len, np.complex64, np.complex64, batch=n_scans)
        cufft.fft(gpu_in, gpu_out, plan)
        cuda.Context.synchronize()

        # Split into real/imag
        host_out = from_gpu(gpu_out)
        gpu_out_re = to_gpu(np.ascontiguousarray(host_out.real.ravel()))
        gpu_out_im = to_gpu(np.ascontiguousarray(host_out.imag.ravel()))
        return gpu_out_re, gpu_out_im, rfft_len

    def _gpu_log_abs_scale(self, gpu_fft_re, gpu_fft_im,
                            rfft_len: int, n_scans: int,
                            black_lvl: float, disp_scale: float,
                            scale_for_disp: bool):
        """Compute 20*log10(|z|) on GPU with optional uint8 scaling.

        Returns a host NumPy array (avoids extra copy when possible).
        """
        import pycuda.gpuarray as gpuarray
        import pycuda.driver as cuda

        total = rfft_len * n_scans
        fn    = kernel_registry.log_abs_scale
        grid, block = launch_config(total, _BLOCK)

        if scale_for_disp:
            gpu_out_u8  = gpuarray.empty(total, dtype=np.uint8)
            gpu_out_f64 = gpuarray.empty(1, dtype=np.float64)  # unused dummy
            fn(gpu_fft_re, gpu_fft_im, gpu_out_f64, gpu_out_u8,
               np.int32(rfft_len), np.int32(n_scans),
               np.float32(black_lvl), np.float32(disp_scale), np.int32(1),
               block=(block, 1, 1), grid=(grid, 1))
            cuda.Context.synchronize()
            return from_gpu(gpu_out_u8).reshape(rfft_len, n_scans)
        else:
            gpu_out_f64 = gpuarray.empty(total, dtype=np.float64)
            gpu_out_u8  = gpuarray.empty(1, dtype=np.uint8)  # unused dummy
            fn(gpu_fft_re, gpu_fft_im, gpu_out_f64, gpu_out_u8,
               np.int32(rfft_len), np.int32(n_scans),
               np.float32(black_lvl), np.float32(disp_scale), np.int32(0),
               block=(block, 1, 1), grid=(grid, 1))
            cuda.Context.synchronize()
            return from_gpu(gpu_out_f64).reshape(rfft_len, n_scans)

    # ------------------------------------------------------------------
    # High-level GPU reconstruction
    # ------------------------------------------------------------------

    def _reconstruct_gpu(self, buffer: np.ndarray,
                          coeffs: tuple, key: str,
                          sigma: int, is_bg_sub: bool,
                          l_pad: int,
                          black_lvl: float, disp_scale: float,
                          scale_for_disp: bool) -> np.ndarray:
        """Full GPU pipeline for an arbitrary buffer (A-/B-/C-scan)."""
        original_shape = buffer.shape
        a_len = buffer.shape[0]
        n_scans = int(np.prod(buffer.shape[1:])) if buffer.ndim > 1 else 1

        # 1. Upload as uint16
        flat = buffer.reshape(a_len * n_scans)
        gpu_raw = to_gpu(flat.astype(np.uint16))

        # 2. Optional background subtraction
        if is_bg_sub:
            gpu_float = to_gpu(flat.astype(np.float32))
            gpu_float = self._gpu_background_sub(gpu_float, a_len, n_scans)
            # repack as fake uint16 for the next step (scale is float anyway)
            # We pass real part directly – the dispersion kernel expects uint16,
            # so background-subtracted data must be routed via separate kernel path.
            host_float = from_gpu(gpu_float)
            # Reload as float32 complex and zero out imaginary part
            host_cx = host_float.reshape(a_len, n_scans).astype(np.float32)
            from .cuda_utils import to_gpu as _to_gpu
            import pycuda.gpuarray as gpuarray
            gpu_disp_re, gpu_disp_im = _build_disp_vectors_gpu(a_len, coeffs, key, sigma)
            gpu_cx = to_gpu(host_cx)
            # Inline dispersion on float path
            host_dr = from_gpu(gpu_disp_re)
            host_di = from_gpu(gpu_disp_im)
            prod_re = (host_cx * host_dr[:, np.newaxis]).ravel()
            prod_im = (host_cx * host_di[:, np.newaxis]).ravel()
            gpu_out_re = to_gpu(prod_re)
            gpu_out_im = to_gpu(prod_im)
        else:
            gpu_out_re, gpu_out_im = self._gpu_dispersion_correction(
                gpu_raw, a_len, n_scans, coeffs, key, sigma)

        # 3. cuFFT
        gpu_fft_re, gpu_fft_im, rfft_len = self._gpu_rfft(
            gpu_out_re, gpu_out_im, a_len, n_scans)

        # 4. Log + scale
        result = self._gpu_log_abs_scale(
            gpu_fft_re, gpu_fft_im, rfft_len, n_scans,
            black_lvl, disp_scale, scale_for_disp)

        # Restore spatial shape (depth axis is now rfft_len)
        out_shape = (rfft_len,) + original_shape[1:]
        return result.reshape(out_shape)

    # ------------------------------------------------------------------
    # Public API (mirrors CPU OctReconstructionManager)
    # ------------------------------------------------------------------

    def _run_reconstruction(self, buffer: np.ndarray, disp_coeffs: tuple,
                             wind_key: str, samples_hf_crop: int = 0,
                             samples_dc_crop: int = 0, scale_fac: int = 65,
                             blck_lvl: int = 77, is_bg_sub: bool = False,
                             show_scaled_data: bool = True) -> np.ndarray:
        return self._reconstruct_gpu(
            buffer,
            coeffs=tuple(disp_coeffs),
            key=wind_key.lower(),
            sigma=buffer.shape[0] // 10,
            is_bg_sub=is_bg_sub,
            l_pad=0,
            black_lvl=float(blck_lvl),
            disp_scale=float(scale_fac),
            scale_for_disp=show_scaled_data,
        )

    def _run_reconstruction_from_json(self, buffer: np.ndarray,
                                       json_config_file_path: str) -> np.ndarray:
        JSON = ConfigDataManager(filename=json_config_file_path).load_json_file()
        a_len = buffer.shape[0]
        return self._reconstruct_gpu(
            buffer,
            coeffs=tuple(JSON["dispersion_coefficients"]),
            key=JSON["windowing_key"].lower(),
            sigma=a_len // 10,
            is_bg_sub=JSON["is_substract_background"],
            l_pad=JSON["zeros_to_pad"],
            black_lvl=float(JSON["black_lvl_for_dis"]),
            disp_scale=float(JSON["disp_scale_factor"]),
            scale_for_disp=JSON["is_scale_data_for_display"],
        )

    def _run_reconstruction_no_log_scale_from_json(self, buffer: np.ndarray,
                                                    json_config_file_path: str) -> np.ndarray:
        JSON = ConfigDataManager(filename=json_config_file_path).load_json_file()
        a_len = buffer.shape[0]
        return self._reconstruct_gpu(
            buffer,
            coeffs=tuple(JSON["dispersion_coefficients"]),
            key=JSON["windowing_key"].lower(),
            sigma=a_len // 10,
            is_bg_sub=JSON["is_substract_background"],
            l_pad=0,
            black_lvl=0.0,
            disp_scale=1.0,
            scale_for_disp=False,
        )

    # ------------------------------------------------------------------
    # Large-volume reconstruction (sequential – GPU handles parallelism)
    # ------------------------------------------------------------------

    def process_large_volumes(self, raw_dims: tuple, json_file_name: str,
                               full_file_path_raw: str, bScan_start_idx: int = 0,
                               full_file_path_recon: str = None,
                               is_save_volume_2disk: bool = False,
                               max_workers: int = None) -> np.ndarray:
        """GPU-accelerated large-volume reconstruction.

        Loads each B-scan sequentially from disk, processes it on GPU, and
        optionally saves to disk.  GPU parallelism is exploited within each
        B-scan (all A-scans reconstructed simultaneously).
        """
        import cv2

        assert len(raw_dims) == 3, "Expecting a 3-D (aLen, bLen, cLen) tuple"
        JSON = ConfigDataManager(filename=json_file_name).load_json_file()
        a_len_raw, b_len, c_len = raw_dims
        dc_crop    = JSON["dc_crop_samples"]
        hf_crop    = JSON["hf_crop_samples"]
        item_bytes = np.dtype(self.dtype_loading).itemsize
        raw_bscan_voxels = a_len_raw * b_len

        assert (os.path.getsize(full_file_path_raw)
                % (raw_bscan_voxels * item_bytes * c_len) == 0), \
            f"Dimension / dtype mismatch for raw_dims={raw_dims}"

        if (full_file_path_recon is None) and is_save_volume_2disk:
            a_len_recon = a_len_raw - dc_crop - hf_crop
            stem  = os.path.basename(full_file_path_raw).split("_")[0]
            fname = f"{stem}_{a_len_recon}x{b_len}x{c_len}_recon.bin"
            full_file_path_recon = os.path.join(
                os.path.dirname(full_file_path_raw), fname)

        reconstructed = []
        for c in tqdm(range(c_len), desc="GPU Reconstructing B-scans"):
            offset = ((c + bScan_start_idx) % c_len) * raw_bscan_voxels * item_bytes
            with open(full_file_path_raw, "rb") as fh:
                fh.seek(offset)
                raw = np.frombuffer(
                    fh.read(raw_bscan_voxels * item_bytes),
                    dtype=self.dtype_raw)
            raw   = raw.reshape(b_len, a_len_raw).swapaxes(0, 1)
            recon = self._run_reconstruction_from_json(raw, json_file_name)
            end   = recon.shape[0] - hf_crop if hf_crop else None
            recon = recon[dc_crop:end, :].astype(np.uint8)
            recon = cv2.medianBlur(recon, 3)
            reconstructed.append(recon)
            if is_save_volume_2disk and full_file_path_recon:
                with open(full_file_path_recon, "a+b") as fout:
                    recon.astype(self.dtype_recon).tofile(fout)

        return np.stack(reconstructed, axis=-1) if reconstructed else np.array([])

    # ------------------------------------------------------------------
    # Fallback CPU helpers kept for API compatibility
    # ------------------------------------------------------------------

    @staticmethod
    def diff_to_next_power_of_2(n: int) -> int:
        j = 0
        while 2 ** j <= n:
            j += 1
        return 2 ** j - n
