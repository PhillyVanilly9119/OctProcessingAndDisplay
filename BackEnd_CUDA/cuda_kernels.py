"""
cuda_kernels.py
===============
CUDA C kernel source strings and JIT-compilation helpers for OCT reconstruction.

All kernels operate on linearised arrays where axis-0 is the A-scan (depth)
direction.  Batch dimensions (B-scans, C-scans) are folded into a single
``n_scans`` dimension so every thread handles one sample independently.

Kernels
-------
dispersion_correction_kernel
    Converts real-valued raw uint16 samples to complex float32 and multiplies
    element-wise by a pre-computed complex dispersion + windowing vector.

log_abs_scale_kernel
    Computes  20 * log10(|z|)  on the positive-frequency rfft output and
    optionally maps the result into the uint8 display range.

background_sub_kernel
    Subtracts a per-A-scan background vector from a 2-D buffer in-place.
"""

import numpy as np

# ---------------------------------------------------------------------------
# CUDA C source strings
# ---------------------------------------------------------------------------

DISPERSION_CORRECTION_SRC = r"""
#include <cuComplex.h>

/*
 * dispersion_correction_kernel
 *
 * Converts raw uint16 input to float32 and multiplies by the complex
 * dispersion + windowing vector (one complex value per A-scan sample).
 *
 * Grid:  (n_scans,) blocks,  each of size (a_len,) threads.
 * For large a_len launch with a 1-D grid and handle per-thread indexing.
 *
 * Parameters
 * ----------
 * raw_in    : uint16 input  [a_len * n_scans], column-major (A-scan = axis 0)
 * disp_real : float32 real part of dispersion vector [a_len]
 * disp_imag : float32 imag part of dispersion vector [a_len]
 * out_re    : float32 output real part  [a_len * n_scans]
 * out_im    : float32 output imag part  [a_len * n_scans]
 * a_len     : number of samples per A-scan
 * n_scans   : number of A-scans (B-scan * C-scan flattened)
 */
extern "C" __global__
void dispersion_correction_kernel(
    const unsigned short* __restrict__ raw_in,
    const float*          __restrict__ disp_real,
    const float*          __restrict__ disp_imag,
    float*                out_re,
    float*                out_im,
    const int             a_len,
    const int             n_scans)
{
    int idx   = blockIdx.x * blockDim.x + threadIdx.x;  // global flat index
    int total = a_len * n_scans;
    if (idx >= total) return;

    int depth_idx = idx % a_len;   // position within the A-scan
    float raw_val = (float)(raw_in[idx]);

    out_re[idx] = raw_val * disp_real[depth_idx];
    out_im[idx] = raw_val * disp_imag[depth_idx];
}
"""

LOG_ABS_SCALE_SRC = r"""
#include <math.h>
#include <cuComplex.h>

/*
 * log_abs_scale_kernel
 *
 * Computes 20*log10(|z|) on complex rfft output and (optionally) maps it
 * into the uint8 display range:  out = clip((val - black_lvl)/disp_scale * 255, 0, 255)
 *
 * The rfft of an A-scan of length N has N/2+1 complex outputs.
 * This kernel operates on those positive-frequency samples only.
 *
 * Parameters
 * ----------
 * fft_re / fft_im : real/imag parts of rfft output [rfft_len * n_scans]
 * out_f64         : float64 log-scaled output (used when scale_for_disp=0)
 * out_u8          : uint8  scaled output      (used when scale_for_disp=1)
 * rfft_len        : a_len/2 + 1  (number of positive-freq samples)
 * n_scans         : total number of A-scans
 * black_lvl       : float – offset subtracted before scaling
 * disp_scale      : float – divisor for uint8 mapping
 * scale_for_disp  : 1 → write uint8 output; 0 → write float64 output
 */
extern "C" __global__
void log_abs_scale_kernel(
    const float*     __restrict__ fft_re,
    const float*     __restrict__ fft_im,
    double*          out_f64,
    unsigned char*   out_u8,
    const int        rfft_len,
    const int        n_scans,
    const float      black_lvl,
    const float      disp_scale,
    const int        scale_for_disp)
{
    int idx   = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rfft_len * n_scans;
    if (idx >= total) return;

    float re  = fft_re[idx];
    float im  = fft_im[idx];
    float mag = sqrtf(re * re + im * im);
    mag = fmaxf(mag, 1e-12f);           // avoid log10(0)
    float log_val = 20.0f * log10f(mag);

    if (scale_for_disp) {
        float scaled = 255.0f * (log_val - black_lvl) / disp_scale;
        scaled = fminf(fmaxf(scaled, 0.0f), 255.0f);
        out_u8[idx] = (unsigned char)(scaled);
    } else {
        out_f64[idx] = (double)(log_val);
    }
}
"""

BACKGROUND_SUB_SRC = r"""
/*
 * background_sub_kernel
 *
 * Subtracts a per-depth background vector from every A-scan in-place.
 *
 * Parameters
 * ----------
 * buf      : float32 buffer [a_len * n_scans]  (modified in-place)
 * bg       : float32 background vector [a_len]
 * a_len    : depth samples per A-scan
 * n_scans  : number of A-scans
 */
extern "C" __global__
void background_sub_kernel(
    float*       buf,
    const float* __restrict__ bg,
    const int    a_len,
    const int    n_scans)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= a_len * n_scans) return;
    int depth_idx = idx % a_len;
    buf[idx] -= bg[depth_idx];
}
"""

# ---------------------------------------------------------------------------
# Compilation helpers
# ---------------------------------------------------------------------------

def _compile_module(source: str):
    """JIT-compile a CUDA C source string and return a pycuda.compiler.SourceModule."""
    try:
        from pycuda.compiler import SourceModule
        return SourceModule(source, no_extern_c=False)
    except Exception as exc:
        raise RuntimeError(
            f"CUDA kernel compilation failed: {exc}\n"
            "Make sure CUDA toolkit and pycuda are correctly installed."
        ) from exc


class CudaKernelRegistry:
    """Lazy-compiled registry of all OCT CUDA kernels.

    Kernels are compiled the first time they are accessed and then cached.
    This avoids compilation overhead when the module is imported but not used.
    """

    def __init__(self):
        self._mod_disp  = None
        self._mod_log   = None
        self._mod_bg    = None

    # ------------------------------------------------------------------ #
    @property
    def dispersion_correction(self):
        if self._mod_disp is None:
            self._mod_disp = _compile_module(DISPERSION_CORRECTION_SRC)
        return self._mod_disp.get_function("dispersion_correction_kernel")

    @property
    def log_abs_scale(self):
        if self._mod_log is None:
            self._mod_log = _compile_module(LOG_ABS_SCALE_SRC)
        return self._mod_log.get_function("log_abs_scale_kernel")

    @property
    def background_sub(self):
        if self._mod_bg is None:
            self._mod_bg = _compile_module(BACKGROUND_SUB_SRC)
        return self._mod_bg.get_function("background_sub_kernel")


# Singleton – import and use everywhere
kernel_registry = CudaKernelRegistry()
