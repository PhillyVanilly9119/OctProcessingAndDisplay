"""
BackEnd_CUDA – pyCUDA-accelerated OCT reconstruction backend.

Package structure
-----------------
  cuda_kernels.py                 CUDA C source strings + JIT compilation helpers
  octreconstructionmanager_cuda.py  Drop-in replacement for the CPU backend
  cuda_utils.py                   GPU memory / device utilities

Requirements
------------
  pycuda          – https://mathema.tician.de/software/pycuda/
  scikit-cuda     – https://scikit-cuda.readthedocs.io/  (wraps cuFFT)
  numpy

Install (CUDA 11.x / 12.x):
  pip install pycuda scikit-cuda
"""
