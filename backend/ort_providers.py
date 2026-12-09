"""Which ONNX Runtime execution providers to use.

CPU always works (and is what the installers ship: onnxruntime from Microsoft). If an NVIDIA GPU build of
ONNX Runtime is installed (onnxruntime-gpu with CUDA), large encoders use CUDA first and fall back to CPU.
Set LMC_DEVICE=cpu to force CPU. (Not tested on the development PC, which has no NVIDIA GPU.)
"""
import os

import onnxruntime as ort


def providers(large=True):
    if os.environ.get("LMC_DEVICE", "").lower() == "cpu" or not large:
        return ["CPUExecutionProvider"]
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def describe():
    p = providers()
    return "NVIDIA GPU (CUDA)" if p[0] == "CUDAExecutionProvider" else "CPU"
