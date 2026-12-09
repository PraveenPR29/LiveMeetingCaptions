"""Optional microphone speech enhancement: GTCRN (MIT licence, github.com/Xiaobin-Rong/gtcrn; ONNX export by
k2-fsa/sherpa-onnx, 0.5 MB), streaming STFT 512 / hop 256 / sqrt-Hann, run with onnxruntime.

Measured with benchmarks/enhance_eval.py (Parakeet WER, 25 real AMI sentences per condition):
  clean 19.4% -> 21.1% (worse), white noise 5 dB 44.0% -> 56.6% (worse), far-field room mic 29.0% -> 31.2%
  (worse), nearby talker 6 dB quieter 58.9% -> 47.2% (better). Classical Wiener suppression was worse everywhere.
So it is OFF by default and offered only for "people talking near my microphone".
"""
from pathlib import Path

import numpy as np
import onnxruntime as ort

MODEL = Path(__file__).resolve().parent / "gtcrn_simple.onnx"
N, HOP = 512, 256


class GTCRN:
    def __init__(self, path=MODEL):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.w = np.sqrt(np.hanning(N + 1)[:-1])

    def __call__(self, x):
        x = np.asarray(x, np.float32)
        xp = np.pad(x, (N // 2, N // 2))
        frames = np.lib.stride_tricks.sliding_window_view(xp, N)[::HOP] * self.w
        S = np.fft.rfft(frames, axis=1)
        caches = {"conv_cache": np.zeros((2, 1, 16, 16, 33), np.float32),
                  "tra_cache": np.zeros((2, 3, 1, 1, 16), np.float32),
                  "inter_cache": np.zeros((2, 1, 33, 16), np.float32)}
        out = np.empty_like(S)
        for t in range(len(S)):
            mix = np.stack([S[t].real, S[t].imag], axis=-1).astype(np.float32)[None, :, None, :]
            enh, c1, c2, c3 = self.s.run(None, {"mix": mix, **caches})
            caches = {"conv_cache": c1, "tra_cache": c2, "inter_cache": c3}
            out[t] = enh[0, :, 0, 0] + 1j * enh[0, :, 0, 1]
        y = np.fft.irfft(out, N, axis=1) * self.w
        res = np.zeros(HOP * (len(y) - 1) + N)
        norm = np.zeros_like(res)
        for i, f in enumerate(y):
            res[i * HOP:i * HOP + N] += f
            norm[i * HOP:i * HOP + N] += self.w ** 2
        res /= np.maximum(norm, 1e-8)
        return res[N // 2:N // 2 + len(x)].astype(np.float32)
