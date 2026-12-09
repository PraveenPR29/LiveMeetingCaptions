"""Does speech enhancement (noise suppression) before recognition help? Measured, not assumed.

Candidates that can run under Smart App Control (numpy / onnxruntime only):
  wiener - classical decision-directed Wiener noise suppression (numpy)
  gtcrn  - GTCRN neural speech enhancement (MIT licence, ONNX via sherpa-onnx release; 0.5 MB, streaming)
Conditions (real speech, AMI meetings): clean headset; + white noise 5 dB SNR; + a nearby talker (another real
person, 6 dB quieter); AMI single distant mic (real far-field room recording).
Metric: Parakeet (Kili) WER on identical audio.

    python benchmarks/enhance_eval.py <path to gtcrn_simple.onnx>
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "backend"))
from bench_utils import SR, error_counts, load_wav, rates, read_manifest  # noqa: E402
import parakeet  # noqa: E402


def stft(x, n=512, hop=256):
    w = np.sqrt(np.hanning(n + 1)[:-1])
    x = np.pad(x, (n // 2, n // 2))
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop] * w
    return np.fft.rfft(frames, axis=1), w


def istft(S, w, length, n=512, hop=256):
    frames = np.fft.irfft(S, n, axis=1) * w
    out = np.zeros(hop * (len(frames) - 1) + n)
    norm = np.zeros_like(out)
    for i, f in enumerate(frames):
        out[i * hop:i * hop + n] += f
        norm[i * hop:i * hop + n] += w ** 2
    out /= np.maximum(norm, 1e-8)
    return out[n // 2:n // 2 + length].astype(np.float32)


def wiener(x):
    S, w = stft(x)
    P = np.abs(S) ** 2
    e = P.mean(axis=1)
    noise = P[e <= np.percentile(e, 15)].mean(axis=0) + 1e-10      # quietest 15% of frames = noise estimate
    G = np.ones_like(P)
    prev = np.ones(P.shape[1])
    for t in range(len(P)):                                      # decision-directed a-priori SNR
        post = P[t] / noise
        prio = 0.98 * prev + 0.02 * np.maximum(post - 1, 0)
        G[t] = np.maximum(prio / (1 + prio), 0.1)
        prev = (G[t] ** 2) * post
    return istft(S * G, w, len(x))


class GTCRN:
    def __init__(self, path):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    def __call__(self, x):
        S, w = stft(x)
        caches = {"conv_cache": np.zeros((2, 1, 16, 16, 33), np.float32),
                  "tra_cache": np.zeros((2, 3, 1, 1, 16), np.float32),
                  "inter_cache": np.zeros((2, 1, 33, 16), np.float32)}
        out = np.zeros_like(S)
        for t in range(len(S)):
            mix = np.stack([S[t].real, S[t].imag], axis=-1).astype(np.float32)[None, :, None, :]
            enh, c1, c2, c3 = self.s.run(None, {"mix": mix, **caches})
            caches = {"conv_cache": c1, "tra_cache": c2, "inter_cache": c3}
            out[t] = enh[0, :, 0, 0] + 1j * enh[0, :, 0, 1]
        return istft(out, w, len(x))


def main():
    k = parakeet.ParakeetONNX(HERE.parent / "models" / "kili")
    methods = {"none": lambda x: x, "wiener": wiener}
    if len(sys.argv) > 1:
        methods["gtcrn"] = GTCRN(sys.argv[1])
        g = methods["gtcrn"]

        def pick(x):                       # recognise both, keep the one the recogniser is more confident about
            a, b = k.transcribe(x), k.transcribe(g(x))
            return a if a["avg_logprob"] >= b["avg_logprob"] else b
        methods["auto(conf)"] = ("result", pick)
    ihm = read_manifest(HERE / "data" / "ami_ihm" / "manifest.jsonl")[:25]
    sdm = read_manifest(HERE / "data" / "ami_sdm" / "manifest.jsonl")[:25]
    rng = np.random.default_rng(0)
    clean = [(load_wav(i["audio_path"]), i["reference"]) for i in ihm]
    others = [load_wav(i["audio_path"]) for i in read_manifest(HERE / "data" / "edacc_indian" / "manifest.jsonl")]

    def mix_at(x, n, snr):
        n = np.resize(n, len(x))
        g = np.sqrt(np.mean(x ** 2) / (np.mean(n ** 2) + 1e-12) / 10 ** (snr / 10))
        return (x + g * n).astype(np.float32)
    conds = {
        "clean headset": clean,
        "white noise 5 dB": [(mix_at(x, rng.standard_normal(len(x)), 5), r) for x, r in clean],
        "nearby talker -6 dB": [(mix_at(x, others[j % len(others)], 6), r) for j, (x, r) in enumerate(clean)],
        "far-field room mic (real)": [(load_wav(i["audio_path"]), i["reference"]) for i in sdm],
    }
    print(f"{'condition':28s} " + " ".join(f"{m:>10s}" for m in methods))
    for cname, data in conds.items():
        row = []
        for mname, f in methods.items():
            tot = {"ref_words": 0, "sub": 0, "del": 0, "ins": 0, "ref_chars": 0, "c_sub": 0, "c_del": 0, "c_ins": 0}
            for x, ref in data:
                hyp = f[1](x)["text"] if isinstance(f, tuple) else k.transcribe(f(x))["text"]
                c = error_counts(ref, hyp)
                for kk in tot:
                    tot[kk] += c[kk]
            row.append(rates(tot)[0] * 100)
        print(f"{cname:28s} " + " ".join(f"{v:9.2f}%" for v in row), flush=True)


if __name__ == "__main__":
    main()
