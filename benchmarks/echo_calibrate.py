"""Calibrate / check echo detection (diagnostics.echo_score) with real speech through a SIMULATED loudspeaker
and room: delay 10-120 ms, reverberation (RT60 0.2-0.6 s), loudspeaker distortion, narrow band, mic noise.

    python benchmarks/echo_calibrate.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "backend"))
from bench_utils import SR, load_wav, read_manifest  # noqa: E402
from diagnostics import echo_score  # noqa: E402


def room(x, rng):
    delay = int(rng.uniform(0.01, 0.12) * SR)
    rt60 = rng.uniform(0.2, 0.6)
    n = int(rt60 * SR)
    tail = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    drr = rng.uniform(0, 10)                       # direct-to-reverberant ratio of a desk speaker at 0.5-1 m
    tail *= np.sqrt(10 ** (-drr / 10) / (tail ** 2).sum())
    ir = tail
    ir[0] += 1.0
    y = np.convolve(np.tanh(2.5 * x) / 2.5, ir)[: len(x)]            # loudspeaker distortion + room
    Y = np.fft.rfft(y)
    Y[np.fft.rfftfreq(len(y), 1 / SR) > rng.uniform(3500, 7000)] = 0   # small speaker / band limit
    y = np.fft.irfft(Y, len(y))
    return np.concatenate([np.zeros(delay), y])[: len(x)].astype(np.float32)


def main():
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
    rng = np.random.default_rng(1)
    raw = [load_wav(i["audio_path"]) for s in ("ami_ihm", "earnings22", "edacc_indian")
           for i in read_manifest(HERE / "data" / s / "manifest.jsonl")]
    clips = []
    for i in range(0, len(raw) - 1, 2):                 # join clips so every test signal is `secs` long
        c = np.concatenate([raw[i], raw[i + 1]])
        if len(c) >= secs * SR:
            clips.append(c[: int(secs * SR)])
    res = {"echo only": [], "double talk": [], "unrelated speech": [], "quiet echo (-30 dB)": []}
    for k in range(len(clips) - 1):
        s, u = clips[k], clips[k + 1]
        noise = (rng.standard_normal(len(s)) * 0.002).astype(np.float32)
        e = room(s, rng)
        g = rng.uniform(0.2, 0.6)
        res["echo only"].append(echo_score(g * e + noise, s)[0])
        res["double talk"].append(echo_score(u + 0.5 * g * e + noise, s)[0])
        res["unrelated speech"].append(echo_score(u + noise, s)[0])
        res["quiet echo (-30 dB)"].append(echo_score(u + 0.03 * e + noise, s)[0])
    print(f"{secs:.0f} s windows, {len(clips) - 1} pairs")
    for name, v in res.items():
        v = np.array(v)
        rates = "  ".join(f">= {t}: {100 * np.mean(v >= t):5.1f}%" for t in (0.2, 0.25, 0.3))
        print(f"{name:22s} median {np.median(v):.3f}  max {v.max():.3f}   {rates}")


if __name__ == "__main__":
    main()
