"""Phase 2 measurement: is the digital capture path (Windows resampling 44.1/48 kHz -> 16 kHz, stereo -> mono,
float conversion) faithful? Plays a real speech clip very quietly (about -50 dBFS) through the default speaker,
captures it with the app's system-audio capture, aligns it with the original and reports the conversion SNR,
plus whether the recogniser writes the same text from both. Nothing is saved.

    python benchmarks/conversion_check.py
"""
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "backend"))
from bench_utils import load_wav, read_manifest, resample  # noqa: E402
import audio_fix  # noqa: E402,F401
import soundcard as sc  # noqa: E402

warnings.filterwarnings("ignore")


def main():
    clip = load_wav(read_manifest(HERE / "data" / "earnings22" / "manifest.jsonl")[0]["audio_path"])
    clip = clip / (np.sqrt(np.mean(clip ** 2)) + 1e-9) * 0.003          # about -50 dBFS RMS: barely audible
    spk = sc.default_speaker()
    play = resample(clip, 16000, 48000)
    got = {}

    def capture():
        dev = sc.get_microphone(id=str(spk.name), include_loopback=True)
        with dev.recorder(samplerate=16000, channels=1, blocksize=8000) as r:
            got["x"] = r.record(numframes=int((len(clip) / 16000 + 1.5) * 16000))[:, 0]
    t = threading.Thread(target=capture)
    t.start()
    time.sleep(0.3)
    spk.play(np.stack([play, play], axis=1), samplerate=48000)
    t.join()
    y = got["x"]
    # align: cross-correlation peak
    n = len(clip)
    cc = np.fft.irfft(np.fft.rfft(y, 2 * len(y)) * np.conj(np.fft.rfft(clip, 2 * len(y))))
    lag = int(np.argmax(cc[: len(y)]))
    seg = y[lag:lag + n]
    seg = seg[: len(clip)]
    ref = clip[: len(seg)]
    g = float(np.dot(seg, ref) / np.dot(ref, ref))
    err = seg - g * ref
    snr = 10 * np.log10(np.sum((g * ref) ** 2) / (np.sum(err ** 2) + 1e-20))
    # fair measure: best 33-tap linear filter (absorbs fractional delay and the resamplers' smooth frequency
    # response); what it cannot explain is noise / distortion added by the capture path
    taps = 33
    X = np.stack([np.roll(ref, s) for s in range(-(taps // 2), taps // 2 + 1)], axis=1)[taps:-taps]
    yy = seg[taps:-taps]
    h, *_ = np.linalg.lstsq(X, yy, rcond=None)
    res = yy - X @ h
    snr_lin = 10 * np.log10(np.sum((X @ h) ** 2) / (np.sum(res ** 2) + 1e-20))
    print(f"speaker: {spk.name} | delay {lag / 16000 * 1000:.0f} ms | gain {g:.3f} | "
          f"SNR whole-sample alignment {snr:.1f} dB | SNR after linear-filter fit {snr_lin:.1f} dB")
    import parakeet
    k = parakeet.ParakeetONNX(HERE.parent / "models" / "kili")
    a, b = k.transcribe(clip)["text"], k.transcribe(seg / max(g, 1e-6))["text"]
    print(f"original : {a}\ncaptured : {b}\nsame text: {a == b}")


if __name__ == "__main__":
    main()
