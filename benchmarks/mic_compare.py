"""Phase 2 measurement: compare all microphones recorded AT THE SAME TIME (same room, same moment):
level, background noise, how much speech each one hears, clipping. Nothing is saved.

    python benchmarks/mic_compare.py [seconds]
"""
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "backend"))
import audio_fix  # noqa: E402,F401
import soundcard as sc  # noqa: E402
from vad import SileroVAD  # noqa: E402

warnings.filterwarnings("ignore")


def db(x):
    return 20 * np.log10(max(float(x), 1e-9))


def main():
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 15
    mics = sc.all_microphones()
    data = {}

    def rec(m):
        with m.recorder(samplerate=16000, channels=1, blocksize=8000) as r:
            data[m.name] = r.record(numframes=int(secs * 16000))[:, 0]
    th = [threading.Thread(target=rec, args=(m,)) for m in mics]
    for t in th:
        t.start()
    for t in th:
        t.join()
    vad = SileroVAD()
    default = sc.default_microphone().name
    print(f"{secs:.0f} s recorded from all microphones at the same time. Windows default: {default}")
    for name, x in data.items():
        n = len(x) // 512
        r = np.sqrt(np.mean(x[: n * 512].reshape(n, 512) ** 2, axis=1))
        p = vad.probs(x)[:n]
        sp = p >= 0.5
        speech = db(np.sqrt(np.mean(r[sp] ** 2))) if sp.any() else None
        noise = db(np.sqrt(np.mean(r[~sp] ** 2))) if (~sp).any() else None
        print(f"  {name[:40]:40s} speech heard {100 * sp.mean():5.1f}%  speech level "
              f"{'%6.1f dBFS' % speech if speech is not None else '    none  '}  background {noise:6.1f} dBFS  "
              f"peak {db(np.abs(x).max()):6.1f} dBFS  clipping {100 * np.mean(np.abs(x) >= 0.99):.2f}%")


if __name__ == "__main__":
    main()
