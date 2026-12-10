"""Phase 2 measurement: does audio capture lose data (WASAPI buffer overruns) when the PC is busy?

Captures the microphone and the system loopback with the app's own capture code for N seconds,
(a) idle and (b) while the speech model runs continuously (like during a meeting), for two WASAPI buffer sizes.
Counts soundcard's "data discontinuity" warnings (the app currently hides them) and compares the samples received
with the samples expected. No audio is saved.

    python benchmarks/capture_dropouts.py [seconds]
"""
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "backend"))
import audio_capture as ac  # noqa: E402

COUNT = {"discontinuity": 0}
_orig = warnings.showwarning


def _count(message, category, *a, **k):
    if "discontinuity" in str(message):
        COUNT["discontinuity"] += 1
    else:
        _orig(message, category, *a, **k)


def load_cpu(stop):
    """The real live workload: Parakeet recognising 8 s of audio again and again on all cores."""
    import parakeet
    k = parakeet.ParakeetONNX(HERE.parent / "models" / "kili")
    x = (np.random.default_rng(0).standard_normal(8 * 16000) * 0.05).astype(np.float32)
    while not stop.is_set():
        k.transcribe(x)


def run(seconds, buffer_frames, busy):
    COUNT["discontinuity"] = 0
    got = {"mic": 0, "system": 0}
    t0 = time.time()

    class S(ac.SourceStream):
        def _recorder(self):
            dev = ac.sc.default_microphone() if self.source == "mic" else \
                ac.sc.get_microphone(id=str(ac.sc.default_speaker().name), include_loopback=True)
            return dev.recorder(samplerate=16000, channels=1, blocksize=buffer_frames)

        def _process(self, block):
            got[self.source] += len(block)

    streams = [S(s, lambda *a: None, lambda: time.time() - t0, None) for s in ("mic", "system")]
    stop = threading.Event()
    if busy:
        threading.Thread(target=load_cpu, args=(stop,), daemon=True).start()
        time.sleep(3)                                   # model loaded and running
    t0 = time.time()
    for s in streams:
        s.start()
    time.sleep(seconds)
    for s in streams:
        s.stop()
    for s in streams:
        s.join(3)
    stop.set()
    el = time.time() - t0
    exp = el * 16000
    print(f"buffer {buffer_frames / 16:5.0f} ms  {'BUSY (speech model running)' if busy else 'idle':28s} "
          f"discontinuities {COUNT['discontinuity']:3d}   received mic {100 * got['mic'] / exp:5.1f}%  "
          f"system {100 * got['system'] / exp:5.1f}% of expected", flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("always", message=".*discontinuity.*")
    warnings.showwarning = _count
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 20
    for frames in (512, 8000):
        for busy in (False, True):
            run(secs, frames, busy)
