"""Spoken-language identification accuracy of the available detectors, restricted to the meeting languages.

    python benchmarks/lid_eval.py --models small large-v3-turbo --langs en,ta,hi
Measured on full clips and on their first 2 s (short utterances are the hard case in live captions).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "backend"))
from bench_utils import SR, load_wav, read_manifest  # noqa: E402
from whisper_onnx import WhisperONNX  # noqa: E402

SETS = ["ami_ihm", "edacc_indian", "earnings22", "mile_tamil", "mucs_hindi"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["small"])
    ap.add_argument("--langs", default="en,ta,hi")
    ap.add_argument("--per-set", type=int, default=20)
    a = ap.parse_args()
    allowed = a.langs.split(",")
    data = []
    for s in SETS:
        for it in read_manifest(HERE / "data" / s / "manifest.jsonl")[: a.per_set]:
            data.append((s, it["language"], load_wav(it["audio_path"])))
    for name in a.models:
        m = WhisperONNX(HERE.parent / "models" / f"whisper-{name}")
        for cut in (None, 2.0):
            per, t_tot = {}, 0.0
            for s, lang, x in data:
                xx = x[: int(cut * SR)] if cut else x
                t0 = time.perf_counter()
                enc = m.encode(xx)
                lang_hat, p = m.detect_language(enc, allowed) if hasattr(m, "detect_language") else \
                    (lambda r: (r["language"], r["lang_prob"]))(m.decode(enc, allowed=allowed, max_tokens=1))
                t_tot += time.perf_counter() - t0
                ok, n = per.get(s, (0, 0))
                per[s] = (ok + (lang_hat == lang), n + 1)
            tot_ok = sum(v[0] for v in per.values()); tot_n = sum(v[1] for v in per.values())
            cells = "  ".join(f"{s} {ok}/{n}" for s, (ok, n) in per.items())
            print(f"whisper-{name:15s} {'first 2 s' if cut else 'full clip':9s} accuracy {100*tot_ok/tot_n:5.1f}%  "
                  f"({t_tot/len(data):.2f}s each)  {cells}", flush=True)


if __name__ == "__main__":
    main()
