"""'Only my voice on the microphone': can the app tell the enrolled user from nearby people?

Real speakers from AMI and EdAcc (public recordings). For each speaker with >= 4 clips: enrol on ~15 s
(first clips), then score the remaining clips of the same person (should be accepted) and clips of everyone
else (nearby people: should be rejected). Also: user + a nearby voice talking at the same time (overlap).

    python benchmarks/voice_gate_eval.py
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "backend"))
from bench_utils import SR, load_wav, read_manifest  # noqa: E402
from speakers import SpeakerEncoder  # noqa: E402


def main():
    enc = SpeakerEncoder()
    by = defaultdict(list)
    for s in ("ami_ihm", "edacc_indian", "ami_sdm"):
        for it in read_manifest(HERE / "data" / s / "manifest.jsonl"):
            if it.get("speaker"):              # AMI headset + far-mic sets share speakers: key by speaker id
                by[it["speaker"]].append(load_wav(it["audio_path"]))
    spk = {k: v for k, v in by.items() if len(v) >= 3}
    print(f"speakers with >= 3 clips: {len(spk)}")
    same, other, overlap = [], [], []
    keys = list(spk)
    for k in keys:
        clips = spk[k]
        enrol = np.concatenate(clips[:2])[: 15 * SR]
        e = enc.embed(enrol)
        for c in clips[2:]:
            same.append(float(np.dot(e, enc.embed(c))))
        for k2 in keys:
            if k2 != k:
                for c in spk[k2][:2]:
                    other.append(float(np.dot(e, enc.embed(c))))
        # overlap: the user talking while a nearby person talks at -6 dB
        k2 = keys[(keys.index(k) + 1) % len(keys)]
        for c in clips[2:]:
            o = spk[k2][0][: len(c)]
            mix = c[: len(o)] + 0.5 * o
            overlap.append(float(np.dot(e, enc.embed(mix))))
    same, other, overlap = map(np.array, (same, other, overlap))
    print(f"same person: n={len(same)} median {np.median(same):.3f}; other people: n={len(other)} median "
          f"{np.median(other):.3f}; user+nearby overlap: median {np.median(overlap):.3f}")
    for t in (0.3, 0.35, 0.4, 0.45, 0.5):
        print(f"threshold {t}: user accepted {100 * np.mean(same >= t):5.1f}%   nearby person rejected "
              f"{100 * np.mean(other < t):5.1f}%   user-with-overlap accepted {100 * np.mean(overlap >= t):5.1f}%")


if __name__ == "__main__":
    main()
