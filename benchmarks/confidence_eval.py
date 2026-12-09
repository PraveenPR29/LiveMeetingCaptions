"""Does the model know when it is wrong? Word confidence (Parakeet token posteriors) vs correctness on real speech.

    python benchmarks/confidence_eval.py ami_ihm earnings22 edacc_indian
For each threshold: share of wrong words that are flagged (recall), share of correct words flagged (false
alarms), share of clips that would need a second pass.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "backend"))
from bench_utils import load_wav, normalize, read_manifest  # noqa: E402
import parakeet  # noqa: E402


def align_ops(ref, hyp):
    """Levenshtein alignment -> for every hyp position: True if it matches a reference word."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    ok = [False] * m
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            ok[j - 1] = ref[i - 1] == hyp[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return ok


def main():
    m = parakeet.ParakeetONNX(HERE.parent / "models" / "kili")
    confs, oks, clip_min = [], [], []
    for s in sys.argv[1:] or ["ami_ihm", "earnings22", "edacc_indian"]:
        for it in read_manifest(HERE / "data" / s / "manifest.jsonl"):
            r = m.transcribe(load_wav(it["audio_path"]))
            words = [(normalize(w[0]), w[3]) for w in r["words"]]
            words = [(w, c) for w, c in words if w]
            hyp = [w for w, _ in words]
            ok = align_ops(normalize(it["reference"]).split(), hyp)
            confs += [c for _, c in words]
            oks += ok
            clip_min.append(min([c for _, c in words], default=1.0))
    confs, oks = np.array(confs), np.array(oks)
    wrong = ~oks
    print(f"words: {len(oks)}, wrong: {wrong.sum()} ({100 * wrong.mean():.1f}%)")
    print(f"mean confidence: correct {confs[oks].mean():.3f}, wrong {confs[wrong].mean():.3f}")
    for tau in (0.3, 0.5, 0.7, 0.8, 0.9):
        flag = confs < tau
        print(f"flag conf < {tau}: catches {100 * (flag & wrong).sum() / wrong.sum():5.1f}% of wrong words, "
              f"flags {100 * (flag & oks).sum() / oks.sum():5.1f}% of correct words, "
              f"precision {100 * (flag & wrong).sum() / max(1, flag.sum()):5.1f}%, "
              f"clips needing 2nd pass {100 * np.mean(np.array(clip_min) < tau):5.1f}%")


if __name__ == "__main__":
    main()
