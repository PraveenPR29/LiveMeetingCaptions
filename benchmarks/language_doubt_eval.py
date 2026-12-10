"""False-alarm check for the wrong-language warning (session._check_language): per clip, how often is a real
English / Tamil line below WRONG_LANGUAGE_LOGPROB, and would the 3-of-4 warning fire in a run of such lines?

    python benchmarks/language_doubt_eval.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "backend"))
from bench_utils import load_wav, read_manifest  # noqa: E402
import parakeet  # noqa: E402
from session import WRONG_LANGUAGE_LOGPROB  # noqa: E402

SETS = ["ami_ihm", "ami_sdm", "earnings22", "edacc_indian", "mile_tamil", "switch_ta_en", "mucs_hindi"]


def warnings_fired(low):
    """Number of positions where 3 of the last 4 lines were low (the warning condition), in clip order."""
    return sum(1 for i in range(3, len(low) + 1) if sum(low[i - 4 if i >= 4 else 0:i]) >= 3)


def main():
    k = parakeet.ParakeetONNX(HERE.parent / "models" / "kili")
    for s in SETS:
        v = np.array([k.transcribe(load_wav(i["audio_path"]))["avg_logprob"]
                      for i in read_manifest(HERE / "data" / s / "manifest.jsonl")])
        low = list(v < WRONG_LANGUAGE_LOGPROB)
        print(f"{s:13s} clips {len(v):2d}  lines marked 'language?': {100 * np.mean(low):5.1f}%   "
              f"warning condition met: {warnings_fired(low)} times", flush=True)


if __name__ == "__main__":
    main()
