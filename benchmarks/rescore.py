"""Re-score saved benchmark results with the current normalisation (no re-recognition needed).

    python benchmarks/rescore.py
"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from bench_utils import error_counts, rates  # noqa: E402

for p in sorted((HERE / "results").glob("*.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    if "clips" not in d or not isinstance(d["clips"], list):
        continue
    tot = {"ref_words": 0, "sub": 0, "del": 0, "ins": 0, "ref_chars": 0, "c_sub": 0, "c_del": 0, "c_ins": 0}
    for c in d["clips"]:
        e = error_counts(c["reference"], c["hypothesis"], c["language_ref"].split("+")[0])
        c.update(e)
        c["wer"], c["cer"] = [round(x, 4) for x in rates(e)]
        for k in tot:
            tot[k] += e[k]
    wer, cer = rates(tot)
    s = d["summary"]
    old = s["WER"]
    s.update({"WER": round(wer * 100, 2), "CER": round(cer * 100, 2), "substitutions": tot["sub"],
              "deletions": tot["del"], "insertions": tot["ins"], "ref_words": tot["ref_words"]})
    p.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    if abs(old - s["WER"]) > 0.005:
        print(f"{p.name:60s} WER {old:6.2f} -> {s['WER']:6.2f}")
