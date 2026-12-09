"""Markdown table: original vs improved stream simulations (run_streams.ps1 for both labels first)."""
import json
from pathlib import Path

R = Path(__file__).parent / "results"
SETS = [("ami_ihm", "auto", "English meetings (AMI)"), ("earnings22", "auto", "Business calls (Earnings-22)"),
        ("edacc_indian", "auto", "Indian-accented English"), ("mile_tamil", "auto", "Tamil"),
        ("switch_ta_en", "auto", "Tamil → English switch"), ("mucs_hindi", "hi", "Hindi")]
print("| Set | Volume | Stream WER original | Stream WER improved | Lines (short) original | Lines (short) improved "
      "| Words deleted orig / impr | Processing per utterance, mean s orig / impr | p95 s orig / impr |")
print("|---|---|---|---|---|---|---|---|---|")
tot = {"original": [0, 0], "improved": [0, 0]}
for s, lang, name in SETS:
    for q in ("0.0", "0.1"):
        d = {}
        for lab in ("original", "improved"):
            d[lab] = json.loads((R / f"stream_{lab}_{s}_{lang}_q{q}.json").read_text(encoding="utf-8"))
            tot[lab][0] += d[lab]["sub"] + d[lab]["del"] + d[lab]["ins"]
            tot[lab][1] += d[lab]["ref_words"]
        o, i = d["original"], d["improved"]
        print(f"| {name} | {'quiet (−20 dB)' if q == '0.1' else 'normal'} | {o['stream_WER']} | {i['stream_WER']} | "
              f"{o['lines']} ({o['short_lines(<=2 words)']}) | {i['lines']} ({i['short_lines(<=2 words)']}) | "
              f"{o['del']} / {i['del']} | {o.get('proc_mean_s')} / {i.get('proc_mean_s')} | "
              f"{o.get('proc_p95_s')} / {i.get('proc_p95_s')} |")
print(f"| **All 12 streams** | | **{100 * tot['original'][0] / tot['original'][1]:.2f}** | "
      f"**{100 * tot['improved'][0] / tot['improved'][1]:.2f}** | | | | | |")
