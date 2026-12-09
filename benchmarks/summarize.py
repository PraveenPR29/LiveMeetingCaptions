"""Table of all benchmark results in benchmarks/results (utterance runs + stream simulations).

    python benchmarks/summarize.py [--label original] [--markdown out.md]
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="")
    ap.add_argument("--markdown", default="")
    a = ap.parse_args()
    rows = []
    for p in sorted((HERE / "results").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        s = d.get("summary")
        if not s or (a.label and s.get("label") != a.label):
            continue
        eng = s["engine"] + (f" ({s['app_language']})" if s.get("app_language") else "") + \
            (" lang=auto" if s.get("lang_mode") == "auto" and s["engine"].startswith("whisper") else "")
        rows.append((s["label"], s["set"], eng, s["clips"], s["WER"], s["CER"], s["substitutions"], s["deletions"],
                     s["insertions"], s.get("LID_accuracy"), s["sec_per_clip"], s["RTF"]))
    head = ("version", "set", "engine", "clips", "WER%", "CER%", "sub", "del", "ins", "LID%", "s/clip", "RTF")
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        lines.append("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
    out = "\n".join(lines)
    print(out)
    if a.markdown:
        Path(a.markdown).write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
