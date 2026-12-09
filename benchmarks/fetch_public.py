"""Download small public test sets of REAL human speech into benchmarks/data/<set>/ (wav 16 kHz + manifest.jsonl).

    python benchmarks/fetch_public.py            (about 60 MB, a few minutes)

These are public research recordings, not your meetings. They give repeatable numbers for comparing versions;
results on your own meetings stay "pending" until you add recordings (see README.md).
Uses the Hugging Face datasets-server API (no login).
"""
import io
import json
import random
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bench_utils import load_wav, save_wav, SR  # noqa: E402

API = "https://datasets-server.huggingface.co/rows"
OUT = Path(__file__).parent / "data"
INDIAN_L1 = {"tamil", "hindi", "telugu", "malayalam", "kannada", "bengali", "marathi", "gujarati", "punjabi",
             "urdu", "indian english", "indian"}

SETS = [
    # name, dataset, config, split, text field, language, category, count, filter
    ("ami_ihm", "edinburghcstr/ami", "ihm", "test", "text", "en", "english_business_meeting", 40, "words6"),
    ("ami_sdm", "edinburghcstr/ami", "sdm", "test", "text", "en", "noisy_far_field_meeting", 30, "words6"),
    ("earnings22", "distil-whisper/earnings22", "chunked", "test", "transcription", "en", "english_business_finance", 30, "words6"),
    ("edacc_indian", "edinburghcstr/edacc", "default", "test", "text", "en", "indian_accented_english", 30, "indian"),
    ("mile_tamil", "deepdml/iisc-mile-tamil-asr", "default", "test", "transcription", "ta", "tamil", 30, None),
    ("mucs_hindi", "SkunkWorkLabs/hindi-asr-benchmark", "mucs", "eval", "ref_norm", "hi", "hindi", 30, None),
]


def rows(ds, cfg, split, offset, length=100):
    q = urllib.parse.urlencode({"dataset": ds, "config": cfg, "split": split, "offset": offset, "length": length})
    return json.load(urllib.request.urlopen(f"{API}?{q}", timeout=120))["rows"]


def total(ds, cfg, split):
    q = urllib.parse.urlencode({"dataset": ds, "config": cfg, "split": split, "offset": 0, "length": 1})
    return json.load(urllib.request.urlopen(f"{API}?{q}", timeout=120)).get("num_rows_total", 1000)


def keep(row, text, how):
    if not text or "IGNORE" in text or "<" in text:
        return False
    if how == "words6":
        return len(text.split()) >= 6
    if how == "indian":
        l1 = str(row.get("l1", "")).lower()
        acc = str(row.get("accent", "")).lower()
        return len(text.split()) >= 5 and (l1 in INDIAN_L1 or "india" in acc)
    return True


def fetch(name, ds, cfg, split, field, lang, cat, count, how):
    d = OUT / name
    if (d / "manifest.jsonl").exists():
        print(f"{name}: already there")
        return
    d.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(7)
    n_total = total(ds, cfg, split)
    offsets = list(range(0, max(1, n_total - 100), 100))
    rnd.shuffle(offsets)
    items = []
    for off in offsets:
        for r in rows(ds, cfg, split, off):
            row = r["row"]
            text = str(row.get(field, "")).strip()
            if not keep(row, text, how):
                continue
            audio = row.get("audio") or row.get("wav")
            src = audio[0]["src"]
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "a.wav"
                urllib.request.urlretrieve(src, p)
                x = load_wav(p)
            if not 1.5 <= len(x) / SR <= 28:
                continue
            fn = f"{name}_{len(items):03d}.wav"
            save_wav(d / fn, x)
            items.append({"audio": fn, "reference": text, "language": lang, "category": cat,
                          "source": f"{ds} ({cfg}/{split})", "speaker": str(row.get("speaker_id", row.get("speaker", "")))})
            if len(items) >= count:
                break
            if len(items) % 10 == 0:
                print(f"  {name}: {len(items)}/{count}", flush=True)
        if len(items) >= count:
            break
    (d / "manifest.jsonl").write_text("\n".join(json.dumps(i, ensure_ascii=False) for i in items) + "\n", encoding="utf-8")
    print(f"{name}: {len(items)} clips")


def make_switch_set(n=15):
    """Language switching: a real Tamil clip, a short pause, then a real English clip (constructed from the sets
    above; the switch itself is artificial, the speech is real)."""
    import numpy as np
    from bench_utils import read_manifest
    d = OUT / "switch_ta_en"
    if (d / "manifest.jsonl").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    ta = read_manifest(OUT / "mile_tamil" / "manifest.jsonl")
    en = read_manifest(OUT / "ami_ihm" / "manifest.jsonl")
    items = []
    for i in range(min(n, len(ta), len(en))):
        a, b = load_wav(ta[i]["audio_path"]), load_wav(en[-1 - i]["audio_path"])
        x = np.concatenate([a, np.zeros(int(0.6 * SR), np.float32), b])
        fn = f"switch_{i:03d}.wav"
        save_wav(d / fn, x)
        items.append({"audio": fn, "reference": ta[i]["reference"] + " " + en[-1 - i]["reference"],
                      "language": "ta+en", "category": "language_switching", "source": "constructed: mile_tamil + ami_ihm",
                      "segments": [{"language": "ta", "reference": ta[i]["reference"]},
                                   {"language": "en", "reference": en[-1 - i]["reference"]}]})
    (d / "manifest.jsonl").write_text("\n".join(json.dumps(i, ensure_ascii=False) for i in items) + "\n", encoding="utf-8")
    print(f"switch_ta_en: {len(items)} clips")


if __name__ == "__main__":
    only = set(sys.argv[1:])
    for s in SETS:
        if not only or s[0] in only:
            try:
                fetch(*s)
            except Exception as e:
                print(f"{s[0]}: FAILED {e}")
    make_switch_set()
