"""Fair accuracy comparison of caption apps on the SAME recording against a manually corrected reference.

    python benchmarks/compare_apps.py benchmarks/comparisons/<name>

Folder layout (see docs/COMPETITIVE_BENCHMARK.md):
  comparison.json     metadata: recording, language, audio conditions, and per app: file, version, settings
  reference.txt       what was actually said, typed / corrected by hand (one sentence per line;
                      optional language tag at line start: "[ta] ..." for per-language results)
  <app files>         each app's transcript: .txt, .vtt, .srt, .docx (Teams / Meet export), or .json (Live
                      Captions transcript export from this app)

Metrics per app: WER, CER, substitutions / deletions / insertions, technical-term accuracy, number accuracy,
proper-noun accuracy, sentence completeness (share of reference sentences with >= 90% of words recognised),
per-language WER, and caption latency where the app provides it (this app records when each caption was shown).
No result is produced for an app without its transcript: nothing is estimated or assumed.
"""
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from bench_utils import FILLERS, normalize  # noqa: E402


# ------------------------------------------------------------------ reading transcripts
def read_text_any(path):
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".docx":
        xml = zipfile.ZipFile(p).read("word/document.xml").decode("utf-8")
        paras = re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S)
        return "\n".join(re.sub(r"<[^>]+>", "", " ".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", x))) for x in paras)
    raw = p.read_text(encoding="utf-8-sig", errors="replace")
    if ext == ".json":
        d = json.loads(raw)
        lines = d.get("lines", d) if isinstance(d, dict) else d
        return "\n".join(l.get("text", "") for l in lines if isinstance(l, dict) and l.get("type", "caption") == "caption")
    if ext in (".vtt", ".srt"):
        out = []
        for line in raw.splitlines():
            s = line.strip()
            if not s or s == "WEBVTT" or s.isdigit() or "-->" in s or s.startswith(("NOTE", "STYLE", "Kind:", "Language:")):
                continue
            s = re.sub(r"<v\s+([^>]*)>", "", s)               # Teams/Zoom speaker tags
            s = re.sub(r"</?[^>]+>", "", s)
            s = re.sub(r"^[A-Z][\w .'-]{0,40}:\s", "", s)      # "Speaker Name: text"
            out.append(s)
        return "\n".join(out)
    return raw


def latencies(path):
    """Caption latency from this app's transcript JSON (shown_at - t_end per line)."""
    p = Path(path)
    if p.suffix.lower() != ".json":
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    lines = d.get("lines", []) if isinstance(d, dict) else []
    lat = [l["shown_at"] - l["t_end"] for l in lines if isinstance(l, dict) and "shown_at" in l and "t_end" in l]
    return lat or None


# ------------------------------------------------------------------ alignment + metrics
def align(ref, hyp):
    """-> list of (ref_index or None, hyp_index or None) pairs."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    pairs, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            pairs.append((i - 1, j - 1)); i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            pairs.append((i - 1, None)); i -= 1
        else:
            pairs.append((None, j - 1)); j -= 1
    return pairs[::-1]


def evaluate(ref_lines, hyp_text, language, terms, proper):
    # reference words with sentence index, language and raw form
    rw, rsent, rlang, rraw = [], [], [], []
    for si, line in enumerate(ref_lines):
        lang = language
        m = re.match(r"^\[(\w\w)\]\s*", line)
        if m:
            lang, line = m.group(1), line[m.end():]
        raw_words = line.split()
        for w in raw_words:
            nw = normalize(w, lang).split()
            for x in nw:
                rw.append(x); rsent.append(si); rlang.append(lang); rraw.append(w)
    hw = normalize(hyp_text, language).split()
    pairs = align(rw, hw)
    ok = np.zeros(len(rw), bool)
    sub = dele = ins = 0
    for i, j in pairs:
        if i is not None and j is not None:
            if rw[i] == hw[j]:
                ok[i] = True
            else:
                sub += 1
        elif i is not None:
            dele += 1
        else:
            ins += 1
    n = len(rw)
    res = {"ref_words": n, "WER": round(100 * (sub + dele + ins) / max(1, n), 2), "sub": sub, "del": dele, "ins": ins}
    rc, hc = "".join(rw), "".join(hw)
    res["CER"] = round(100 * char_errors(rc, hc) / max(1, len(rc)), 2)

    def acc(mask):
        k = int(mask.sum())
        return None if k == 0 else f"{int((ok & mask).sum())}/{k} ({100 * (ok & mask).sum() / k:.0f}%)"
    tset = {normalize(t, language) for t in terms}
    term_mask = np.array([w in tset for w in rw]) if rw else np.zeros(0, bool)
    num_mask = np.array([bool(re.fullmatch(r"\d+(\.\d+)?", w)) for w in rw]) if rw else np.zeros(0, bool)
    pset = {normalize(p, language) for p in proper}
    prop_mask = np.array([(w in pset) or (r[:1].isupper() and k > 0 and rsent[k - 1] == rsent[k] and not
                                          rraw[k - 1].endswith((".", "?", "!")))
                          for k, (w, r) in enumerate(zip(rw, rraw))]) if rw else np.zeros(0, bool)
    res["technical_terms"] = acc(term_mask)
    res["numbers"] = acc(num_mask)
    res["proper_nouns"] = acc(prop_mask)
    sents = {}
    for k, s in enumerate(rsent):
        sents.setdefault(s, []).append(ok[k])
    complete = [np.mean(v) >= 0.9 for v in sents.values()]
    res["complete_sentences"] = f"{sum(complete)}/{len(complete)} ({100 * np.mean(complete):.0f}%)" if complete else None
    per_lang = {}
    for lang in sorted(set(rlang)):
        mask = np.array([l == lang for l in rlang])
        per_lang[lang] = f"{100 * (1 - (ok & mask).sum() / mask.sum()):.1f}% words not recognised"
    if len(per_lang) > 1:
        res["per_language"] = per_lang
    return res


def char_errors(a, b):
    if not a:
        return len(b)
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[-1]


def main():
    folder = Path(sys.argv[1])
    meta = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
    ref_lines = [l.strip() for l in (folder / meta.get("reference", "reference.txt")).read_text(
        encoding="utf-8-sig").splitlines() if l.strip()]
    lang = meta.get("language", "en")
    out = {"recording": meta.get("recording"), "language": lang, "conditions": meta.get("conditions"), "apps": {}}
    for app, info in meta["apps"].items():
        f = folder / info["file"]
        if not f.exists():
            out["apps"][app] = {"status": "pending: transcript file not provided", **info}
            continue
        r = evaluate(ref_lines, read_text_any(f), lang, meta.get("terms", []), meta.get("proper_nouns", []))
        lat = latencies(f)
        if lat:
            r["caption_latency_s"] = {"mean": round(float(np.mean(lat)), 2), "p95": round(float(np.percentile(lat, 95)), 2)}
        else:
            r["caption_latency_s"] = info.get("latency_note", "not measured")
        out["apps"][app] = {**info, **r}
    (folder / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    keys = ["WER", "CER", "sub", "del", "ins", "technical_terms", "numbers", "proper_nouns", "complete_sentences",
            "per_language", "caption_latency_s"]
    print(f"Recording: {out['recording']} | language: {lang} | conditions: {out['conditions']}")
    print("| app | version / settings | " + " | ".join(keys) + " |")
    print("|---|---|" + "---|" * len(keys))
    for app, r in out["apps"].items():
        if "status" in r:
            print(f"| {app} | {r.get('version', '')} | {r['status']} |")
            continue
        print(f"| {app} | {r.get('version', '')}; {r.get('settings', '')} | " +
              " | ".join(str(r.get(k, "")) for k in keys) + " |")


if __name__ == "__main__":
    main()
