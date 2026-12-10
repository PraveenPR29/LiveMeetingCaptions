"""Score the 10 Dec live meeting (system-audio part) and the direct-file runs against the benchmark references.
usage: python score_tests.py <meeting.json> <refs_dir> <direct_dir>"""
import json, re, sys
from pathlib import Path
sys.path.insert(0, r"C:\Users\Trainee 2\Desktop\LiveMeetingCaptions\benchmarks")
from bench_utils import error_counts, rates  # noqa: E402

meeting, refs, direct = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
M = json.loads(meeting.read_text(encoding="utf-8"))
sys_lines = [l for l in M["lines"] if l.get("type") == "caption" and l["source"] == "system"]

def ref_text(name, only_lines=None, speaker=None):
    out = []
    for ln in (refs / f"{name}_REFERENCE.txt").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*(Speaker\s*\w+|பேச்சாளர்\s*\d+)\s*:\s*(.*)$", ln)
        if m and (speaker is None or m.group(1).endswith(speaker)):
            out.append(m.group(2))
    return " ".join(out[:only_lines] if only_lines else out)

def live(t0, t1):
    return [l for l in sys_lines if t0 <= l["t"] < t1]

def direct_text(name):
    p = direct / f"{name}.json"
    if not p.exists():
        return None, []
    d = json.loads(p.read_text(encoding="utf-8"))
    ls = [l for l in d["lines"] if l.get("type") == "caption"]
    return " ".join(l["text"] for l in ls), ls

TRACKS = [  # name, live window (s), language, reference subset, note
    ("01_English_IT_Sprint_Meeting", (0, 136), "en", {}, "full track"),
    ("02_Tamil_IT_Team_Meeting", (136, 214), "ta", {}, "full track"),
    ("03_Tamil_English_CodeSwitch_Meeting", (214, 222), "ta", {"only_lines": 1}, "live: only the first sentence was played"),
    ("04_English_Overlapping_Speakers_MIX", (222, 238), "en", {}, "both speakers (A + B)"),
    ("05_English_Meeting_Low_Background_Noise", (238, 356), "en", {}, "full track"),
]
rows = []
for name, (t0, t1), lang, sub, note in TRACKS:
    ref_name = name.replace("_MIX", "")
    ref = ref_text(ref_name, **sub)
    L = live(t0, t1)
    hyp_live = " ".join(l["text"] for l in L)
    cl = error_counts(ref, hyp_live, lang)
    dtext, dls = direct_text(name)
    ref_full = ref_text(ref_name)
    cd = error_counts(ref_full, dtext, lang) if dtext is not None else None
    lat = [l["shown_at"] - l["t_end"] for l in L if l["shown_at"] >= l["t_end"]]
    spk = sorted({l["speaker"] for l in L})
    langs = {}
    for l in L:
        langs[l.get("language")] = langs.get(l.get("language"), 0) + 1
    doubt = sum(1 for l in L if l.get("language_doubt"))
    rows.append({
        "track": name, "lang": lang, "note": note, "live_lines": len(L),
        "live_wer": rates(cl)[0], "live_cer": rates(cl)[1], "live_sub_del_ins": (cl["sub"], cl["del"], cl["ins"]),
        "ref_words": cl["ref_words"],
        "direct_wer": rates(cd)[0] if cd else None, "direct_cer": rates(cd)[1] if cd else None,
        "direct_sub_del_ins": (cd["sub"], cd["del"], cd["ins"]) if cd else None,
        "direct_lines": len(dls), "direct_speakers": sorted({l.get("speaker") for l in dls}),
        "live_speakers": spk, "live_langs": langs, "language_doubt_lines": doubt,
        "latency_med": sorted(lat)[len(lat) // 2] if lat else None, "latency_max": max(lat) if lat else None,
        "live_text": hyp_live, "direct_text": dtext,
    })

# stems of track 04 (what each speaker alone gives, direct)
for stem, spkr in (("04A_Speaker_A_Clean_Stem", "A"), ("04B_Speaker_B_Clean_Stem", "B")):
    dtext, dls = direct_text(stem)
    if dtext is not None:
        c = error_counts(ref_text("04_English_Overlapping_Speakers", speaker=spkr), dtext, "en")
        rows.append({"track": stem, "direct_wer": rates(c)[0], "direct_cer": rates(c)[1], "direct_text": dtext})

TERMS = ["postgresql", "redis", "mt5", "crm", "api", "refresh token", "401", "1.3.2", "6:45", "6.45", "15 minutes",
         "5 minutes", "4 pm", "regression", "cache", "login bug", "staging", "token rotation", "synchroni"]
def terms(text):
    t = (text or "").lower()
    return {k: (k in t) for k in TERMS}
for r in rows:
    if r["track"].startswith(("01_", "05_")):
        r["terms_live"] = terms(r.get("live_text"))
        r["terms_direct"] = terms(r.get("direct_text"))
print(json.dumps(rows, ensure_ascii=False, indent=1))
