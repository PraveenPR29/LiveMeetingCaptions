"""Duplicate captions: the same speech captioned from the microphone AND the meeting audio.

Typical cause: the microphone hears a remote participant (loudspeaker, or the person is in the same room) while the
meeting audio carries the same voice. Both lines are KEPT. The copy gets a "dup" record:

    line["dup"] = {"of": <id of the line it repeats>, "kind": "full" | "partial", "score": 0.86,
                   "matched": "and we are still stuck on", "lag_s": 0.3, "reason": "6 of 7 words ..."}

  full    - (almost) everything in the copy is in the other line: the clean view folds it under that line
  partial - only part of the copy repeats the other line (the copy also has its own words): shown, with a mark

Which line is the copy: the microphone line, unless the microphone line is the enrolled user's verified voice
(then the meeting audio is repeating the user, so the meeting-audio line is the copy).

Measured problem this replaces (docs/MEETING_QUALITY_AUDIT_2026-12-11.md, 3.1): the old check compared a NEW mic
line only with meeting-audio lines that already existed, using whole-string similarity, so a mic line that finished
first, or that held only part of the other line, was never matched (7 of 7 real duplicates missed).

Rules (all thresholds in PARAMS, overridable with the setting "duplicate_params"):
  * both lines must overlap in time (each widened by max_lag_s)
  * matched words must be heard at the same moment: median word-time difference <= max_lag_s when both lines have
    word times (interp_max_lag_s when times are only estimated) - someone REPEATING a sentence afterwards is not
    a duplicate
  * enough words: >= min_words matching AND >= min_coverage of the shorter line; lines of 1-2 words only when they
    match completely and within short_max_lag_s
Text is compared after normalisation (Unicode NFC, lower case, no punctuation) and works for Tamil, English and
mixed text (Tamil vowel signs are part of words; Python's \\w alone would split them off).
"""
import difflib
import re
import statistics
import unicodedata

PARAMS = {
    "max_lag_s": 1.5,          # same speech arrives on both sources within this (echo, network delay)
    "interp_max_lag_s": 4.0,   # the same when word times are only estimated from the line's start / end
    "min_words": 3,            # matching words needed (unless the short-line rule applies)
    "min_coverage": 0.75,      # share of the shorter line's words that must match
    "full_coverage": 0.8,      # share of the copy's words that must match to fold it away in the clean view
    "short_max_words": 2,      # lines this short: all words must match ...
    "short_max_lag_s": 0.6,    # ... at (nearly) the same moment
    "fuzzy_token": 0.75,       # "then"/"than", "stuck"/"stucked": similar spellings of one word count as a match
    "fuzzy_min_len": 4,        # ... only for words at least this long
}

_TOKEN = re.compile(r"[\wऀ-෿']+")          # letters/digits + all Indic blocks (incl. Tamil vowel signs)


def params(overrides=None):
    p = dict(PARAMS)
    for k, v in (overrides or {}).items():
        if k in p:
            try:
                p[k] = type(PARAMS[k])(v)
            except (TypeError, ValueError):
                pass
    return p


def tokens(text):
    text = unicodedata.normalize("NFC", str(text or "")).lower()
    return [t.strip("'") for t in _TOKEN.findall(text) if t.strip("'_")]


def _timed_tokens(line):
    """[(token, time)], and whether the times are real word times."""
    words = line.get("words") or []
    out = []
    for w in words:
        if not w:
            continue
        mid = (float(w[1]) + float(w[2])) / 2 if len(w) >= 3 else float(line.get("t", 0.0))
        out += [(t, mid) for t in tokens(w[0])]
    if out and len(out) >= max(1, len(tokens(line.get("text"))) // 2):
        return out, True
    toks = tokens(line.get("text"))
    t0 = float(line.get("t", 0.0))
    t1 = float(line.get("t_end") or t0)
    n = len(toks)
    return [(t, t0 + (t1 - t0) * (i + 0.5) / n) for i, t in enumerate(toks)], False


def near(a, b, p=None):
    """The two lines' times overlap (each widened by max_lag_s)."""
    p = p or PARAMS
    pad = p["max_lag_s"]
    a0, a1 = a.get("t", 0.0), a.get("t_end") or a.get("t", 0.0)
    b0, b1 = b.get("t", 0.0), b.get("t_end") or b.get("t", 0.0)
    return a0 - pad <= b1 and b0 - pad <= a1


def _canon(ta, tb, p):
    """Replace each token of tb by a similarly spelled token of ta (fuzzy word match)."""
    vocab = set(ta)
    out = []
    for t in tb:
        if t in vocab or len(t) < p["fuzzy_min_len"]:
            out.append(t)
            continue
        best, score = t, p["fuzzy_token"]
        for v in vocab:
            if len(v) >= p["fuzzy_min_len"]:
                r = difflib.SequenceMatcher(None, t, v).ratio()
                if r >= score:
                    best, score = v, r
        out.append(best)
    return out


def match(a, b, p=None):
    """Do lines a and b contain the same speech? -> evidence dict or None. Symmetric in a / b."""
    p = p or PARAMS
    if not near(a, b, p):
        return None
    (A, a_timed), (B, b_timed) = _timed_tokens(a), _timed_tokens(b)
    if not A or not B:
        return None
    ta, tb = [t for t, _ in A], _canon([t for t, _ in A], [t for t, _ in B], p)
    pairs = []
    for blk in difflib.SequenceMatcher(None, ta, tb, autojunk=False).get_matching_blocks():
        pairs += [(blk.a + k, blk.b + k) for k in range(blk.size)]
    m = len(pairs)
    if not m:
        return None
    lag = statistics.median(B[j][1] - A[i][1] for i, j in pairs)
    timed = a_timed and b_timed
    shorter = min(len(A), len(B))
    cov = m / shorter
    if shorter <= p["short_max_words"] and m < p["min_words"]:
        ok = m == shorter and abs(lag) <= p["short_max_lag_s"]
    else:
        ok = m >= p["min_words"] and cov >= p["min_coverage"] and \
            abs(lag) <= (p["max_lag_s"] if timed else p["interp_max_lag_s"])
    if not ok:
        return None
    return {"matched_words": m, "words_a": len(A), "words_b": len(B), "coverage_a": round(m / len(A), 2),
            "coverage_b": round(m / len(B), 2), "score": round(cov, 2), "lag_s": round(lag, 2),
            "timed": timed, "matched": " ".join(ta[i] for i, _ in pairs)}


def _is_verified_user(line):
    return line.get("source") == "mic" and line.get("speaker") == "you" and "voice_match" in line \
        and not line.get("nearby")


def _record(primary, ev, copy_is_a):
    """ev from match(mic, meeting_line): lag_s = meeting-audio word time minus microphone word time."""
    cov = ev["coverage_a"] if copy_is_a else ev["coverage_b"]
    n_copy = ev["words_a"] if copy_is_a else ev["words_b"]
    return {"of": primary["id"], "kind": None, "score": ev["score"], "coverage": cov, "matched": ev["matched"],
            "lag_s": ev["lag_s"],
            "reason": f"{ev['matched_words']} of {n_copy} words also in the {_src_name(primary)} line "
                      f"[{primary.get('ts', '')}], heard {abs(ev['lag_s']):.1f} s apart"
                      + ("" if ev["timed"] else " (estimated word times)")}


def _src_name(line):
    return "meeting-audio" if line.get("source") == "system" else "microphone"


def link(mic, candidates, p=None):
    """Mark / unmark duplicates between one microphone line and the meeting-audio lines near it.
    Called whenever either side is created or changes (so the order lines finish in does not matter).
    Returns the lines whose "dup" record changed."""
    p = p or PARAMS
    best, best_ev = None, None
    for c in candidates:
        if c is mic or c.get("source") == mic.get("source"):
            continue
        ev = match(mic, c, p)
        if ev and (best_ev is None or (ev["score"], ev["matched_words"]) > (best_ev["score"], best_ev["matched_words"])):
            best, best_ev = c, ev
    wanted = {}                                   # id(line) -> dup record (or None to clear)
    if best is not None:
        if _is_verified_user(mic):                # the meeting audio repeats the user's own voice
            copy, primary, copy_is_a = best, mic, False
        else:
            copy, primary, copy_is_a = mic, best, True
        rec = _record(primary, best_ev, copy_is_a)
        rec["kind"] = "full" if rec["coverage"] >= p["full_coverage"] else "partial"
        wanted[id(copy)] = (copy, rec)
    changed = []
    for line in [mic] + [c for c in candidates if c is not mic]:
        old = line.get("dup")
        target = wanted.get(id(line), (line, None))[1]
        involves_mic = old is not None and (line is mic or old.get("of") == mic.get("id"))
        if target is None and not involves_mic:
            continue                              # a mark that belongs to another pair: leave it
        if target != old:
            if target is None:
                line.pop("dup", None)
            else:
                line["dup"] = target
            changed.append(line)
    return changed


def annotate(lines, p=None):
    """Mark duplicates in a whole (e.g. older, saved) meeting. Changes the given line dicts: use on a copy when the
    stored meeting must stay as it is."""
    p = p or PARAMS
    caps = [l for l in lines if l.get("type", "caption") == "caption"]
    system = [l for l in caps if l.get("source") == "system"]
    for mic in (l for l in caps if l.get("source") == "mic"):
        link(mic, [s for s in system if near(mic, s, p)], p)
    return lines
