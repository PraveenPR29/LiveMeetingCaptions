"""How stored caption lines are PRESENTED: time order, source labels, short acknowledgements, AI input.

Nothing here changes stored meetings. Lines stay in the meeting file in the order they were finished (their "id"),
with the recogniser's text untouched; every reader orders them by when the speech STARTED ("t").

Mirrored for the UI in app/ui/transcript_view.js (tests/test_transcript_quality.py checks the two lists agree).
"""
import copy

import dedupe

MIC_LABEL = "Microphone"            # anything the microphone picked up: the user, people nearby, other devices
MEETING_LABEL = "Meeting audio"     # meeting audio whose speaker is not known
UNKNOWN_LABEL = "Unknown source"

# Pure acknowledgements / hesitation sounds: folded in the clean view, left out of AI input. Never answers or words
# with meaning: yes, no, okay, stop, sure, right, ஆமா / ஆம் (yes), இல்ல (no), சரி (okay), வேண்டாம் (don't) stay.
FILLERS = {
    "ம்", "ம்ம்", "ம்ம்ம்", "உம்", "உம்ம்", "ஹம்", "ஹ்ம்", "ஹ்ம்ம்", "ஆ", "ஆஹ்", "ஓ",
    "hmm", "hm", "hmmm", "mm", "mmm", "mhm", "uh", "um", "uhm", "umm", "er", "erm", "ah", "oh", "yeah",
}
FILLER_MAX_WORDS = 4


def is_filler(text):
    toks = dedupe.tokens(text)
    return 0 < len(toks) <= FILLER_MAX_WORDS and all(t in FILLERS for t in toks)


def captions(lines):
    return [l for l in lines if l.get("type", "caption") == "caption"]


def ordered(lines):
    """Caption lines by start time; lines that start together keep the order they were created in."""
    return sorted(captions(lines), key=lambda l: (float(l.get("t") or 0.0), l.get("id", 0)))


def display_who(line):
    """Label shown for a line. A microphone line says "You" only when the enrolled voice was recognised
    (voice_match); older meetings stored "You" for every microphone line, shown here as "Microphone"."""
    src, who, spk = line.get("source"), line.get("who"), line.get("speaker")
    if src == "mic" and spk in (None, "you", "mic") and "voice_match" not in line:
        return MIC_LABEL
    if src == "system" and spk in (None, "others") and who in (None, "", "Others"):
        return MEETING_LABEL
    if who:
        return who
    return {"mic": MIC_LABEL, "system": MEETING_LABEL}.get(src, UNKNOWN_LABEL)


def ai_lines(lines, settings=None):
    """Lines given to the AI (summary, Ask, Catch-up): time order, display labels, duplicate copies and pure
    acknowledgements left out (bookmarked lines always kept). Works on copies: stored lines are not changed."""
    s = settings or {}
    caps = [copy.deepcopy(l) for l in captions(lines)]
    if s.get("duplicate_detection", True):
        dedupe.annotate(caps, dedupe.params(s.get("duplicate_params")))
    out = []
    for l in ordered(caps):
        if not l.get("bookmarked"):
            if (l.get("dup") or {}).get("kind") == "full" or is_filler(l.get("text")):
                continue
        l["who"] = display_who(l)
        out.append(l)
    return out
