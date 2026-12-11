"""Meeting summary: summary, key decisions, action items.

Tries, in order:
  1. Local AI: the app's built-in engine (see llm_engine.py): free, private, nothing to install
  2. Groq cloud free tier (only if the user adds a free API key in Settings)
  3. Built-in rule-based summary (always works, offline)
"""
import json
import re
import urllib.request
from collections import Counter

import llm_engine
from transcript_view import MEETING_LABEL, MIC_LABEL, ai_lines

SYSTEM = ("You are an expert meeting assistant. You only report what is actually said in the transcript. "
          "Never invent names, dates or tasks. Always answer in English, even if the transcript is in another "
          "language. Reply with ONLY valid JSON.")

# The transcript given to the AI (transcript_view.ai_lines) is in time order, without the microphone copies of
# meeting-audio speech and without bare acknowledgements ("mm", "ம்"). The stored transcript is never changed.
LABELS = f"""How to read the speaker labels:
- "Speaker N" or a person's name: a participant heard through the meeting audio. Two labels may still be the same
  person (voice tracking is not perfect).
- "{MEETING_LABEL}": meeting audio whose speaker is not known.
- "{MIC_LABEL}": picked up by the note-taker's microphone. It may be the note-taker, a person near them, or
  background talk that is not part of the meeting. Do NOT assume a "{MIC_LABEL}" line was said by the note-taker,
  and do not treat unrelated background talk as meeting discussion.
- "You": the note-taker (their voice was recognised).
- "Nearby voice": someone near the note-taker who is not the note-taker."""

RULES = f"""Only report what the transcript supports:
- a decision only if it is clearly stated or agreed in the transcript;
- an owner only if the transcript says who will do the task (a name, "Speaker N" or "You"); otherwise leave the
  owner empty. Never use "{MIC_LABEL}" or "{MEETING_LABEL}" as an owner;
- a deadline only if one is said; otherwise leave it empty;
- put in "unclear" anything important that is missing or uncertain: a task with no clear owner, a speaker who
  could not be identified, a sentence that looks misrecognised or cut off. Never fill a gap by guessing."""

PROMPT = """Meeting transcript (each line: [time] speaker: text):
---
{transcript}
---
""" + LABELS + "\n" + RULES + """
Return JSON with exactly these keys:
{{"summary": "4-6 sentences: purpose of the meeting, main points discussed, outcome",
  "decisions": ["each decision or agreement that was made"],
  "action_items": [{{"task": "what must be done", "owner": "who will do it if the transcript says so, else empty", "due": "deadline if mentioned, else empty"}}],
  "topics": ["3-6 short topic labels"],
  "unclear": ["important points that are missing or uncertain"]}}
Use empty lists when there are no decisions, action items or unclear points."""

ACTIONS_PROMPT = """Meeting transcript:
---
{transcript}
---
""" + LABELS + """
List EVERY action item in this meeting. An action item is any task that a person said they WILL do
("I'll ...", "I will ..."), or was ASKED or ASSIGNED to do ("X, can you ...", "X needs to ...", "please ...").
Go through the transcript line by line and do not skip any. If a speaker says "I'll" the owner is the
person who was just asked, or the speaker label - but never "{mic}" or "{meeting}": leave the owner empty then.
Write each task as a short imperative phrase.
Only include work that still has to be DONE AFTER the meeting. Do NOT include: decisions or agreements
(e.g. "we agreed to move the launch"), work that is already finished, or general discussion.
Return JSON: {{"action_items": [{{"task": "...", "owner": "name or empty", "due": "deadline or empty"}}]}}"""
ACTIONS_PROMPT = ACTIONS_PROMPT.replace("{mic}", MIC_LABEL).replace("{meeting}", MEETING_LABEL)

MERGE_PROMPT = """Below are JSON summaries of consecutive parts of ONE long meeting, in order.
Merge them into a single summary of the whole meeting. Remove duplicates, keep every distinct decision,
action item and unclear point. Do not add anything that is not in the parts.
---
{parts}
---
Return JSON with exactly these keys:
{{"summary": "5-8 sentences covering the whole meeting", "decisions": ["..."],
  "action_items": [{{"task": "...", "owner": "...", "due": "..."}}], "topics": ["..."], "unclear": ["..."]}}"""

CHUNK_CHARS = 14000          # ~3.5k tokens per call, fits an 8k context with room for the answer
NUM_CTX = 8192


def _post(url, payload, headers=None, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _as_list(v):
    if not v:
        return []
    return v if isinstance(v, list) else [v]


def _parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    data = json.loads(m.group(0) if m else text)
    actions = []
    for a in _as_list(data.get("action_items")):
        if isinstance(a, str):
            a = {"task": a}
        if isinstance(a, dict) and str(a.get("task", "")).strip():
            owner = str(a.get("owner") or "").strip()
            actions.append({"task": str(a["task"]).strip(),
                            "owner": "" if owner.lower() in ("unknown", "none", "n/a", "empty") else owner,
                            "due": str(a.get("due") or "").strip().replace("empty", "")})
    summary = data.get("summary", "")
    if isinstance(summary, list):
        summary = " ".join(map(str, summary))
    return {
        "summary": str(summary).strip(),
        "decisions": [str(d).strip() for d in _as_list(data.get("decisions")) if str(d).strip()],
        "action_items": actions,
        "topics": [str(t).strip() for t in _as_list(data.get("topics")) if str(t).strip()],
        "unclear": [str(u).strip() for u in _as_list(data.get("unclear")) if str(u).strip()],
    }


def transcript_text(lines, settings=None):
    """AI input: time order, display labels ("Microphone" unless the user's voice was recognised), without the
    microphone copies of meeting-audio speech and without bare acknowledgements (transcript_view.ai_lines)."""
    return "\n".join(f"[{l['ts']}] {l['who']}: {l.get('translation') or l['text']}"
                     + (" (bookmarked as important)" if l.get("bookmarked") else "")
                     + (" (partly repeats another line)" if (l.get("dup") or {}).get("kind") == "partial" else "")
                     for l in ai_lines(lines, settings))


def _chunks(text, size=CHUNK_CHARS):
    out, cur = [], ""
    for line in text.split("\n"):
        if len(cur) + len(line) > size and cur:
            out.append(cur)
            cur = ""
        cur += line + "\n"
    if cur:
        out.append(cur)
    return out


MAX_ANSWER_TOKENS = 900     # a summary never needs more; stops small models that get stuck in a loop


def _ollama_call(settings, prompt):
    url = settings["_llm_url"] + "/api/chat"
    last_err = None
    for temperature in (0.0, 0.3):          # deterministic first (same meeting -> same summary); retry if not JSON
        res = _post(url, {"model": settings["_llm_model"], "stream": False, "format": "json",
                          "options": {"num_ctx": NUM_CTX, "temperature": temperature,
                                      "num_predict": MAX_ANSWER_TOKENS, "repeat_penalty": 1.1},
                          "keep_alive": "10m",
                          "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]},
                    timeout=300)
        try:
            return _parse_json(res["message"]["content"])
        except Exception as e:
            last_err = e
    raise RuntimeError(f"AI answer was not valid JSON: {last_err}")


SUMMARY_TEXT_PROMPT = """Meeting transcript:
---
{transcript}
---
""" + LABELS + """
Write a summary of this meeting in 3 to 5 full sentences of plain English: what the meeting was about, the main
points discussed, and what was decided. Use people's names when they are mentioned. Only state what the transcript
supports; say when something is unclear. Do not use bullet points."""


def _ollama_plain(settings, prompt, max_tokens=300):
    res = _post(settings["_llm_url"] + "/api/chat",
                {"model": settings["_llm_model"], "stream": False,
                 "options": {"num_ctx": NUM_CTX, "temperature": 0.3, "num_predict": max_tokens, "repeat_penalty": 1.1},
                 "keep_alive": "10m",
                 "messages": [{"role": "system", "content": SYSTEM.replace(" Reply with ONLY valid JSON.", "")},
                              {"role": "user", "content": prompt}]}, timeout=300)
    return res["message"]["content"].strip()


def _groq_call(settings, prompt):
    res = _post("https://api.groq.com/openai/v1/chat/completions",
                {"model": settings["groq_model"], "temperature": 0.2, "response_format": {"type": "json_object"},
                 "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]},
                headers={"Authorization": f"Bearer {settings['groq_api_key']}"}, timeout=90)
    return _parse_json(res["choices"][0]["message"]["content"])


def _llm_summary(call, settings, transcript):
    """Short meetings: one call. Long meetings: summarise each part, then merge (map-reduce)."""
    parts = _chunks(transcript)
    if len(parts) == 1:
        out = call(settings, PROMPT.format(transcript=parts[0]))
    else:
        partials = [call(settings, PROMPT.format(transcript=p)) for p in parts]
        out = call(settings, MERGE_PROMPT.format(parts=json.dumps(partials, ensure_ascii=False)[:CHUNK_CHARS * 2]))
    # dedicated pass: small models miss action items when also writing a summary
    actions = []
    for p in parts:
        try:
            actions += call(settings, ACTIONS_PROMPT.format(transcript=p))["action_items"]
        except Exception:
            pass
    out["action_items"] = _dedupe_actions(actions + out["action_items"], out.get("decisions", []))
    return out


_FILLER = {"the", "a", "an", "to", "by", "for", "of", "on", "and", "will", "needs", "need", "should", "must",
           "please", "can", "you", "i", "we", "next", "this", "that", "our"}
_DONE = re.compile(r"\b(is|are|was|were|has been|have been)\s+(finished|done|complete|completed|merged|ready)\b", re.I)


def _words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _FILLER}


def _similar(a, b):
    wa, wb = _words(a), _words(b)
    return bool(wa and wb) and len(wa & wb) / min(len(wa), len(wb)) >= 0.6


# ---------------------------------------------------------------- grounding: fix small-model mistakes using the transcript
_NOT_NAMES = {"The", "We", "I", "You", "Okay", "Ok", "Please", "Also", "Good", "Great", "Sure", "Yes", "No", "And",
              "So", "But", "Can", "Could", "Will", "Let", "Let's", "That", "This", "It", "Thanks", "Thank", "Hi",
              "Hello", "Morning", "Sounds", "One", "Others", "Speaker", "Monday", "Tuesday", "Wednesday",
              "Thursday", "Friday", "Saturday", "Sunday", "January", "February", "March", "April", "May", "June",
              "July", "August", "September", "October", "November", "December", "Anyone", "Everyone", "Team"}
_GENERIC_OWNER = re.compile(r"^(|you|me|others?|unknown|none|n/?a|speaker \d+|team|everyone|we|i|microphone|"
                            r"meeting audio|nearby voice|unknown source)$", re.I)
_DECISION_WORDS = re.compile(r"\b(decided|decide|agreed|agree|approved|confirmed|final|will go with|go with|moved?|"
                             r"postponed?|changed?|chose|choose|drop(ped)?|cancel(led)?|launch(ing)? on|instead)\b", re.I)


def _same_topic(a, b):
    """Two decisions about the same thing, worded differently: share a date/number or 2+ key words."""
    wa, wb = _words(a) - _STOPISH, _words(b) - _STOPISH
    shared = wa & wb
    return len(shared) >= 2 or any(re.search(r"\d", w) for w in shared)


_STOPISH = {"client", "asked", "agreed", "decided", "decision", "has", "been", "was", "were", "is", "are", "be",
            "okay", "also", "instead", "from", "this", "release", "team", "it"}


def _best_line(text, caps):
    best, score = None, 0.0
    for l in caps:
        wa, wb = _words(text), _words(l.get("translation") or l["text"])
        if wa and wb:
            s = len(wa & wb) / len(wa)
            if s > score:
                best, score = l, s
    return best if score >= 0.4 else None


def _name_in(line_text):
    for pat in (r"(?:^|[.!?]\s+)([A-Z][a-z]{2,}),",                             # "Good point. Anita, please book…"
                r"\b([A-Z][a-z]{2,})\s+(?:will|needs? to|has to|should|must|is going to)\b",   # "Priya needs to…"
                r"\b(?:ask|asked|tell|told)\s+([A-Z][a-z]{2,})\b"):            # "ask Ravi to…"
        for m in re.finditer(pat, line_text):
            if m.group(1) not in _NOT_NAMES:
                return m.group(1)
    return None


def _ground(out, lines):
    caps = [l for l in lines if l.get("type", "caption") == "caption"]
    if not caps:
        return out
    # owners and deadlines: take them from the sentence the task came from
    everything = " ".join(l["text"] + " " + l["who"] for l in caps)
    for a in out["action_items"]:
        src = _best_line(a["task"], caps)
        if not src:
            continue
        text = src.get("translation") or src["text"]
        owner = (a.get("owner") or "").strip()
        if _GENERIC_OWNER.match(owner) or owner not in everything:       # vague or invented owner
            name = _name_in(text)
            says_i_will = re.search(r"\b(I will|I'll|I am going to)\b", text)
            if not name and says_i_will and not _GENERIC_OWNER.match(src["who"]):
                name = src["who"]                                   # "I'll fix it" said by a named speaker
            idx = caps.index(src)
            unidentified = re.match(r"^(microphone|meeting audio|nearby voice|unknown source)$", src["who"], re.I)
            if not name and says_i_will and idx > 0 and not unidentified:   # "Ravi, can you…?" -> "Yes, I'll fix it"
                # (not for "Microphone" lines: whoever said "I'll" there is unknown, so it is no answer to a request)
                name = _name_in(caps[idx - 1].get("translation") or caps[idx - 1]["text"])
            a["owner"] = name or ("" if _GENERIC_OWNER.match(owner) else owner)
        if not a.get("due"):
            due = DUE_PAT.search(text) or DUE_PAT.search(a["task"]) or re.search(
                r"\b(today|tomorrow|tonight|end of (the )?day|eod|this week|next week|this month|next month)\b",
                a["task"] + " " + text, re.I)
            a["due"] = due.group(0) if due else ""
        # tidy the wording: "You will fix…", "Others, can you look into…?", "Anita, please book…" -> "Fix…", "Look into…", "Book…"
        t = re.sub(r"^(You|Others|Speaker \d+|Microphone|Meeting audio)\s*[:,]\s*", "", a["task"])
        lead = re.match(r"^([A-Z][a-z]{2,}),\s*(please\s+|can you\s+|could you\s+)?", t)
        if lead and lead.group(1) not in _NOT_NAMES:
            a["owner"] = a.get("owner") or lead.group(1)
            t = t[lead.end():]
        if a.get("owner"):                  # "Ravi needs to look into…" with owner Ravi -> "Look into…"
            t = re.sub(rf"^{re.escape(a['owner'])}\s+(needs to|has to|should|must|will|is going to)\s+", "", t)
        t = re.sub(r"^(I will|I'll|You will|You'll|We will|We'll|please|can you|could you)\s+", "", t, flags=re.I)
        a["task"] = t.rstrip(" .?")[:1].upper() + t.rstrip(" .?")[1:]
    # decisions: keep real decisions only (small models list status updates), add clear ones from the transcript
    llm = [d for d in out.get("decisions", []) if _DECISION_WORDS.search(d)]
    rule = [l.get("translation") or l["text"] for l in caps if DECISION_PAT.search(l.get("translation") or l["text"])]
    merged = []
    for d in llm + rule:                    # AI wording first (cleaner); transcript sentences only if new
        d = d.strip().strip("[]")
        if d and not any(_similar(d, m) or _same_topic(d, m) for m in merged):
            merged.append(d)
    out["decisions"] = merged
    # safety net: a named person given a task in the transcript ("Ravi will…", "Priya needs to…",
    # "Anita, please…") is added if the AI missed it
    for l in caps:
        text = l.get("translation") or l["text"]
        for sent in re.split(r"(?<=[.!?])\s+", text):
            name = _name_in(sent)
            if not name or not ACTION_PAT.search(sent) or re.search(r"\?\s*$", sent) and "please" not in sent.lower():
                continue
            clause = re.split(r",\s*(?:and|but)\s+(?:we|they|the)\b", sent)[0]          # "…by Thursday, and we agreed…"
            task = re.sub(rf"^.*?\b{re.escape(name)}\b[,:]?\s*(?:will|needs to|has to|should|must|is going to|please|can you|could you)?\s*",
                          "", clause).strip(" .?")
            if len(task.split()) < 2 or any(_similar(task, a["task"]) for a in out["action_items"]):
                continue
            due = DUE_PAT.search(clause)
            out["action_items"].append({"task": task[:1].upper() + task[1:], "owner": name, "due": due.group(0) if due else ""})
    # a sentence can hold a task and a decision together ("Ravi will send the notes, and we agreed to ship…"):
    # filter tasks against the decision *clauses* only, and drop "tasks" that are really decisions
    decision_clauses = [c for d in merged for c in re.split(r",\s*(?:and|but)\s+|;\s*", d) if _DECISION_WORDS.search(c)]
    out["action_items"] = [a for a in out["action_items"] if not _DECISION_START.match(a["task"])]
    out["action_items"] = _dedupe_actions(out["action_items"], llm + decision_clauses)
    return out


_DECISION_START = re.compile(r"^\s*(we|they|the team|the client|everyone|it was|it is)\s+(have\s+|has\s+)?"
                             r"(agreed|decided|asked|approved|confirmed|chose|will go with)\b", re.I)


def _dedupe_actions(items, decisions=()):
    """Drop duplicates (word overlap, so "update test plan" == "Priya needs to update the test plan by Monday"),
    decisions that small models list as tasks, and work described as already finished."""
    kept = []
    for a in items:
        a["task"] = re.sub(r"^\s*[A-Z][a-z]+:\s*", "", a["task"]).strip()     # "Anita: book…" -> "book…"
        if not a["task"] or _DONE.search(a["task"]):
            continue
        if any(_similar(a["task"], d) for d in decisions):
            continue
        twin = next((k for k in kept if _similar(a["task"], k["task"])), None)
        if twin:                                    # keep the shorter wording, fill in missing owner / due date
            if len(a["task"]) < len(twin["task"]):
                twin["task"] = a["task"]
            twin["owner"] = twin.get("owner") or a.get("owner", "")
            twin["due"] = twin.get("due") or a.get("due", "")
            continue
        kept.append(a)
    return kept


def _ollama(settings, transcript):
    return _llm_summary(_ollama_call, settings, transcript)


def _groq(settings, transcript):
    return _llm_summary(_groq_call, settings, transcript)


ACTION_PAT = re.compile(
    r"\b(will|i'll|we'll|he'll|she'll|they'll|going to|need to|needs to|has to|have to|must|should|"
    r"action item|todo|to do|follow up|take care of|assign(ed)?|by (monday|tuesday|wednesday|thursday|friday|"
    r"tomorrow|today|next week|eod|end of (the )?day|\d{1,2}(st|nd|rd|th)?))\b", re.I)
DECISION_PAT = re.compile(r"\b(decided|agreed|approved|final(ised|ized)?|we will go with|let's go with|confirmed)\b", re.I)
DUE_PAT = re.compile(r"\b(by|before|on)\s+((next\s+)?(monday|tuesday|wednesday|thursday|friday|saturday|sunday|week|month)|"
                     r"tomorrow|today|eod|end of (the )?day|\d{1,2}(st|nd|rd|th)?( \w+)?)", re.I)
STOP = set("the a an and or but to of in on for with is are was were be been it this that i you we they he she "
           "so just yeah okay ok um uh like have has had do does did will would can could should not no yes "
           "what when where who how there here then than about your our my me us them its at by from as if "
           "also all any some more very really going get got know think want let good morning afternoon "
           "evening everyone hello thanks thank right sure fine great one two".split())


def _rule_based(lines):
    caps = [l for l in lines if l.get("type", "caption") == "caption"]
    texts = [(l, l.get("translation") or l["text"]) for l in caps]
    actions, decisions = [], []
    for l, t in texts:
        if ACTION_PAT.search(t):
            due = DUE_PAT.search(t)
            owner = re.match(r"^\s*([A-Z][a-z]+)\s+(will|to|needs|has|should|must)\b", t)
            who = "" if _GENERIC_OWNER.match(l["who"]) and l["who"] != "You" else l["who"]
            actions.append({"task": t, "owner": owner.group(1) if owner else who,
                            "due": due.group(0) if due else ""})
        if DECISION_PAT.search(t):
            decisions.append(t)
    words = [w for _, t in texts for w in re.findall(r"[A-Za-z][A-Za-z\-']{2,}", t.lower()) if w not in STOP]
    topics = [w for w, _ in Counter(words).most_common(8)]
    bookmarks = [l["text"] for l in lines if l.get("bookmarked")]
    end = int(max((l.get("t_end") or l["t"]) for l in caps)) if caps else 0
    duration = f"{end // 3600:02}:{end % 3600 // 60:02}:{end % 60:02}"
    speakers = Counter(l["who"] for l in caps)
    summary = (f"Meeting of {duration} with {len(caps)} caption lines "
               f"({', '.join(f'{k}: {v}' for k, v in speakers.items())}). "
               f"Main topics: {', '.join(topics[:5]) or 'n/a'}.")
    if bookmarks:
        summary += " Bookmarked moments: " + " | ".join(bookmarks[:5])
    return {"summary": summary, "decisions": decisions[:10], "action_items": actions[:15], "topics": topics}


def summarize(lines, settings):
    if not any(l.get("type", "caption") == "caption" for l in lines):
        return {"summary": "No speech was captured.", "decisions": [], "action_items": [], "topics": [],
                "engine": "none"}
    transcript = transcript_text(lines, settings)
    lines = ai_lines(lines, settings)          # copies: grounding and the built-in summary see the same lines
    errors = []
    local = llm_engine.ready()
    if local:
        try:
            s = dict(settings, _llm_url=local[0], _llm_model=local[1])
            out = _ollama(s, transcript)
            if len(re.findall(r"[.!?](\s|$)", out.get("summary", ""))) < 2:      # small models: one-line summary
                try:
                    out["summary"] = _ollama_plain(s, SUMMARY_TEXT_PROMPT.format(transcript=_chunks(transcript)[-1]))
                except Exception:
                    pass
            out = _ground(out, lines)
            out["engine"] = f"Local AI ({local[1]}), private, on this PC"
            return out
        except Exception as e:
            errors.append(f"Local AI: {e}")
    elif settings.get("ai_engine", "auto") != "off":
        errors.append(llm_engine.not_ready_reason())
    if settings.get("groq_api_key"):
        try:
            out = _ground(_groq(settings, transcript), lines)
            out["engine"] = f"Groq ({settings['groq_model']})"
            return out
        except Exception as e:
            errors.append(f"Groq: {e}")
    out = _rule_based(lines)
    reason = "; ".join(e[:120] for e in errors)
    out["engine"] = f"Built-in summary (AI unavailable: {reason})" if reason else "Built-in summary"
    return out
