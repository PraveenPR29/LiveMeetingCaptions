"""'Ask the meeting' (Q&A over the transcript) and 'Catch me up' (what did I miss?).

Uses the same free AI chain as the summary: the app's built-in local AI, then Groq (if a key is set).
Without any AI it falls back to showing the most relevant transcript lines.
"""
import os
import re
from collections import Counter

import llm_engine
from summarizer import CHUNK_CHARS, NUM_CTX, STOP, _post
from transcript_view import MEETING_LABEL, MIC_LABEL, ai_lines

_LABELS = (
    f"Labels: 'Speaker N' or a name = a participant heard through the meeting audio; '{MEETING_LABEL}' = meeting "
    f"audio, speaker unknown; '{MIC_LABEL}' = picked up by the reader's microphone: it may be the reader, someone "
    f"near them or background talk, so never assume it was the reader; 'You' = the reader (voice recognised); "
    f"'Nearby voice' = someone near the reader. Say so when it is unclear who said something.")

ASK_SYSTEM = (
    "You answer questions about a meeting using ONLY the transcript you are given. "
    "Cite the timestamps of the lines you used, written exactly like [00:12:30]. "
    "If the transcript does not contain the answer, say you could not find it in the meeting. "
    "Never invent facts. Answer in English, briefly: 1-4 sentences or a short bullet list. "
    "Important: the label before each line (e.g. 'You:', 'Speaker 2:') only shows who was TALKING. "
    "It is not the person a task is for. When a line says 'Anita, please book the audit', Anita is the one "
    "who must book it. In the question, 'I' / 'me' means the person asking you (the reader). " + _LABELS)

CATCHUP_SYSTEM = (
    "You help someone who got distracted during a live meeting. Using ONLY the transcript excerpt, tell them "
    "what they missed in 3-6 short bullet points: main points, decisions, tasks, and especially any question "
    "or request directed at the reader. Cite timestamps like [00:12:30]. English only. No preamble. " + _LABELS)


# ---------------------------------------------------------------- LLM text call
def _clean(text):
    text = re.sub(r"^\s*(here is|here's|here are)\b[^:\n]{0,40}:\s*", "", text.strip(), flags=re.I)
    text = re.sub(r"^\s*(You|Others|Speaker \d+|Microphone|Meeting audio):\s*", "", text)   # echoed speaker label
    # small models sometimes answer and then add "Could not find it…": drop the contradiction
    if re.search(r"\[\d{1,2}:\d{2}:\d{2}\]", text) or len(text) > 80:
        text = re.sub(r"\s*(I )?could not find (it|this|that|the answer)[^.\n]*\.?\s*$", "", text, flags=re.I)
    return text.strip()


def _llm_text(settings, system, prompt, history=None, busy=False):
    """Returns (text, engine). Raises if no LLM is available."""
    msgs = [{"role": "system", "content": system}]
    for h in (history or [])[-6:]:
        if h.get("q") and h.get("a"):
            msgs += [{"role": "user", "content": h["q"]}, {"role": "assistant", "content": h["a"]}]
    msgs.append({"role": "user", "content": prompt})
    errors = []
    local = llm_engine.ready()
    if local:
        try:
            opts = {"num_ctx": NUM_CTX, "temperature": 0.2, "num_predict": 500, "repeat_penalty": 1.1}
            if busy:   # captions are running: leave CPU for Whisper
                opts["num_thread"] = max(2, (os.cpu_count() or 4) // 2)
            res = _post(local[0] + "/api/chat",
                        {"model": local[1], "stream": False, "options": opts, "keep_alive": "10m", "messages": msgs})
            return _clean(res["message"]["content"]), f"Local AI ({local[1]})"
        except Exception as e:
            errors.append(f"Local AI: {e}")
    elif settings.get("ai_engine", "auto") != "off":
        errors.append(llm_engine.not_ready_reason())
    if settings.get("groq_api_key"):
        try:
            res = _post("https://api.groq.com/openai/v1/chat/completions",
                        {"model": settings["groq_model"], "temperature": 0.2, "messages": msgs},
                        headers={"Authorization": f"Bearer {settings['groq_api_key']}"}, timeout=90)
            return _clean(res["choices"][0]["message"]["content"]), f"Groq ({settings['groq_model']})"
        except Exception as e:
            errors.append(f"Groq: {e}")
    raise RuntimeError("; ".join(errors))


# ---------------------------------------------------------------- retrieval
def _fmt(l):
    tr = f" (English: {l['translation']})" if l.get("translation") else ""
    return f"[{l['ts']}] {l['who']}: {l['text']}{tr}"


def _terms(text):
    return [w[:6] for w in re.findall(r"[a-z0-9ऀ-෿]{3,}", text.lower()) if w not in STOP]


def _rank(caps, question):
    q = set(_terms(question))
    if not q:
        return []
    df = Counter(t for l in caps for t in set(_terms(l["text"] + " " + l.get("translation", ""))))
    n = len(caps)
    scored = []
    for i, l in enumerate(caps):
        terms = set(_terms(l["text"] + " " + l.get("translation", "")))
        score = sum(1.0 / (1 + df[t] / n * 10) for t in q & terms)
        if score:
            scored.append((score, i))
    return [i for _, i in sorted(scored, reverse=True)]


def _context(caps, question, limit=CHUNK_CHARS):
    full = "\n".join(_fmt(l) for l in caps)
    if len(full) <= limit:
        return full
    keep = set()
    for i in _rank(caps, question)[:40]:            # best matches plus 3 lines around each
        keep.update(range(max(0, i - 3), min(len(caps), i + 4)))
    keep.update(range(max(0, len(caps) - 15), len(caps)))   # recent lines help "what just happened" questions
    out, size, prev = [], 0, None
    for i in sorted(keep):
        s = _fmt(caps[i])
        if size + len(s) > limit:
            break
        if prev is not None and i != prev + 1:
            out.append("…")
        out.append(s)
        size += len(s)
        prev = i
    return "\n".join(out)


# ---------------------------------------------------------------- public
def ask(lines, question, settings, history=None, busy=False):
    caps = ai_lines(lines, settings)       # time order, display labels, no duplicate copies / bare acknowledgements
    if not caps:
        return {"answer": "There are no captions yet, so there's nothing to answer from.", "engine": "none"}
    prompt = f"Meeting transcript:\n---\n{_context(caps, question)}\n---\nQuestion: {question}"
    try:
        text, engine = _llm_text(settings, ASK_SYSTEM, prompt, history, busy)
        return {"answer": text, "engine": engine}
    except Exception as e:
        best = [caps[i] for i in sorted(_rank(caps, question)[:6])]
        body = "\n".join(_fmt(l) for l in best) if best else "No matching lines found."
        return {"answer": f"AI is unavailable, so here are the most relevant lines:\n{body}",
                "engine": f"Keyword search ({str(e)[:100]})"}


def catch_up(lines, since_t, minutes, settings, busy=False):
    caps = [l for l in ai_lines(lines, settings) if (l.get("t_end") or l["t"]) >= since_t]
    if not caps:
        return {"answer": f"Nothing was said in the last {minutes} minutes.", "engine": "none"}
    excerpt = "\n".join(_fmt(l) for l in caps)[-CHUNK_CHARS:]
    prompt = f"Transcript of the last {minutes} minutes:\n---\n{excerpt}\n---\nWhat did I miss?"
    try:
        text, engine = _llm_text(settings, CATCHUP_SYSTEM, prompt, busy=busy)
        return {"answer": text, "engine": engine, "lines": len(caps)}
    except Exception as e:
        body = "\n".join(_fmt(l) for l in caps[-10:])
        return {"answer": f"AI is unavailable. Last lines:\n{body}", "engine": f"none ({str(e)[:100]})",
                "lines": len(caps)}
