"""Live Meeting Captions backend: FastAPI + WebSocket on http://127.0.0.1:8765"""
import asyncio
import json
import threading

from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

import assistant
import audio_capture
import llm_engine
from config import HOST, PORT, TRANSCRIPTS_DIR, load_settings, save_settings
from exporter import EXPORTERS
from meeting_detector import MeetingDetector
from session import Session
from summarizer import summarize
import dedupe
from transcript_view import display_who

app = FastAPI(title="Live Meeting Captions")
from config import UI_DIR  # dev: app/ui, installed: set by Electron
app.mount("/ui", StaticFiles(directory=str(UI_DIR), html=True), name="ui")
ALLOWED_ORIGINS = {f"http://{HOST}:{PORT}", f"http://localhost:{PORT}"}


@app.middleware("http")
async def guard(request: Request, call_next):
    """Only our own window may use the API: the custom header forces a CORS preflight,
    which other websites can't pass, so they can't start/stop captions or read transcripts."""
    if request.url.path.startswith("/api/") and request.url.path != "/api/health":
        if request.headers.get("x-lmc") != "1":
            return JSONResponse({"error": "forbidden"}, status_code=403)
    response = await call_next(request)
    if request.url.path.startswith("/ui"):
        # always re-check the page: otherwise the window keeps showing an old cached screen after an update
        response.headers["Cache-Control"] = "no-cache"
    return response


clients: set[WebSocket] = set()
loop: asyncio.AbstractEventLoop | None = None
last_status: dict = {}
detected_platform = {"name": None}


async def _broadcast(msg):
    dead = []
    for ws in list(clients):
        try:
            await ws.send_text(json.dumps(msg, ensure_ascii=False))
        except Exception:
            dead.append(ws)
    for ws in dead:
        clients.discard(ws)


def emit(msg):
    """Thread-safe: send an event to every connected UI."""
    if msg.get("type") == "status":
        last_status.update(msg)
    if loop:
        asyncio.run_coroutine_threadsafe(_broadcast(msg), loop)


session = Session(emit, load_settings)


def on_meeting_change(platform):
    detected_platform["name"] = platform
    s = load_settings()
    if not s["auto_detect"]:
        return
    if platform:
        emit({"type": "meeting_detected", "platform": platform, "auto_start": s["auto_start"]})
        if s["auto_start"] and not session.running and session.model_state == "ready":
            session.start(platform=platform)
    else:
        emit({"type": "meeting_ended_detected"})


def _no_power_throttling():
    """Keep full CPU speed while the app is in the background during a meeting.
    Windows otherwise may move background processes to slow efficiency cores (EcoQoS), delaying captions."""
    try:
        import ctypes

        class PPT(ctypes.Structure):
            _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        s = PPT(1, 0x1, 0x0)            # PROCESS_POWER_THROTTLING_EXECUTION_SPEED: control it, state = off
        k.SetProcessInformation(ctypes.c_void_p(k.GetCurrentProcess()), 4, ctypes.byref(s), ctypes.sizeof(s))
    except Exception:
        pass


@app.on_event("startup")
async def startup():
    global loop
    loop = asyncio.get_running_loop()
    _no_power_throttling()

    def prepare():                      # speech model first (captions), then the AI model (summaries)
        session.load_model()
        llm_engine.init(emit, load_settings, save_settings)

    threading.Thread(target=prepare, daemon=True).start()
    MeetingDetector(on_meeting_change).start()


# ---------------------------------------------------------------- live control
@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/state")
def state():
    return {**session.state(), "status": last_status, "detected_platform": detected_platform["name"],
            "settings": load_settings(), "ai": llm_engine.status()}


@app.get("/api/ai/status")
def ai_status():
    return llm_engine.status()


@app.post("/api/ai/download")
def ai_download():
    llm_engine.request_download()
    return llm_engine.status()


@app.post("/api/ai/upgrade")
def ai_upgrade(body: dict):
    """Download another AI model in the background; the current one keeps working until it's ready."""
    try:
        llm_engine.start_upgrade(str(body.get("model", "")))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return llm_engine.status()


@app.post("/api/ai/cancel")
def ai_cancel():
    llm_engine.cancel_upgrade()
    return llm_engine.status()


@app.post("/api/start")
def start(body: dict | None = None):
    body = body or {}
    if body.get("settings"):
        save_settings(body["settings"])
    return session.start(platform=body.get("platform") or detected_platform["name"], title=body.get("title"))


@app.post("/api/stop")
def stop():
    return session.stop()


@app.post("/api/bookmark")
def bookmark(body: dict | None = None):
    return session.bookmark((body or {}).get("note", ""))


@app.get("/api/devices")
def devices():
    return audio_capture.list_devices()


@app.get("/api/settings")
def get_settings():
    return load_settings()


# ---------------------------------------------------------------- audio check + "My voice"
def _system_devices():
    """The devices captions would use now: chosen microphone, chosen speaker (or only the meeting apps)."""
    s = load_settings()
    devs = {"mic": s.get("mic_device") or None, "system": s.get("speaker_device") or None}
    if s.get("system_audio") == "apps":
        import process_loopback
        devs["system"] = process_loopback.AppsLoopback(s.get("meeting_apps") or None)
    return devs


def _diag_transcribe(audio, source):
    """What the captions would say for this recording: the same speech model and settings, in <= 20 s pieces."""
    if session.model_state != "ready":
        return "(speech model still loading)"
    texts = []
    for i in range(0, len(audio), 20 * 16000):
        piece = audio[i:i + 20 * 16000]
        if len(piece) >= 8000 and (session.vad is None or session.vad.has_speech(piece)):
            texts.append(session.recognize(piece, source=f"diag-{source}").get("text", ""))
    return " ".join(t for t in texts if t) or "(no words recognised)"


@app.post("/api/diagnostics/check")
def diagnostics_check(body: dict | None = None):
    """Record both sources for a few seconds (not during captions), save WAVs and report the devices used
    (name, native format, dropouts), levels, noise, clipping, speech, overlap, echo, what was recognised from each
    source, and advice."""
    import diagnostics
    if session.running:
        raise HTTPException(409, "Stop captions first")
    body = body or {}
    seconds = max(3, min(30, int(body.get("seconds", 10))))
    from config import DATA_DIR
    return diagnostics.run_check(body.get("scenario", "both"), seconds, DATA_DIR / "diagnostics", session.vad,
                                 _system_devices(), _diag_transcribe)


_MIC_COMPARE = {}


@app.post("/api/diagnostics/compare-mics")
def diagnostics_compare_mics(body: dict | None = None):
    """Record every microphone at the same time. scenario 'me' (you speak) and 'nearby' (someone near you
    speaks, you stay quiet): with both, each microphone's isolation = your voice level - nearby voice level."""
    import diagnostics
    if session.running:
        raise HTTPException(409, "Stop captions first")
    body = body or {}
    scenario = "nearby" if body.get("scenario") == "nearby" else "me"
    seconds = max(5, min(30, int(body.get("seconds", 10))))
    res, errors = diagnostics.compare_mics(seconds, session.vad, _diag_transcribe if scenario == "me" else None)
    _MIC_COMPARE[scenario] = res
    out = {"scenario": scenario, "mics": res, "errors": errors}
    if "me" in _MIC_COMPARE and "nearby" in _MIC_COMPARE:
        iso, best = diagnostics.isolation(_MIC_COMPARE["me"], _MIC_COMPARE["nearby"])
        out["isolation_db"], out["recommended"] = iso, best
    elif scenario == "me":
        ranked = sorted((n for n, m in res.items() if m.get("snr_db") is not None and not m.get("no_signal")),
                        key=lambda n: -res[n]["snr_db"])
        out["recommended"] = ranked[0] if ranked else None
    return out


@app.get("/api/my-voice")
def my_voice_state():
    p = session.profiles.data.get("__my_voice__")
    return {"enrolled": p is not None, "seconds": (p or {}).get("seconds")}


@app.post("/api/my-voice/record")
def my_voice_record(body: dict | None = None):
    """Record the user's voice from the microphone (15 s reading) and store its voice print (on this PC only)."""
    import diagnostics
    import numpy as np
    if session.running:
        raise HTTPException(409, "Stop captions first")
    if session.speaker_enc is None or session.vad is None:
        raise HTTPException(503, "Speech models are still loading")
    seconds = max(8, min(40, int((body or {}).get("seconds", 15))))
    audio, errors = diagnostics.record_sources(seconds, sources=("mic",))
    x = audio["mic"]
    p = session.vad.probs(x)
    speech = np.concatenate([x[i * 512:(i + 1) * 512] for i in range(len(p)) if p[i] >= 0.5]) if len(p) else x[:0]
    if len(speech) < 6 * 16000:
        return {"ok": False, "error": f"Only {len(speech) / 16000:.1f} s of speech heard - speak for the whole time "
                                      f"(nearer the microphone)", "errors": errors}
    emb = session.speaker_enc.embed(speech)
    session.profiles.set_my_voice(emb, round(len(speech) / 16000, 1))
    return {"ok": True, "speech_seconds": round(len(speech) / 16000, 1)}


@app.delete("/api/my-voice")
def my_voice_clear():
    session.profiles.clear_my_voice()
    return {"ok": True}


@app.put("/api/settings")
def put_settings(body: dict):
    old = load_settings()
    new = save_settings(body)
    if new["model"] != old["model"] and not session.running:
        threading.Thread(target=session.load_model, args=(new["model"],), daemon=True).start()
    if any(new[k] != old[k] for k in ("ai_engine", "ai_model", "ollama_url", "ai_auto_download")):
        llm_engine.settings_changed()
    return new


# ---------------------------------------------------------------- history
def _path(mid):
    p = TRANSCRIPTS_DIR / f"{mid}.json"
    if not p.exists() or not mid.replace("-", "").isdigit():
        raise HTTPException(404, "Meeting not found")
    return p


def _load(mid):
    return json.loads(_path(mid).read_text(encoding="utf-8"))


def _store(m):
    _path(m["id"]).write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")


@app.get("/api/meetings")
def meetings():
    out = []
    for p in sorted(TRANSCRIPTS_DIR.glob("*.json"), reverse=True):
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        caps = [l for l in m["lines"] if l.get("type") == "caption"]
        out.append({"id": m["id"], "title": m.get("title"), "started_at": m.get("started_at"),
                    "duration": m.get("duration"), "platform": m.get("platform"), "lines": len(caps),
                    "bookmarks": sum(1 for l in caps if l.get("bookmarked")),
                    "has_summary": bool(m.get("summary")),
                    "languages": sorted({l.get("language_name", "") for l in caps}),
                    "speakers": sorted({display_who(l) for l in caps})})
    return out


def meeting(mid: str):
    """The stored meeting (or the live one) exactly as it is."""
    if session.running and session.meeting and session.meeting["id"] == mid:
        return session.meeting
    return _load(mid)


@app.get("/api/meetings/{mid}")
def meeting_view(mid: str):
    """Meeting for the History view. Meetings saved before duplicate marking get their marks computed here, in
    the response only: the file on disk is not changed."""
    m = meeting(mid)
    if m is session.meeting:
        return m
    s = load_settings()
    if s.get("duplicate_detection", True) and not any("dup" in l for l in m.get("lines", [])):
        dedupe.annotate(m["lines"], dedupe.params(s.get("duplicate_params")))
    return m


@app.patch("/api/meetings/{mid}")
def rename(mid: str, body: dict):
    m = _load(mid)
    if "title" in body:
        m["title"] = str(body["title"])[:200]
    _store(m)
    return {"ok": True}


@app.post("/api/meetings/{mid}/lines/{lid}/star")
def star(mid: str, lid: int):
    live = session.running and session.meeting and session.meeting["id"] == mid
    m = session.meeting if live else _load(mid)
    line = next((l for l in m["lines"] if l.get("id") == lid), None)
    if not line:
        raise HTTPException(404, "Line not found")
    line["bookmarked"] = not line.get("bookmarked")
    if live:
        session._dirty = True
    else:
        _store(m)
    return {"bookmarked": line["bookmarked"]}


@app.delete("/api/meetings/{mid}")
def delete(mid: str):
    if session.running and session.meeting and session.meeting["id"] == mid:
        raise HTTPException(400, "Stop the meeting first")
    _path(mid).unlink()
    return {"ok": True}


@app.post("/api/meetings/{mid}/summary")
def make_summary(mid: str):
    m = meeting(mid)
    s = summarize(m["lines"], load_settings())
    if not (session.running and session.meeting and session.meeting["id"] == mid):
        m["summary"] = s
        _store(m)
    return s


@app.get("/api/meetings/{mid}/speakers")
def get_speakers(mid: str):
    return session.public_speakers(meeting(mid))


@app.post("/api/meetings/{mid}/speakers")
def speakers_op(mid: str, body: dict):
    try:
        return session.speaker_op(mid, body.get("op"), body, _load, _store)
    except (ValueError, KeyError) as e:
        raise HTTPException(400, str(e))


@app.get("/api/voices")
def voices():
    return session.profiles.names()


@app.delete("/api/voices")
def forget_all_voices():
    session.profiles.forget()
    return {"ok": True}


@app.delete("/api/voices/{name}")
def forget_voice(name: str):
    session.profiles.forget(name)
    return {"ok": True}


def _is_live(mid):
    return bool(session.running and session.meeting and session.meeting["id"] == mid)


@app.post("/api/meetings/{mid}/ask")
def ask_meeting(mid: str, body: dict):
    q = str(body.get("question", "")).strip()[:1000]
    if not q:
        raise HTTPException(400, "Empty question")
    m = meeting(mid)
    return assistant.ask(list(m["lines"]), q, load_settings(), body.get("history"), busy=session.running)


@app.post("/api/meetings/{mid}/catchup")
def catchup(mid: str, body: dict | None = None):
    minutes = max(1, min(60, int((body or {}).get("minutes", 5))))
    m = meeting(mid)
    if _is_live(mid):
        now = session.clock()
    else:
        now = max([l.get("t_end") or l["t"] for l in m["lines"] if l.get("type") == "caption"] or [0])
    return assistant.catch_up(list(m["lines"]), now - minutes * 60, minutes, load_settings(), busy=session.running)


@app.get("/api/meetings/{mid}/export")
def export(mid: str, fmt: str = "txt"):
    if fmt not in EXPORTERS:
        raise HTTPException(400, "Unknown format")
    fn, ctype = EXPORTERS[fmt]
    data = fn(meeting(mid))
    return Response(content=data if isinstance(data, bytes) else data.encode("utf-8"), media_type=ctype)


@app.get("/api/search")
def search(q: str):
    q = q.strip().lower()
    if len(q) < 2:
        return []
    hits = []
    for p in sorted(TRANSCRIPTS_DIR.glob("*.json"), reverse=True):
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        for l in m["lines"]:
            if l.get("type") == "caption" and (q in l["text"].lower() or q in (l.get("translation") or "").lower()):
                hits.append({"meeting_id": m["id"], "title": m.get("title"), "ts": l["ts"], "who": display_who(l),
                             "text": l["text"], "translation": l.get("translation")})
                if len(hits) >= 200:
                    return hits
    return hits


# ---------------------------------------------------------------- websocket
@app.websocket("/ws")
async def ws(websocket: WebSocket):
    if websocket.headers.get("origin") not in ALLOWED_ORIGINS:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    clients.add(websocket)
    try:
        await websocket.send_text(json.dumps({"type": "hello", **state()}, ensure_ascii=False))
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        clients.discard(websocket)


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
