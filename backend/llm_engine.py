"""Built-in AI engine for summaries, Ask and Catch-up.

The installed app ships a private copy of the Ollama runtime (signed by Ollama Inc., MIT licence).
Electron starts it on 127.0.0.1:11435 with its own model folder and passes the URL in LMC_LLM_URL.
This module makes sure the chosen model is downloaded (with progress) and tells the rest of the app
which server and model to use. Users never install or see Ollama.

Engines (setting "ai_engine"):
  auto      built-in engine if present, otherwise an Ollama server at "ollama_url" (developer setups)
  external  always use "ollama_url" (e.g. a team server)
  off       no local AI (built-in rule-based summary, or Groq if a key is set)
"""
import json
import os
import threading
import time
import urllib.request

AI_MODELS = {   # the choices in Settings -> AI summaries (size = download size)
    # Qwen 2.5 1.5B tested better than Llama 3.2 1B (which invented facts) and is smaller
    "qwen2.5:1.5b": {"label": "Fast: Qwen 2.5 1.5B (recommended)", "tier": "Fast", "name": "Qwen 2.5 1.5B",
                     "size": "1.0 GB", "ram_gb": 8, "quality": 2, "speed": "about 15 s per summary",
                     "about": "Good summaries and task lists. Light on memory, best for most PCs."},
    "llama3.2:3b": {"label": "Better: Llama 3.2 3B", "tier": "Better", "name": "Llama 3.2 3B",
                    "size": "2.0 GB", "ram_gb": 12, "quality": 3, "speed": "about 2× slower",
                    "about": "More precise wording and fewer mistakes in the summary text."},
    "qwen2.5:7b": {"label": "Best: Qwen 2.5 7B", "tier": "Best", "name": "Qwen 2.5 7B",
                   "size": "4.7 GB", "ram_gb": 16, "quality": 4, "speed": "about 5× slower",
                   "about": "Most accurate and detailed. Needs a powerful PC."},
}

_state = {"state": "starting", "message": "Starting AI engine…", "progress": None, "model": None, "url": None}
_upgrade = {}           # background download of another model: {"model", "progress", "state", "message"}
_upgrade_cancel = threading.Event()
_lock = threading.Lock()
_emit = lambda msg: None
_get_settings = dict
_save_settings = lambda updates: None
_wake = threading.Event()


def init(emit, get_settings, save_settings=None):
    global _emit, _get_settings, _save_settings
    _emit, _get_settings = emit, get_settings
    if save_settings:
        _save_settings = save_settings
    threading.Thread(target=_manager, daemon=True, name="ai-engine").start()


def ram_gb():
    """Installed memory, to warn before downloading a model the PC can't run well."""
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MEMORYSTATUSEX()
        m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return round(m.ullTotalPhys / 1024 ** 3)
    except Exception:
        return None


def builtin_url():
    return os.environ.get("LMC_LLM_URL")


def base_url(settings=None):
    s = settings or _get_settings()
    mode = s.get("ai_engine", "auto")
    if mode == "off":
        return None
    if mode == "auto" and builtin_url():
        return builtin_url().rstrip("/")
    return s.get("ollama_url", "http://localhost:11434").rstrip("/")


def status():
    with _lock:
        return dict(_state, models=AI_MODELS, upgrade=dict(_upgrade) or None, ram_gb=_RAM)


_RAM = ram_gb()


def start_upgrade(model):
    """Download another model in the background while the current one keeps working; switch when done."""
    if model not in AI_MODELS:
        raise ValueError("Unknown model")
    with _lock:
        if _upgrade.get("state") == "downloading":
            raise ValueError("Another download is already running")
        url, current = _state.get("url"), _state.get("model")
    url = url or base_url()
    if not url:
        raise ValueError("Local AI is turned off")
    if model == current and _state.get("state") == "ready":
        return
    _upgrade_cancel.clear()
    _set_upgrade(model=model, progress=0, state="downloading",
                 message=f"Downloading {AI_MODELS[model]['tier']} model ({AI_MODELS[model]['size']})…")
    threading.Thread(target=_run_upgrade, args=(url, model), daemon=True, name="ai-upgrade").start()


def cancel_upgrade():
    _upgrade_cancel.set()


def _set_upgrade(**kw):
    with _lock:
        _upgrade.update(kw)
        snap = dict(_state, upgrade=dict(_upgrade) or None)
    _emit({"type": "ai_status", **snap})


def _run_upgrade(url, model):
    def progress(pct, done, total):
        _set_upgrade(progress=pct, message=f"Downloading {AI_MODELS[model]['tier']} model: {pct}%  "
                                           f"{done / 1e9:.2f} / {total / 1e9:.2f} GB")
    try:
        _pull(url, model, on_progress=progress, cancel=_upgrade_cancel)
        if _upgrade_cancel.is_set():
            raise InterruptedError
        _save_settings({"ai_model": model})              # switch; the manager then removes the old model
        with _lock:
            _upgrade.clear()
        _set(state="starting", message=f"Switching to {AI_MODELS[model]['label']}…", force=True)
        _wake.set()
    except InterruptedError:
        with _lock:
            _upgrade.clear()
        _set_upgrade()
        _emit({"type": "toast", "message": "Download cancelled. You're still using the current model."})
        for _ in range(6):                                       # the engine may still be finishing writes
            time.sleep(5)
            _cleanup_store()
    except Exception as e:
        _set_upgrade(state="error", progress=None, message=f"Download failed: {str(e)[:120]}")


def ready():
    """(url, model) when local AI can be used right now, else None."""
    with _lock:
        if _state["state"] == "ready":
            return _state["url"], _state["model"]
    return None


def not_ready_reason():
    st = status()
    if st["state"] == "downloading" and st["progress"] is not None:
        return f"AI engine is still downloading ({st['progress']}%)"
    return st["message"]


def request_download():
    """Start (or retry) preparing the model now, even if auto-download is off."""
    _set(state="starting", message="Preparing AI engine…", progress=None, force=True)
    _wake.set()


def _set(**kw):
    force = kw.pop("force", False)
    with _lock:
        changed = force or any(_state.get(k) != v for k, v in kw.items())
        _state.update(kw)
        snap = dict(_state, upgrade=dict(_upgrade) or None)
    if changed:
        _emit({"type": "ai_status", **snap})


def _get(url, timeout=3):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _has_model(url, model):
    tags = _get(url + "/api/tags").get("models", [])
    names = {m.get("name") for m in tags} | {m.get("model") for m in tags}
    return model in names or (":" not in model and f"{model}:latest" in names)


def _pull(url, model, on_progress=None, cancel=None):
    """Stream /api/pull and report overall progress across all layers. Closing the stream cancels it."""
    req = urllib.request.Request(url + "/api/pull", data=json.dumps({"model": model, "stream": True}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    layers, last = {}, -1
    with urllib.request.urlopen(req, timeout=60) as r:
        for raw in r:
            if cancel is not None and cancel.is_set():
                return                                            # leaving the with-block closes the stream
            if not raw.strip():
                continue
            msg = json.loads(raw)
            if msg.get("error"):
                raise RuntimeError(msg["error"])
            if msg.get("digest") and msg.get("total"):
                layers[msg["digest"]] = (msg.get("completed", 0), msg["total"])
            done = sum(c for c, _ in layers.values())
            total = sum(t for _, t in layers.values())
            pct = int(done * 100 / total) if total else 0
            if pct != last:
                last = pct
                if on_progress:
                    on_progress(pct, done, total)
                else:
                    gb = f"{done / 1e9:.2f} / {total / 1e9:.2f} GB" if total else ""
                    _set(state="downloading", progress=pct, message=f"Downloading AI model {model}: {pct}% {gb}")
            if msg.get("status") == "success":
                return


def _cleanup_store():
    """Delete half-finished downloads (e.g. a cancelled upgrade) and files no installed model uses.
    Only in the app's own private AI folder, and never while a download is running."""
    store = os.environ.get("LMC_AI_MODELS_DIR")
    if not store or _upgrade.get("state") == "downloading" or _state.get("state") == "downloading":
        return
    from pathlib import Path
    root = Path(store)
    blobs = root / "blobs"
    if not blobs.is_dir():
        return
    used = set()
    for mf in (root / "manifests").rglob("*"):
        if mf.is_file():
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
                for layer in [data.get("config", {})] + data.get("layers", []):
                    if layer.get("digest"):
                        used.add(layer["digest"].replace(":", "-"))
            except Exception:
                return                                            # unreadable manifest: don't risk deleting
    for f in blobs.iterdir():
        if "partial" in f.name or (f.name.startswith("sha256-") and f.name not in used):
            try:
                f.unlink()
            except OSError:
                pass                                              # still being written: try again later


def _remove_unused(url, keep):
    """Free disk space: in the app's own private AI engine, delete models other than the selected one
    (e.g. the old model after switching in Settings). Never touches a user's own Ollama server."""
    if not builtin_url() or url != builtin_url().rstrip("/"):
        return
    try:
        for m in _get(url + "/api/tags").get("models", []):
            name = m.get("name") or m.get("model")
            if name == _upgrade.get("model"):                 # being downloaded as an upgrade right now
                continue
            if name and name != keep and name != f"{keep}:latest":
                req = urllib.request.Request(url + "/api/delete", data=json.dumps({"model": name}).encode(),
                                             headers={"Content-Type": "application/json"}, method="DELETE")
                urllib.request.urlopen(req, timeout=30).read()
    except Exception:
        pass


def _manager():
    """Keep the AI engine ready: wait for the server, download the model if needed, react to setting changes."""
    while True:
        s = _get_settings()
        url, model = base_url(s), s.get("ai_model", "llama3.2:3b")
        if not url:
            _set(state="off", message="Local AI is turned off", progress=None, url=None, model=model)
        else:
            try:
                _get(url + "/api/version", timeout=3)
                if _has_model(url, model):
                    _set(state="ready", message=f"AI ready: {AI_MODELS.get(model, {}).get('label', model)}",
                         progress=None, url=url, model=model)
                    _remove_unused(url, model)
                    _cleanup_store()
                elif s.get("ai_auto_download", True) or _wake.is_set():
                    _wake.clear()
                    _set(state="downloading", progress=0, url=url, model=model,
                         message=f"Downloading AI model {model} (one time, {AI_MODELS.get(model, {}).get('size', '')})…")
                    _pull(url, model)
                    continue                                  # re-check, then report ready
                else:
                    _set(state="needs_download", progress=None, url=url, model=model,
                         message=f"AI model not downloaded yet ({AI_MODELS.get(model, {}).get('size', '')})")
            except Exception as e:
                engine = "built-in AI engine" if url == (builtin_url() or "").rstrip("/") else f"Ollama at {url}"
                _set(state="error", progress=None, url=url, model=model,
                     message=f"AI not available ({engine}): {str(e)[:120]}")
        # re-check periodically, or right away when settings change / a download is requested.
        # A download request (state "starting") keeps the flag set so the next pass downloads even
        # when auto-download is off.
        woke = _wake.wait(timeout=20 if _state["state"] in ("error", "starting") else 60)
        if woke and _state["state"] != "starting":
            _wake.clear()


def settings_changed():
    _wake.set()
