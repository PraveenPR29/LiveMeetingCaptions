"""Paths and user settings.

Development: everything lives in the project folder.
Installed app: Electron sets LMC_DATA_DIR (%LOCALAPPDATA%\\LiveMeetingCaptions) for transcripts, settings,
models and voices, and LMC_UI_DIR for the web UI, because the install folder may not be writable.
"""
import json
import os
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("LMC_DATA_DIR") or ROOT)
UI_DIR = Path(os.environ.get("LMC_UI_DIR") or ROOT / "app" / "ui")
# Offline edition: models ship inside the app (resources\offline-models), Electron passes LMC_MODELS_DIR
MODELS_DIR = Path(os.environ.get("LMC_MODELS_DIR") or DATA_DIR / "models")
TRANSCRIPTS_DIR = DATA_DIR / "transcripts"
SETTINGS_FILE = DATA_DIR / "settings.json"
TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)

HOST = "127.0.0.1"
PORT = 8765

DEFAULTS = {
    # Speech-to-text
    "model": "tamil-english",    # tamil-english (Parakeet: Tamil + English, fast, default) |
                                 # large-v3-turbo / small / base (Whisper: all languages)
    "language": "auto",          # "auto" or a Whisper code: en, hi, ta, te, kn, ml, es, fr, de ...
    "languages": "en,ta",        # meeting languages: what "Auto" may recognise (English first). Only en/ta ->
                                 # Parakeet handles both directly; others -> spoken-language detection decides
    "source": "both",            # both | system | mic
    "translate": False,          # also show an English translation of non-English speech (never replaces it)
    "numbers_as_digits": True,   # show spoken numbers as digits: "four point five percent" -> "4.5%"
    "verify": False,             # second pass on uncertain English words (needs Whisper Large v3 Turbo; verify.py).
                                 # Off by default: on 100 public clips it changed 6 lines (3 fixed, 1 worse) at
                                 # ~6 s CPU per checked line - enable and measure on your own recordings
    "meeting_topic": "",         # what meetings are about, e.g. "forex trading platform, MT5 support" (context only)
    # Audio sources
    "mic_device": "",            # microphone name ('' = Windows default)
    "speaker_device": "",        # device whose sound is captioned as meeting audio ('' = Windows default)
    "system_audio": "all",       # all (everything the PC plays) | apps (only the meeting apps below: no videos/ads)
    "meeting_apps": "Teams.exe, ms-teams.exe, Zoom.exe, Webex.exe, chrome.exe, msedge.exe, firefox.exe, Slack.exe",
    "nearby_voices": "label",    # microphone, once "My voice" is recorded: label | hide | off
    "save_audio": False,         # keep the raw audio of each source (diagnosis; stays on this PC)
    "mic_enhance": False,        # GTCRN on the mic: helped only with a nearby talker, hurt otherwise (enhance.py)
    # names / technical terms: boosted in decoding only when actually spoken (Parakeet), prompt for Whisper
    "custom_words": "MT5, MetaTrader, PostgreSQL, Python, API, Redis, WebSocket, Kubernetes, Forex, Leverage, "
                    "Margin, Liquidity, Commission, Withdrawal, Deposit",
    # Duplicates: the same speech heard by the microphone AND the meeting audio (dedupe.py). Both lines are kept;
    # the copy is marked and folded in the clean view. duplicate_params overrides dedupe.PARAMS, e.g. {"max_lag_s": 2}
    "duplicate_detection": True,
    "duplicate_params": {},
    # Speakers
    "speaker_names": True,       # tell speakers apart (Speaker 1, Speaker 2...)
    "remember_voices": True,     # remember renamed voices for future meetings (stored in voices.json)
    # Alerts
    "alert_keywords": "",        # comma separated, e.g. "Ravi, deadline, urgent"
    # Meeting detection
    "auto_detect": True,         # watch for Meet/Teams/Zoom using the mic
    "auto_start": False,         # start captions automatically (otherwise just prompt)
    # AI (summaries, Ask, Catch-up): built-in local engine, see llm_engine.py
    "ai_engine": "auto",         # auto (built-in engine) | external (own Ollama server at ollama_url) | off
    "ai_model": "qwen2.5:1.5b",  # qwen2.5:1.5b (fast, default) | llama3.2:3b (better) | qwen2.5:7b (best)
    "ai_auto_download": True,    # download the AI model automatically on first start
    "ollama_url": "http://localhost:11434",   # only for ai_engine = external (or dev without built-in engine)
    "groq_api_key": "",          # optional free key from console.groq.com
    "groq_model": "llama-3.3-70b-versatile",
    # Window
    "hide_from_screen_share": True,
}

RETIRED_AI_MODELS = {"llama3.2:1b"}      # invented facts in tests; users on it move to the current default
_lock = threading.Lock()


def load_settings() -> dict:
    data = dict(DEFAULTS)
    if SETTINGS_FILE.exists():
        try:
            saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            if "ollama_model" in saved and "ai_model" not in saved:      # settings from v1.0
                saved["ai_model"] = saved["ollama_model"]
            if saved.get("ai_model") in RETIRED_AI_MODELS:              # e.g. old default that tested worse
                saved.pop("ai_model")
            if saved.get("model") not in (None, "tamil-english", "large-v3-turbo", "small", "base"):   # removed models
                saved.pop("model")
            data.update({k: v for k, v in saved.items() if k in DEFAULTS})
        except Exception:
            pass
    return data


def save_settings(updates: dict) -> dict:
    """Store only what differs from the defaults, so users automatically get improved defaults in new versions."""
    with _lock:
        data = load_settings()
        for k, v in updates.items():
            if k in DEFAULTS:
                data[k] = v
        changed = {k: v for k, v in data.items() if DEFAULTS.get(k) != v}
        SETTINGS_FILE.write_text(json.dumps(changed, indent=2), encoding="utf-8")
        return data
