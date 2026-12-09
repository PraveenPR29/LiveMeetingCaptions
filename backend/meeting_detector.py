"""Detect when a meeting starts/ends by watching which apps are using the microphone.

Windows records live microphone use in the registry (CapabilityAccessManager):
an app whose LastUsedTimeStop == 0 is using the mic right now. No admin rights needed.
"""
import threading
import time
import winreg

BASE = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone"

# key substring (lower case) -> friendly platform name
MEETING_APPS = {
    "teams": "Microsoft Teams",
    "ms-teams": "Microsoft Teams",
    "zoom": "Zoom",
    "webex": "Webex",
    "slack": "Slack huddle",
    "skype": "Skype",
    "discord": "Discord",
    "chrome.exe": "Browser (Google Meet?)",
    "msedge.exe": "Browser (Google Meet / Teams web?)",
    "firefox.exe": "Browser (Google Meet?)",
    "brave.exe": "Browser (Google Meet?)",
}


def _active_mic_apps():
    found = []

    def scan(path):
        try:
            key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, path)
        except OSError:
            return
        with key:
            i = 0
            while True:
                try:
                    sub = winreg.EnumKey(key, i)
                except OSError:
                    break
                i += 1
                if sub == "NonPackaged":
                    scan(path + "\\" + sub)
                    continue
                try:
                    with winreg.OpenKey(key, sub) as k:
                        stop, _ = winreg.QueryValueEx(k, "LastUsedTimeStop")
                        start, _ = winreg.QueryValueEx(k, "LastUsedTimeStart")
                        if stop == 0 and start:
                            found.append(sub)
                except OSError:
                    pass

    scan(BASE)
    return found


def detect_meeting_app():
    for app in _active_mic_apps():
        low = app.lower()
        if "python" in low or "electron" in low:      # that's us
            continue
        for needle, name in MEETING_APPS.items():
            if needle in low:
                return name
    return None


class MeetingDetector(threading.Thread):
    """Calls on_change(platform_or_None) when a meeting app starts/stops using the mic."""

    def __init__(self, on_change, interval=3.0):
        super().__init__(daemon=True, name="meeting-detector")
        self.on_change = on_change
        self.interval = interval
        self.enabled = True
        self.current = None
        self._misses = 0

    def run(self):
        while True:
            if self.enabled:
                try:
                    app = detect_meeting_app()
                except Exception:
                    app = None
                if app and app != self.current:
                    self.current, self._misses = app, 0
                    self.on_change(app)
                elif not app and self.current:
                    self._misses += 1
                    if self._misses >= 3:               # ~10 s without mic use = meeting over
                        self.current = None
                        self.on_change(None)
                else:
                    self._misses = 0
            time.sleep(self.interval)
