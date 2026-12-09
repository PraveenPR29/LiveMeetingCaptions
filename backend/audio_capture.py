"""Capture system audio (WASAPI loopback) and the microphone, cut it into utterances.

Each source runs in its own thread. A tiny energy-based voice detector splits the
stream into utterances: an utterance ends after ~0.7 s of silence or 12 s of speech.
"""
import threading
import time
import warnings

import numpy as np
import soundcard as sc

import audio_fix  # noqa: F401  (mics with a plain float mix format, e.g. Brio webcams)

SAMPLE_RATE = 16000
BLOCK = 480                     # 30 ms blocks
END_SILENCE_S = 0.6
MAX_UTTERANCE_S = 12.0
MIN_UTTERANCE_S = 0.5
PRE_ROLL_BLOCKS = 10            # keep 300 ms before speech starts

warnings.filterwarnings("ignore", message=".*data discontinuity.*")


def list_devices():
    return {
        "speakers": [s.name for s in sc.all_speakers()],
        "mics": [m.name for m in sc.all_microphones()],
        "default_speaker": sc.default_speaker().name if sc.default_speaker() else None,
        "default_mic": sc.default_microphone().name if sc.default_microphone() else None,
    }


class SourceStream(threading.Thread):
    """One audio source. Calls on_utterance(source, audio, t_start) for each finished utterance
    and keeps `current_audio()` available for live (partial) captions."""

    def __init__(self, name, on_utterance, clock):
        super().__init__(daemon=True, name=f"capture-{name}")
        self.source = name              # "system" or "mic"
        self.on_utterance = on_utterance
        self.clock = clock              # function -> seconds since meeting start
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._buf = []                  # blocks of the current utterance
        self._pre = []
        self._in_speech = False
        self._silent_blocks = 0
        self._noise = 0.003             # adaptive noise floor
        self._t_start = 0.0
        self.level = 0.0                # for the UI level meter
        self.error = None

    def _recorder(self):
        if self.source == "system":
            spk = sc.default_speaker()
            dev = sc.get_microphone(id=str(spk.name), include_loopback=True)
        else:
            dev = sc.default_microphone()
        return dev.recorder(samplerate=SAMPLE_RATE, channels=1, blocksize=BLOCK)

    def stop(self):
        self._stop_evt.set()

    @property
    def in_speech(self):
        return self._in_speech

    def current_audio(self):
        with self._lock:
            if not self._in_speech or not self._buf:
                return None, 0.0
            return np.concatenate(self._buf), self._t_start

    def run(self):
        try:
            with self._recorder() as rec:
                while not self._stop_evt.is_set():
                    data = rec.record(numframes=BLOCK)
                    mono = data.mean(axis=1) if data.ndim > 1 else data
                    self._process(mono.astype(np.float32))
        except Exception as e:  # device missing, permission, etc.
            self.error = f"{self.source}: {e or type(e).__name__}"
        finally:
            self._flush()

    def _process(self, block):
        rms = float(np.sqrt(np.mean(block ** 2)) + 1e-9)
        self.level = min(1.0, rms * 12)
        threshold = max(0.006, self._noise * 3.0)
        speaking = rms > threshold
        if not speaking:                       # track background noise slowly
            self._noise = 0.98 * self._noise + 0.02 * rms

        with self._lock:
            if not self._in_speech:
                self._pre.append(block)
                self._pre = self._pre[-PRE_ROLL_BLOCKS:]
                if speaking:
                    self._in_speech = True
                    self._buf = list(self._pre)
                    self._pre = []
                    self._silent_blocks = 0
                    self._t_start = max(0.0, self.clock() - PRE_ROLL_BLOCKS * BLOCK / SAMPLE_RATE)
                return
            self._buf.append(block)
            self._silent_blocks = 0 if speaking else self._silent_blocks + 1
            dur = len(self._buf) * BLOCK / SAMPLE_RATE
            if self._silent_blocks * BLOCK / SAMPLE_RATE >= END_SILENCE_S or dur >= MAX_UTTERANCE_S:
                self._emit_locked()

    def _emit_locked(self):
        audio = np.concatenate(self._buf) if self._buf else None
        t0 = self._t_start
        self._buf, self._in_speech, self._silent_blocks = [], False, 0
        if audio is not None and len(audio) / SAMPLE_RATE >= MIN_UTTERANCE_S:
            self.on_utterance(self.source, audio, t0)

    def _flush(self):
        with self._lock:
            if self._in_speech:
                self._emit_locked()


class AudioCapture:
    def __init__(self, sources, on_utterance, clock):
        self.streams = [SourceStream(s, on_utterance, clock) for s in sources]

    def start(self):
        for s in self.streams:
            s.start()
        time.sleep(0.3)
        return [s.error for s in self.streams if s.error]

    def stop(self):
        for s in self.streams:
            s.stop()
        for s in self.streams:
            s.join(timeout=2)

    def levels(self):
        return {s.source: round(s.level, 3) for s in self.streams}
