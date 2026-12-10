"""Capture system audio (WASAPI loopback) and the microphone, cut it into utterances.

Each source runs in its own thread with its own voice detector, so the two never affect each other.

Segmentation (v1.1): Silero VAD on every 32 ms block decides speech / non-speech. (v1.0 used a fixed energy
threshold, which measured on real meeting audio dropped quiet speakers entirely: stream WER 20.6% -> 41.9% when
every third sentence was 20 dB quieter.) An utterance starts when speech is detected (with 320 ms kept from
before), and ends after END_SILENCE_S of non-speech; long monologues are cut at a pause after SOFT_MAX_S
(hard limit HARD_MAX_S). Utterances with less than MIN_SPEECH_S of detected speech are dropped (clicks, coughs).
Joining utterances into full sentences / speaker turns happens in session.py.
"""
import collections
import itertools
import threading
import time
import warnings

import numpy as np
import soundcard as sc

import audio_fix  # noqa: F401  (mics with a plain float mix format, e.g. Brio webcams)

SAMPLE_RATE = 16000
BLOCK = 512                     # 32 ms: Silero VAD's chunk size
START_PROB = 0.5                # speech starts at this probability ...
END_PROB = 0.35                 # ... and is counted as ended below this one (hysteresis)
END_SILENCE_S = 0.6             # pause that ends an utterance
SOFT_MAX_S = 20.0               # after this, end the utterance at the next short pause
HARD_MAX_S = 28.0               # never longer (model windows are ~30 s)
MIN_SPEECH_S = 0.2              # less detected speech than this = not words
PRE_ROLL_BLOCKS = 10            # keep 320 ms before speech starts
KEEP_TAIL_S = 0.3               # trailing silence kept after the last speech
DIGITAL_SILENCE = 1e-4          # RMS below this is never speech (the VAD is fed true silence instead)
_SILENT_BLOCK = np.zeros(512, np.float32)
AGC_TARGET = 0.05               # VAD input gain: recent peak level is lifted towards this RMS ...
AGC_MAX_GAIN = 20.0             # ... by at most 26 dB
HISTORY_S = 30.0                # raw audio kept per source (echo / duplicate check between the sources)
AGC_DECAY = 0.98               # per 32 ms block: recovers in ~1.6 s, so a quiet speaker right after a loud one is lifted

BUFFER_FRAMES = 8000            # WASAPI capture buffer: 500 ms of headroom if the thread is briefly delayed
                                # (reading is still in 32 ms blocks, so this adds no delay)

# fallback (only if the VAD model can't be loaded): v1.0 energy detector
ENERGY_MIN = 0.006

# Dropped audio ("data discontinuity" = the Windows buffer overflowed before it was read) used to be hidden.
# Now every occurrence is counted per capture thread and reported (audio check, meeting stats, warning).
DROPOUTS = collections.Counter()
_IDS = itertools.count(1)
warnings.filterwarnings("always", message=".*data discontinuity.*")
_show = warnings.showwarning


def _count_dropouts(message, category, filename, lineno, file=None, line=None):
    if "discontinuity" in str(message):
        DROPOUTS[threading.current_thread().name] += 1
        return
    _show(message, category, filename, lineno, file, line)


warnings.showwarning = _count_dropouts


def list_devices():
    return {
        "speakers": [s.name for s in sc.all_speakers()],
        "mics": [m.name for m in sc.all_microphones()],
        "default_speaker": sc.default_speaker().name if sc.default_speaker() else None,
        "default_mic": sc.default_microphone().name if sc.default_microphone() else None,
    }


def native_format(dev):
    """(sample rate, channels) the Windows device itself runs at (before conversion to 16 kHz mono)."""
    try:
        from soundcard import mediafoundation as mf
        c = dev._audio_client()
        pp = mf._ffi.new("WAVEFORMATEXTENSIBLE**")
        mf._com.check_error(c[0][0].lpVtbl.GetMixFormat(c[0], pp))
        f = pp[0][0].Format
        out = int(f.nSamplesPerSec), int(f.nChannels)
        mf._ole32.CoTaskMemFree(pp[0])
        return out
    except Exception:
        return None, None


def find_device(source, name=None):
    """-> (soundcard device, warning or None). name '' / None = Windows default. A name that is not connected
    falls back to the default with a warning (e.g. headset unplugged) - never silently."""
    if source == "system":
        default = sc.default_speaker()
        names = [s.name for s in sc.all_speakers()]
        pick = name if name in names else next((n for n in names if name and name.lower() in n.lower()), None)
        spk_name = pick or default.name
        warn = None if not name or pick else f"meeting audio device '{name}' not found, using '{default.name}'"
        return sc.get_microphone(id=str(spk_name), include_loopback=True), warn
    mics = sc.all_microphones()
    pick = next((m for m in mics if m.name == name), None) or \
        next((m for m in mics if name and name.lower() in m.name.lower()), None)
    default = sc.default_microphone()
    warn = None if not name or pick else f"microphone '{name}' not found, using '{default.name}'"
    return pick or default, warn


class SourceStream(threading.Thread):
    """One audio source. Calls on_utterance(source, audio, t_start, t_end, speech_seconds) for each finished
    utterance and keeps current_audio() available for live (partial) captions."""

    def __init__(self, name, on_utterance, clock, vad=None, taps=None, device=None):
        super().__init__(daemon=True, name=f"capture-{name}-{next(_IDS)}")   # unique: per-stream dropout count
        self.source = name              # "system" or "mic"
        self.on_utterance = on_utterance
        self.clock = clock              # function -> seconds since meeting start
        self.vad = vad                  # SileroStream (per source) or None -> energy fallback
        self.vad_silence_feed = True    # give exact digital silence to the VAD (False = v1.4.1 behaviour)
        self.taps = list(taps or [])    # raw-audio listeners (recording, audio check): f(block)
        self.device = device            # None/'' = Windows default; a device name; or an app-only capture object
        self.device_info = {}           # what is actually used: name, native rate / channels, fallback warning
        self._hist = collections.deque(maxlen=int(HISTORY_S * SAMPLE_RATE / BLOCK))
        self._hist_lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._buf = []                  # blocks of the current utterance
        self._probs = []                # VAD probability per block of the current utterance
        self._pre = []
        self._in_speech = False
        self._silent_blocks = 0
        self._noise = 0.003             # energy fallback: adaptive noise floor
        self._t_start = 0.0
        self.level = 0.0                # for the UI level meter
        self.error = None

    def _recorder(self):
        if self.device is not None and not isinstance(self.device, str):   # app-only capture (process_loopback)
            self.device_info = {"name": "Only the meeting apps", "rate": 16000, "channels": 1}
            return self.device.recorder(samplerate=SAMPLE_RATE, channels=1, blocksize=BLOCK)
        dev, warn = find_device(self.source, self.device or None)
        rate, ch = native_format(dev)
        self.device_info = {"name": dev.name, "rate": rate, "channels": ch, "warning": warn}
        return dev.recorder(samplerate=SAMPLE_RATE, channels=1, blocksize=BUFFER_FRAMES)

    @property
    def dropouts(self):
        """How many times Windows had to discard audio of this source (buffer overflow) since it started."""
        return DROPOUTS[self.name]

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
                pending = np.zeros(0, np.float32)
                while not self._stop_evt.is_set():
                    data = rec.record(numframes=BLOCK)
                    mono = data.mean(axis=1) if data.ndim > 1 else data
                    pending = np.concatenate([pending, mono.astype(np.float32)])
                    while len(pending) >= BLOCK:            # always exactly 512-sample blocks for the VAD
                        self._process(pending[:BLOCK])
                        pending = pending[BLOCK:]
        except Exception as e:  # device missing, permission, etc.
            self.error = f"{self.source}: {e or type(e).__name__}"
        finally:
            self._flush()

    # ------------------------------------------------------------------ segmentation
    def _speech_prob(self, block, rms):
        if self.vad is not None:
            # automatic gain for the VAD input only (the audio for recognition is untouched): quiet / distant
            # speakers are lifted towards a normal level. Measured on AMI meeting speech at -20 dB: speech blocks
            # found 57% -> 75% (normal level: 75%); noise, hum and clicks: 0% either way.
            self._peak = max(rms, getattr(self, "_peak", 1e-4) * AGC_DECAY)
            gain = min(AGC_MAX_GAIN, max(1.0, AGC_TARGET / self._peak))
            if rms < DIGITAL_SILENCE:
                # Never speech. Exact digital silence (all samples 0: meeting apps send it between talkers) is
                # also given to the VAD, so its memory follows the audio: skipping it left the state of the last
                # speech in place and the start of the next sentence was missed (10 Dec tests, track 01: deleted
                # words 32 -> 3). Only exact zeros: feeding the near-silent dips inside quiet speech cut that
                # speech short (stream benchmark, quiet speakers: AMI +2.6, Tamil-English +2.0 WER points).
                if self.vad_silence_feed and not block.any():
                    self.vad(_SILENT_BLOCK)
                return 0.0
            return self.vad(block * gain)
        threshold = max(ENERGY_MIN, self._noise * 3.0)          # fallback: v1.0 energy detector
        if rms <= threshold:
            self._noise = 0.98 * self._noise + 0.02 * rms
        return 1.0 if rms > threshold else 0.0

    def audio_between(self, t0, t1):
        """Raw audio of this source between meeting times t0 and t1 (last HISTORY_S seconds), or None."""
        with self._hist_lock:
            parts = [b for t, b in self._hist if t0 - BLOCK / SAMPLE_RATE <= t <= t1 + BLOCK / SAMPLE_RATE]
        return np.concatenate(parts) if parts else None

    def _process(self, block):
        t_now = self.clock()
        with self._hist_lock:
            self._hist.append((t_now, block))
        for tap in self.taps:
            try:
                tap(block)
            except Exception:
                pass
        rms = float(np.sqrt(np.mean(block ** 2)) + 1e-9)
        self.level = min(1.0, rms * 12)
        p = self._speech_prob(block, rms)
        block_s = len(block) / SAMPLE_RATE
        with self._lock:
            if not self._in_speech:
                self._pre.append(block)
                self._pre = self._pre[-PRE_ROLL_BLOCKS:]
                if p >= START_PROB:
                    self._in_speech = True
                    self._buf = list(self._pre)
                    self._probs = [0.0] * (len(self._pre) - 1) + [p]
                    self._pre = []
                    self._silent_blocks = 0
                    self._t_start = max(0.0, self.clock() - len(self._buf) * block_s)
                return
            self._buf.append(block)
            self._probs.append(p)
            self._silent_blocks = self._silent_blocks + 1 if p < END_PROB else 0
            dur = len(self._buf) * block_s
            pause = self._silent_blocks * block_s
            if pause >= END_SILENCE_S or (dur >= SOFT_MAX_S and pause >= 0.15) or dur >= HARD_MAX_S:
                self._emit_locked()

    def _emit_locked(self):
        if not self._buf:
            self._in_speech = False
            return
        block_s = len(self._buf[0]) / SAMPLE_RATE
        keep_tail = int(round(KEEP_TAIL_S / block_s))
        cut = len(self._buf) - max(0, self._silent_blocks - keep_tail)
        blocks, probs = self._buf[:cut], self._probs[:cut]
        audio = np.concatenate(blocks)
        speech_s = sum(1 for p in probs if p >= START_PROB) * block_s
        t0 = self._t_start
        t1 = t0 + len(audio) / SAMPLE_RATE
        self._buf, self._probs, self._in_speech, self._silent_blocks = [], [], False, 0
        if speech_s >= MIN_SPEECH_S:
            self.on_utterance(self.source, audio, t0, t1, speech_s)

    def _flush(self):
        with self._lock:
            if self._in_speech:
                self._emit_locked()


class AudioCapture:
    def __init__(self, sources, on_utterance, clock, vad_factory=None, taps=None, devices=None):
        taps, devices = taps or {}, devices or {}
        self.streams = [SourceStream(s, on_utterance, clock, vad_factory() if vad_factory else None,
                                     taps.get(s), devices.get(s)) for s in sources]

    def stream(self, source):
        return next((s for s in self.streams if s.source == source), None)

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

    def devices(self):
        return {s.source: dict(s.device_info, dropouts=s.dropouts) for s in self.streams}
