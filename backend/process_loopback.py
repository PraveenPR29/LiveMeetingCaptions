"""Capture the sound of specific applications only (Windows 10 2004+ process loopback), so videos, ads and
other desktop sound do not reach the captions.

Windows API: ActivateAudioInterfaceAsync("VAD\\Process_Loopback", IAudioClient,
AUDIOCLIENT_ACTIVATION_PARAMS{PROCESS_LOOPBACK, pid, INCLUDE_TARGET_PROCESS_TREE}) - the documented way
(Microsoft "ApplicationLoopback" sample). Implemented with ctypes only (no extra packages, nothing unsigned).

One capture per running meeting app (top-level process + its child processes, e.g. a browser's audio
service); their sound is mixed. Apps started later are picked up every few seconds.
Limitation: a browser is one app - a video in another tab of the same browser is captured too.
"""
import ctypes
import ctypes.wintypes as wt
import threading
import time

import numpy as np

ole32 = ctypes.OleDLL("ole32")
mmdevapi = ctypes.OleDLL("Mmdevapi")
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

HRESULT = ctypes.c_long


class GUID(ctypes.Structure):
    _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16), ("Data3", ctypes.c_uint16),
                ("Data4", ctypes.c_ubyte * 8)]

    @classmethod
    def of(cls, s):
        g = cls()
        ole32.CLSIDFromString(ctypes.c_wchar_p(s), ctypes.byref(g))
        return g


IID_IUnknown = GUID.of("{00000000-0000-0000-C000-000000000046}")
IID_IAgileObject = GUID.of("{94ea2b94-e9cc-49e0-c0ff-ee64ca8f5b90}")
IID_IActivateCompletion = GUID.of("{41D949AB-9862-444A-80F6-C261334DA5EB}")
IID_IAudioClient = GUID.of("{1CB9AD4C-DBFA-4c32-B178-C2F568A703B2}")
IID_IAudioCaptureClient = GUID.of("{C8ADBD64-E71E-48a0-A4DE-185C395CD317}")


class LOOPBACK_PARAMS(ctypes.Structure):
    _fields_ = [("TargetProcessId", wt.DWORD), ("ProcessLoopbackMode", ctypes.c_int)]


class ACTIVATION_PARAMS(ctypes.Structure):
    _fields_ = [("ActivationType", ctypes.c_int), ("ProcessLoopbackParams", LOOPBACK_PARAMS)]


class PROPVARIANT_BLOB(ctypes.Structure):           # PROPVARIANT with vt = VT_BLOB (x64 layout, 24 bytes)
    _fields_ = [("vt", ctypes.c_ushort), ("r1", ctypes.c_ushort), ("r2", ctypes.c_ushort), ("r3", ctypes.c_ushort),
                ("cbSize", ctypes.c_ulong), ("pad", ctypes.c_ulong), ("pBlobData", ctypes.c_void_p)]


class WAVEFORMATEX(ctypes.Structure):
    _fields_ = [("wFormatTag", wt.WORD), ("nChannels", wt.WORD), ("nSamplesPerSec", wt.DWORD),
                ("nAvgBytesPerSec", wt.DWORD), ("nBlockAlign", wt.WORD), ("wBitsPerSample", wt.WORD),
                ("cbSize", wt.WORD)]


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", wt.DWORD), ("cntUsage", wt.DWORD), ("th32ProcessID", wt.DWORD),
                ("th32DefaultHeapID", ctypes.c_void_p), ("th32ModuleID", wt.DWORD), ("cntThreads", wt.DWORD),
                ("th32ParentProcessID", wt.DWORD), ("pcPriClassBase", ctypes.c_long), ("dwFlags", wt.DWORD),
                ("szExeFile", ctypes.c_wchar * 260)]


def _vcall(obj, index, restype, *args, argtypes=()):
    """Call method `index` of the COM interface pointer `obj` (vtable call)."""
    vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    fn = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtbl[index])
    return fn(obj, *args)


def _check(hr, what):
    if hr < 0:
        raise OSError(f"{what} failed: HRESULT 0x{hr & 0xFFFFFFFF:08X}")


# ---- IActivateAudioInterfaceCompletionHandler implemented in Python (agile, so callable from any thread)
_QI = ctypes.WINFUNCTYPE(HRESULT, ctypes.c_void_p, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p))
_REF = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)
_DONE = ctypes.WINFUNCTYPE(HRESULT, ctypes.c_void_p, ctypes.c_void_p)


class _Handler:
    def __init__(self):
        self.event = threading.Event()
        self.op = None

        def qi(this, riid, ppv):
            if any(bytes(riid.contents) == bytes(g) for g in (IID_IUnknown, IID_IAgileObject, IID_IActivateCompletion)):
                ppv[0] = this
                return 0
            ppv[0] = None
            return -2147467262                          # E_NOINTERFACE

        def done(this, op):
            self.op = op
            self.event.set()
            return 0
        self._fns = (_QI(qi), _REF(lambda this: 1), _REF(lambda this: 1), _DONE(done))
        self._vtbl = (ctypes.c_void_p * 4)(*[ctypes.cast(f, ctypes.c_void_p) for f in self._fns])
        self._obj = ctypes.c_void_p(ctypes.addressof(self._vtbl))
        self.ptr = ctypes.addressof(self._obj)


def processes():
    """[(pid, parent_pid, exe)] via a toolhelp snapshot."""
    snap = kernel32.CreateToolhelp32Snapshot(0x2, 0)
    out = []
    e = PROCESSENTRY32W()
    e.dwSize = ctypes.sizeof(e)
    ok = kernel32.Process32FirstW(snap, ctypes.byref(e))
    while ok:
        out.append((e.th32ProcessID, e.th32ParentProcessID, e.szExeFile))
        ok = kernel32.Process32NextW(snap, ctypes.byref(e))
    kernel32.CloseHandle(snap)
    return out


def app_roots(names):
    """Top-level processes of the given executables (a process whose parent is another of the same exe is a
    child: it is covered by INCLUDE_TARGET_PROCESS_TREE)."""
    want = {n.strip().lower() for n in names if n.strip()}
    procs = processes()
    exe = {pid: name.lower() for pid, _, name in procs}
    return [(pid, name) for pid, ppid, name in procs if name.lower() in want and exe.get(ppid) != name.lower()]


class _ProcessCapture:
    """IAudioClient in process-loopback mode for one process tree; 16 kHz mono float32 via Windows conversion."""

    def __init__(self, pid, samplerate=16000):
        self.pid, self.sr = pid, samplerate
        params = ACTIVATION_PARAMS(1, LOOPBACK_PARAMS(pid, 0))      # PROCESS_LOOPBACK, INCLUDE_TARGET_PROCESS_TREE
        self._params = params
        pv = PROPVARIANT_BLOB(65, 0, 0, 0, ctypes.sizeof(params), 0, ctypes.addressof(params))
        h = _Handler()
        op = ctypes.c_void_p()
        _check(mmdevapi.ActivateAudioInterfaceAsync(ctypes.c_wchar_p("VAD\\Process_Loopback"),
                                                    ctypes.byref(IID_IAudioClient), ctypes.byref(pv),
                                                    ctypes.c_void_p(h.ptr), ctypes.byref(op)), "activate")
        if not h.event.wait(5):
            raise OSError("activation timed out")
        hr, unk = HRESULT(), ctypes.c_void_p()
        _check(_vcall(h.op or op, 3, HRESULT, ctypes.byref(hr), ctypes.byref(unk),
                      argtypes=(ctypes.POINTER(HRESULT), ctypes.POINTER(ctypes.c_void_p))), "GetActivateResult")
        _check(hr.value, "process loopback activation")
        self.client = unk
        fmt = WAVEFORMATEX(3, 1, samplerate, samplerate * 4, 4, 32, 0)   # IEEE float, mono
        flags = 0x00020000 | 0x80000000 | 0x08000000                   # LOOPBACK | AUTOCONVERTPCM | SRC_DEFAULT_QUALITY
        _check(_vcall(self.client, 3, HRESULT, 0, flags, ctypes.c_longlong(2_000_000), ctypes.c_longlong(0),
                      ctypes.byref(fmt), None,
                      argtypes=(ctypes.c_int, wt.DWORD, ctypes.c_longlong, ctypes.c_longlong,
                                ctypes.POINTER(WAVEFORMATEX), ctypes.c_void_p)), "Initialize")
        cap = ctypes.c_void_p()
        _check(_vcall(self.client, 14, HRESULT, ctypes.byref(IID_IAudioCaptureClient), ctypes.byref(cap),
                      argtypes=(ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p))), "GetService")
        self.capture = cap
        _check(_vcall(self.client, 10, HRESULT), "Start")
        self.fifo = np.zeros(0, np.float32)

    def pull(self):
        """Move everything Windows has captured for this process into the FIFO."""
        while True:
            n = wt.UINT()
            _check(_vcall(self.capture, 5, HRESULT, ctypes.byref(n), argtypes=(ctypes.POINTER(wt.UINT),)),
                   "GetNextPacketSize")
            if n.value == 0:
                return
            data, frames, flags = ctypes.c_void_p(), wt.UINT(), wt.DWORD()
            _check(_vcall(self.capture, 3, HRESULT, ctypes.byref(data), ctypes.byref(frames), ctypes.byref(flags),
                          None, None,
                          argtypes=(ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wt.UINT),
                                    ctypes.POINTER(wt.DWORD), ctypes.c_void_p, ctypes.c_void_p)), "GetBuffer")
            k = frames.value
            if flags.value & 0x2 or not data.value:       # AUDCLNT_BUFFERFLAGS_SILENT
                chunk = np.zeros(k, np.float32)
            else:
                chunk = np.ctypeslib.as_array(ctypes.cast(data, ctypes.POINTER(ctypes.c_float)), (k,)).copy()
            _vcall(self.capture, 4, HRESULT, k, argtypes=(wt.UINT,))
            self.fifo = np.concatenate([self.fifo, chunk])[-self.sr * 5:]

    def close(self):
        try:
            _vcall(self.client, 11, HRESULT)
            _vcall(self.capture, 2, ctypes.c_ulong)
            _vcall(self.client, 2, ctypes.c_ulong)
        except Exception:
            pass


class _Recorder:
    """soundcard-style recorder: record(numframes) -> float32 [n, 1]; mixes all captured apps in real time."""

    def __init__(self, apps, samplerate, blocksize):
        self.apps, self.sr, self.block = apps, samplerate, blocksize
        self.caps, self.failed = {}, {}
        self.t0, self.emitted, self.last_scan = None, 0, 0.0

    def __enter__(self):
        ole32.CoInitializeEx(None, 0)                    # COINIT_MULTITHREADED on the capture thread
        self._scan()
        self.t0 = time.perf_counter()
        return self

    def _scan(self):
        self.last_scan = time.perf_counter()
        for pid, name in app_roots(self.apps):
            if pid in self.caps or pid in self.failed:
                continue
            try:
                self.caps[pid] = _ProcessCapture(pid, self.sr)
            except Exception as e:
                self.failed[pid] = f"{name}: {e}"
        for pid in list(self.caps):                      # app closed
            if pid not in {p for p, _ in app_roots(self.apps)}:
                self.caps.pop(pid).close()

    def record(self, numframes):
        while (time.perf_counter() - self.t0) * self.sr < self.emitted + numframes:   # real-time pacing
            time.sleep(0.005)
        if time.perf_counter() - self.last_scan > 5:
            self._scan()
        out = np.zeros(numframes, np.float32)
        for c in list(self.caps.values()):
            try:
                c.pull()
            except Exception:
                continue
            k = min(numframes, len(c.fifo))
            out[:k] += c.fifo[:k]
            c.fifo = c.fifo[k:]
        self.emitted += numframes
        return out[:, None]

    def __exit__(self, *a):
        for c in self.caps.values():
            c.close()
        self.caps = {}


class AppsLoopback:
    """Device object for audio_capture.SourceStream: only the sound of the listed applications."""

    def __init__(self, apps=None):
        import config
        names = apps or config.DEFAULTS["meeting_apps"]
        self.apps = [a.strip() for a in names.split(",")] if isinstance(names, str) else list(names)

    def recorder(self, samplerate=16000, channels=1, blocksize=512):
        return _Recorder(self.apps, samplerate, blocksize)
