"""Fix for the `soundcard` library on newer Windows audio drivers.

soundcard only accepts devices whose WASAPI mix format is WAVEFORMATEXTENSIBLE (tag 0xFFFE). Some
microphones (e.g. Logitech Brio webcams, USB headsets) report a plain IEEE-float WAVEFORMATEX (tag 3,
cbSize 0) instead, and soundcard fails with an empty AssertionError ("Audio source failed: mic:").

This replaces soundcard's _AudioClient.__init__ with the same code, plus support for the plain format.
Import this module once before opening any recorder.
"""
import collections.abc

from soundcard import mediafoundation as mf

WAVE_FORMAT_IEEE_FLOAT = 0x0003
WAVE_FORMAT_EXTENSIBLE = 0xFFFE


def _init(self, ptr, samplerate, channels, blocksize, isloopback, exclusive_mode=False):
    self._ptr = ptr
    if isinstance(channels, int):
        self.channelmap = list(range(channels))
    elif isinstance(channels, collections.abc.Iterable):
        self.channelmap = channels
    else:
        raise TypeError("channels must be iterable or integer")
    if list(range(len(set(self.channelmap)))) != sorted(set(self.channelmap)):
        raise TypeError("Due to limitations of WASAPI, channel maps on Windows must be a combination of `range(0, x)`.")
    if blocksize is None:
        blocksize = self.deviceperiod[0] * samplerate

    pp = mf._ffi.new("WAVEFORMATEXTENSIBLE**")
    mf._com.check_error(self._ptr[0][0].lpVtbl.GetMixFormat(self._ptr[0], pp))
    tag = pp[0][0].Format.wFormatTag
    nch = len(set(self.channelmap))

    if tag == WAVE_FORMAT_EXTENSIBLE:
        fmt = pp[0]                                   # original soundcard path (float32 extensible)
        fmt[0].Format.nChannels = nch
        fmt[0].Format.nSamplesPerSec = int(samplerate)
        fmt[0].Format.nAvgBytesPerSec = int(samplerate) * nch * 4
        fmt[0].Format.nBlockAlign = nch * 4
        fmt[0].Format.wBitsPerSample = 32
        fmt[0].Samples = dict(wValidBitsPerSample=32)
    else:                                             # plain WAVEFORMATEX: ask for float32 the simple way
        fmt = mf._ffi.new("WAVEFORMATEXTENSIBLE*")    # zeroed; only the WAVEFORMATEX part is used (cbSize 0)
        fmt[0].Format.wFormatTag = WAVE_FORMAT_IEEE_FLOAT
        fmt[0].Format.nChannels = nch
        fmt[0].Format.nSamplesPerSec = int(samplerate)
        fmt[0].Format.nAvgBytesPerSec = int(samplerate) * nch * 4
        fmt[0].Format.nBlockAlign = nch * 4
        fmt[0].Format.wBitsPerSample = 32
        fmt[0].Format.cbSize = 0

    sharemode = mf._ole32.AUDCLNT_SHAREMODE_EXCLUSIVE if exclusive_mode else mf._ole32.AUDCLNT_SHAREMODE_SHARED
    #             resample   | autoconvert| better-SRC | nopersist
    streamflags = 0x00100000 | 0x80000000 | 0x08000000 | 0x00080000
    if isloopback:
        streamflags |= 0x00020000
    bufferduration = int(blocksize / samplerate * 10000000)
    hr = self._ptr[0][0].lpVtbl.Initialize(self._ptr[0], sharemode, streamflags, bufferduration, 0, fmt, mf._ffi.NULL)
    mf._ole32.CoTaskMemFree(pp[0])
    mf._com.check_error(hr)
    self.samplerate = samplerate
    self._idle_start_time = None


mf._AudioClient.__init__ = _init
