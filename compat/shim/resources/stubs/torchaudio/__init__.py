"""TorchAudio compatibility for HTK filterbanks and real spectrograms.

Unimplemented submodules remain import-only for optional text dependencies.
The supported functions use the installed Torch frontend and native FFT.
"""
import importlib.abc
import importlib.machinery
import sys
import types

__version__ = "2.11.0"


def melscale_fbanks(n_freqs, f_min, f_max, n_mels, sample_rate, norm=None, mel_scale="htk"):
    """Triangular HTK mel filters in frequency-by-mel order."""
    import math
    import torch
    if mel_scale != "htk" or norm not in (None, "slaney"):
        raise NotImplementedError("only HTK filters with optional Slaney normalization are supported")
    def mel(hz):
        return 2595.0 * math.log10(1.0 + hz / 700.0)
    frequencies = torch.linspace(0.0, sample_rate // 2, n_freqs)
    points = torch.linspace(mel(f_min), mel(f_max), n_mels + 2)
    hz = 700.0 * (10.0 ** (points / 2595.0) - 1.0)
    gaps = hz[1:] - hz[:-1]
    offsets = hz.unsqueeze(0) - frequencies.unsqueeze(1)
    rising = -offsets[:, :-2] / gaps[:-1]
    falling = offsets[:, 2:] / gaps[1:]
    weights = torch.minimum(rising, falling).clamp(min=0.0)
    if norm == "slaney":
        weights = weights * (2.0 / (hz[2:] - hz[:-2]))
    return weights


def spectrogram(waveform, pad, window, n_fft, hop_length, win_length, power,
                normalized, center=True, pad_mode="reflect", onesided=True):
    """Windowed spectrum of a real waveform, preserving leading batch axes."""
    import torch
    if normalized not in (False, True, "window", "frame_length"):
        raise ValueError("invalid spectrogram normalization")
    if pad:
        waveform = torch.nn.functional.pad(waveform, (pad, pad))
    batch = tuple(waveform.shape[:-1])
    z = torch.stft(waveform.reshape(-1, waveform.shape[-1]), n_fft, hop_length,
                   win_length, window, center=center, pad_mode=pad_mode,
                   normalized=normalized == "frame_length", onesided=onesided,
                   return_complex=True)
    z = z.reshape(batch + tuple(z.shape[-2:]))
    if normalized in (True, "window"):
        z = z / window.square().sum().sqrt()
    return z if power is None else z.abs().pow(power)


def amplitude_to_DB(x, multiplier, amin, db_multiplier, top_db=None):
    """Convert amplitudes to decibels with a per-example dynamic range."""
    import torch
    db = multiplier * (torch.log10(x.clamp(min=amin)) - db_multiplier)
    if top_db is not None:
        axes = tuple(range(max(0, db.ndim - 3), db.ndim))
        peak = torch.amax(db, dim=axes, keepdim=True)
        db = torch.maximum(db, peak - top_db)
    return db


class _AnyModule(types.ModuleType):
    # Every fabricated module is a package, so a deeper name under it reaches
    # this module's `__getattr__` (or `_AnyFinder`) instead of dying with
    # "'torchaudio.functional' is not a package".
    __path__ = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if self.__name__ == "torchaudio.functional" and name in (
                "melscale_fbanks", "spectrogram", "amplitude_to_DB"):
            return globals()[name]
        return type(name, (), {})


class _AnyFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Answer any ``torchaudio.<...>`` import with an empty module."""

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith("torchaudio."):
            return None
        return importlib.machinery.ModuleSpec(fullname, self, is_package=True)

    def create_module(self, spec):
        return _AnyModule(spec.name)

    def exec_module(self, module):
        pass


def __getattr__(name):
    # An already-imported submodule wins over a fresh dummy, so that
    # ``from torchaudio import functional`` and ``from torchaudio.functional
    # import x`` hand back the same module instead of one object per access.
    existing = sys.modules.get("%s.%s" % (__name__, name))
    if existing is not None:
        return existing
    m = _AnyModule(f"{__name__}.{name}")
    sys.modules[m.__name__] = m
    return m


if not any(isinstance(finder, _AnyFinder) for finder in sys.meta_path):
    sys.meta_path.append(_AnyFinder())
