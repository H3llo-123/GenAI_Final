"""Base ASR adapter interface and Transcription contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

SUPPORTED_LANGS: Tuple[str, ...] = ("zh", "nan", "zh-nan", "zh-en")


@dataclass
class Transcription:
    """Structured ASR transcription output locked by AGENTS.md."""

    text: str
    requested_lang: str
    detected_lang: Optional[str] = None
    latency_ms: float = 0.0
    error: Optional[str] = None
    model_name: str = ""
    decode_params: Dict[str, Any] = field(default_factory=dict)


def register_windows_cuda_dlls() -> None:
    """Add pip-installed NVIDIA cuDNN/cuBLAS bin directories on Windows."""
    import importlib
    import os
    import sys

    if sys.platform != "win32":
        return

    for pkg_name in ("nvidia.cudnn", "nvidia.cublas"):
        try:
            pkg = importlib.import_module(pkg_name)
            pkg_file = getattr(pkg, "__file__", None)
            if pkg_file:
                pkg_dir = os.path.dirname(pkg_file)
            else:
                paths = list(getattr(pkg, "__path__", []) or [])
                pkg_dir = paths[0] if paths else None
            if pkg_dir:
                bin_dir = os.path.join(pkg_dir, "bin")
                if os.path.isdir(bin_dir):
                    os.add_dll_directory(bin_dir)
        except ImportError:
            pass


def _cuda_runtime_loadable() -> bool:
    """Return True if CUDA runtime libraries required by CTranslate2 can load."""
    import ctypes
    import sys

    if sys.platform != "win32":
        return True
    register_windows_cuda_dlls()
    try:
        ctypes.WinDLL("cublas64_12.dll")
        return True
    except OSError:
        return False


def resolve_ct2_device_and_compute_type(
    device: str = "auto",
    compute_type: str = "float16",
    cpu_compute_type: str = "int8",
) -> Tuple[str, str]:
    """Resolve device and compute_type for CTranslate2/faster-whisper models."""
    resolved_device = device
    resolved_compute = compute_type
    if resolved_device == "auto":
        try:
            import ctranslate2

            if ctranslate2.get_cuda_device_count() > 0 and _cuda_runtime_loadable():
                resolved_device = "cuda"
            else:
                resolved_device = "cpu"
                resolved_compute = cpu_compute_type
        except Exception:
            resolved_device = "cpu"
            resolved_compute = cpu_compute_type
    elif resolved_device == "cpu" and resolved_compute == "float16":
        resolved_compute = cpu_compute_type
    return resolved_device, resolved_compute


def load_audio_for_asr(audio_path: str, target_sr: int = 16000) -> np.ndarray:
    """Load audio as 16kHz mono float32 ndarray (avoids PyAV/faster-whisper metadata_errors mismatch)."""
    if audio_path.lower().endswith(".wav"):
        from src.degrade import load_wav_mono

        audio, _ = load_wav_mono(audio_path, target_sr=target_sr)
        return audio

    import librosa

    audio, _ = librosa.load(audio_path, sr=target_sr, mono=True)
    return audio.astype(np.float32)


class ASRAdapter(ABC):
    """Abstract base class for all ASR model adapters."""

    model_name: str = "base"

    @staticmethod
    def validate_lang(lang: str) -> str:
        """Validate requested language code against SUPPORTED_LANGS."""
        if lang not in SUPPORTED_LANGS:
            raise ValueError(
                f"Unsupported lang '{lang}'. Expected one of {SUPPORTED_LANGS}."
            )
        return lang

    @abstractmethod
    def transcribe(self, audio_path: str, lang: str = "zh") -> Transcription:
        """Transcribe an audio file into a structured Transcription object."""
