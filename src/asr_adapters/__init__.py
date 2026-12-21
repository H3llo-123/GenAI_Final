"""Unified ASR adapter package."""

from .base import ASRAdapter, SUPPORTED_LANGS, Transcription
from .taiwan_tongues_ce import TaiwanTonguesCEAdapter
from .whisper_local import WhisperLocalAdapter

__all__ = [
    "ASRAdapter",
    "SUPPORTED_LANGS",
    "Transcription",
    "WhisperLocalAdapter",
    "TaiwanTonguesCEAdapter",
]
