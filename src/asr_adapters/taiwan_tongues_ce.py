"""Taiwan-Tongues-ASR-CE (pure inference CTranslate2/faster-whisper) adapter."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional

from .base import (
    ASRAdapter,
    Transcription,
    load_audio_for_asr,
    register_windows_cuda_dlls,
    resolve_ct2_device_and_compute_type,
)


def _resolve_ttce_language(lang: str) -> Optional[str]:
    """Map standardized project lang codes to Taiwan-Tongues-ASR-CE language codes."""
    mapping = {
        "zh": "zh",
        "nan": "nan",
        "zh-nan": "zh",
        "zh-en": "zh",
    }
    return mapping.get(lang, "zh")


class TaiwanTonguesCEAdapter(ASRAdapter):
    """Second-stage comparison adapter using Taiwan-Tongues-ASR-CE CTranslate2 weights."""

    def __init__(
        self,
        model_path: str = "models/taiwan-tongues-asr-ce",
        model_name: str = "taiwan-tongues-asr-ce",
        device: str = "auto",
        compute_type: str = "float16",
        cpu_compute_type: str = "int8",
        decode_params: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.model_path = model_path
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.cpu_compute_type = cpu_compute_type
        self.decode_params = dict(decode_params or {"temperature": 0, "beam_size": 5})
        self._model = None

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model

        register_windows_cuda_dlls()
        from faster_whisper import WhisperModel

        device, compute_type = resolve_ct2_device_and_compute_type(
            self.device, self.compute_type, self.cpu_compute_type
        )

        self._model = WhisperModel(
            self.model_path,
            device=device,
            compute_type=compute_type,
        )
        return self._model

    def transcribe(self, audio_path: str, lang: str = "zh") -> Transcription:
        self.validate_lang(lang)
        start_time = time.perf_counter()

        if not os.path.exists(audio_path):
            return Transcription(
                text="",
                requested_lang=lang,
                detected_lang=None,
                latency_ms=0.0,
                error=f"Audio file not found: {audio_path}",
                model_name=self.model_name,
                decode_params=self.decode_params,
            )

        try:
            model = self._get_model()
            target_lang = _resolve_ttce_language(lang)
            transcribe_kwargs = {
                "beam_size": int(self.decode_params.get("beam_size", 5)),
                "temperature": self.decode_params.get("temperature", 0),
                "vad_filter": bool(self.decode_params.get("vad_filter", False)),
            }
            if target_lang is not None:
                transcribe_kwargs["language"] = target_lang

            audio_input = load_audio_for_asr(audio_path, target_sr=16000)
            segments, info = model.transcribe(audio_input, **transcribe_kwargs)
            text = "".join(seg.text for seg in segments).strip()
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            detected_lang = getattr(info, "language", target_lang)

            return Transcription(
                text=text,
                requested_lang=lang,
                detected_lang=detected_lang,
                latency_ms=round(latency_ms, 2),
                error=None,
                model_name=self.model_name,
                decode_params=self.decode_params,
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            return Transcription(
                text="",
                requested_lang=lang,
                detected_lang=None,
                latency_ms=round(latency_ms, 2),
                error=str(exc),
                model_name=self.model_name,
                decode_params=self.decode_params,
            )
