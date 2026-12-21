"""End-to-end integration tests for dataset tar cleaning, experiment resume, and HTML reporting."""

from __future__ import annotations

import io
import json
import sqlite3
import tarfile
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import yaml

from scripts.prepare_dataset import prepare_from_tar_archives, write_manifest
from src import report, run_experiment
from src.asr_adapters.base import ASRAdapter, Transcription
from src.degrade import save_wav_mono


class _FakeAdapter(ASRAdapter):
    def __init__(self, model_name: str = "fake-asr") -> None:
        self.model_name = model_name
        self.calls = 0

    def transcribe(self, audio_path: str, lang: str = "zh") -> Transcription:
        self.validate_lang(lang)
        self.calls += 1
        if "silence" in audio_path:
            return Transcription(
                text="",
                requested_lang=lang,
                detected_lang="zh",
                latency_ms=12.3,
                model_name=self.model_name,
                decode_params={"temperature": 0, "beam_size": 5},
            )
        if "noise_only" in audio_path:
            return Transcription(
                text="謝謝觀看",
                requested_lang=lang,
                detected_lang="zh",
                latency_ms=15.0,
                model_name=self.model_name,
                decode_params={"temperature": 0, "beam_size": 5},
            )
        return Transcription(
            text="今天台北天氣不錯",
            requested_lang=lang,
            detected_lang="zh",
            latency_ms=20.0,
            model_name=self.model_name,
            decode_params={"temperature": 0, "beam_size": 5},
        )


def _add_tar_bytes(tf: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(data)
    tf.addfile(info, io.BytesIO(data))


def test_prepare_from_tar_filters_zh_cn(tmp_path: Path) -> None:
    tar_path = tmp_path / "test-000000.tar"
    wav_tmp = tmp_path / "seed.wav"
    sr = 16000
    tone = 0.2 * np.sin(2 * np.pi * 220.0 * (np.arange(sr // 2) / sr)).astype(np.float32)
    save_wav_mono(wav_tmp, tone, sr=sr)
    wav_bytes = wav_tmp.read_bytes()

    with tarfile.open(tar_path, "w") as tf:
        _add_tar_bytes(tf, "sample_001.wav", wav_bytes)
        _add_tar_bytes(
            tf,
            "sample_001.json",
            json.dumps(
                {
                    "client_id": "spk_tw",
                    "sentence": "今天台北天氣不錯",
                    "age": "twenties",
                    "gender": "female_feminine",
                    "locale": "zh-TW",
                    "source_record": "Common Voice/zh-TW/clips/1.mp3",
                }
            ).encode("utf-8"),
        )
        _add_tar_bytes(tf, "sample_002.wav", wav_bytes)
        _add_tar_bytes(
            tf,
            "sample_002.json",
            json.dumps(
                {
                    "client_id": "spk_cn",
                    "sentence": "简体噪声样本",
                    "locale": "zh-cn",
                    "source_record": "Common Voice/zh-cn/clips/2.mp3",
                }
            ).encode("utf-8"),
        )
        _add_tar_bytes(tf, "sample_003.wav", wav_bytes)
        _add_tar_bytes(
            tf,
            "sample_003.json",
            json.dumps(
                {
                    "client_id": "spk_cn_src",
                    "sentence": "空語系但來源為簡中",
                    "locale": "",
                    "source_record": "Common Voice/zh-cn/clips/3.mp3",
                }
            ).encode("utf-8"),
        )

    clean_dir = tmp_path / "clean_wav"
    manifest_path = tmp_path / "manifest.csv"
    rows = prepare_from_tar_archives(
        tar_files=[tar_path],
        clean_dir=clean_dir,
        subset_name="zhtw",
        lang="zh",
        exclude_locales=["zh-cn"],
        target_sr=16000,
        project_root=tmp_path,
    )
    assert len(rows) == 1
    assert rows[0]["locale"] == "zh-TW"
    assert rows[0]["sentence_type"] == "人名地名"

    write_manifest(rows, manifest_path, ["zh-cn"])
    df = pd.read_csv(manifest_path)
    assert len(df) == 1
    assert df.iloc[0]["sample_id"] == "ZHTW_0001"


def test_end_to_end_experiment_resume_and_report(tmp_path: Path, monkeypatch) -> None:
    sr = 16000
    tone = 0.2 * np.sin(2 * np.pi * 330.0 * (np.arange(sr) / sr)).astype(np.float32)
    wav1 = tmp_path / "s1.wav"
    wav2 = tmp_path / "s2.wav"
    save_wav_mono(wav1, tone, sr=sr)
    save_wav_mono(wav2, tone, sr=sr)

    manifest_path = tmp_path / "manifest.csv"
    pd.DataFrame(
        [
            {
                "sample_id": "S_0001",
                "audio_path": str(wav1),
                "ref_text": "今天台北天氣不錯",
                "ref_pinyin_variants": "",
                "client_id": "spk_a",
                "age": "twenties",
                "gender": "female_feminine",
                "locale": "zh-TW",
                "sentence_type": "人名地名",
                "lang": "zh",
            },
            {
                "sample_id": "S_0002",
                "audio_path": str(wav2),
                "ref_text": "明天開會",
                "ref_pinyin_variants": "",
                "client_id": "spk_b",
                "age": "thirties",
                "gender": "male_masculine",
                "locale": "zh-TW",
                "sentence_type": "短詞",
                "lang": "zh",
            },
        ]
    ).to_csv(manifest_path, index=False, encoding="utf-8")

    cfg: Dict = {
        "random_seed": 42,
        "dataset": {"target_sample_rate": 16000, "manifest_path": str(manifest_path)},
        "degradations": {
            "output_dir": str(tmp_path / "audio"),
            "noise": {"enabled": True, "noise_dir": str(tmp_path / "no_noise"), "snr_db": [20, 0]},
            "reverb": {"enabled": True, "rir_dir": str(tmp_path / "no_rir"), "rt60_sec": [0.2, 0.8]},
            "speed": {"enabled": True, "rates": [1.0, 1.6]},
            "codec": {"enabled": True, "target_sample_rate": 8000, "bitrates_kbps": [16], "secondary_compression_note": True},
            "gain": {"enabled": True, "gain_db": [0, 15]},
            "control": {"enabled": True, "types": ["silence", "noise_only"], "duration_sec": 1.0},
            "two_factor": {"enabled": True, "factor_x": "noise", "factor_y": "speed"},
        },
        "decode_params": {"temperature": 0, "beam_size": 5},
        "models": {"whisper_local": {"enabled": True}},
        "scoring": {
            "breaking_point_cer_threshold": 0.20,
            "bootstrap_iterations": 50,
            "confidence_level": 0.95,
            "cluster_column": "client_id",
            "normalize": {"convert_s2t": True, "full_to_half": True, "remove_punctuation": True, "chinese_num_to_arabic": True},
            "hokkien": {"enabled": False, "short_utterance_max_syllables": 2},
        },
        "outputs": {
            "db_path": str(tmp_path / "results.db"),
            "csv_path": str(tmp_path / "results.csv"),
            "report_path": str(tmp_path / "report.html"),
            "template_path": "templates/report_template.html",
        },
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")

    fake_adapter = _FakeAdapter("fake-whisper-small")
    monkeypatch.setattr(run_experiment, "build_adapters", lambda _cfg: [fake_adapter])

    # Run first sample only
    run_experiment.run(str(cfg_path), limit=1)
    first_calls = fake_adapter.calls
    assert first_calls == 16  # 1 clean + 2 noise + 2 reverb + 2 speed + 1 codec + 2 gain + 2 control + 4 two_factor

    # Run all 2 samples: first sample's 16 tasks must be skipped via resume
    run_experiment.run(str(cfg_path))
    assert fake_adapter.calls == 32

    # Inject a failed row and confirm get_completed_exp_ids marks it for retry
    with sqlite3.connect(cfg["outputs"]["db_path"]) as conn:
        conn.execute("UPDATE experiment_results SET error = 'transient' WHERE sample_id = 'S_0001' AND condition_type = 'clean'")
        conn.commit()
        completed = run_experiment.get_completed_exp_ids(conn)
        assert len(completed) == 31

    run_experiment.run(str(cfg_path))
    assert fake_adapter.calls == 33

    csv_df = pd.read_csv(cfg["outputs"]["csv_path"])
    assert len(csv_df) == 32
    for required_col in ("exp_id", "sample_id", "condition_type", "intensity", "model_name", "cer", "ser_tone", "latency_ms"):
        assert required_col in csv_df.columns

    out_html = report.generate_report(str(cfg_path))
    html_text = out_html.read_text(encoding="utf-8")
    assert "fake-whisper-small" in html_text
    assert "二次壓縮" in html_text
    assert "plotly-graph-div" in html_text
    assert "純噪音幻覺" in html_text
