"""Unit and integration tests for ASR Stress-Test Lab."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.prepare_dataset import is_excluded_locale, write_manifest
from src.asr_adapters import SUPPORTED_LANGS, ASRAdapter
from src.degrade import degrade_audio, load_wav_mono, save_wav_mono
from src.run_experiment import build_exp_id, get_completed_exp_ids, init_db
from src.scoring import (
    cluster_bootstrap_ci,
    detect_breaking_point,
    normalize_mandarin,
    score_hokkien_utterance,
    score_mandarin_utterance,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("今天是二零二六年十二月十二日。", "今天是2026年12月12日"),
        ("氣溫二十三度！", "氣溫23度"),
        ("匯款一萬兩千五百元", "匯款12500元"),
        ("下午三點四十五分", "下午3點45分"),
        ("ＡＢＣ１２３", "abc123"),
        ("简体中文测试", "簡體中文測試"),
        ("台灣人工智慧實驗室", "台灣人工智慧實驗室"),
        ("百分之十五", "15%"),
        ("九十九元", "99元"),
        ("第一名！", "第1名"),
        ("「台北車站」到『高雄左營』", "台北車站到高雄左營"),
        ("（測試）—標點符號…", "測試標點符號"),
        ("電話零八零零", "電話0800"),
        ("星期五上午九點", "星期5上午9點"),
        ("五百二十赫茲", "520赫茲"),
        ("三個蘋果", "3個蘋果"),
        ("２０２６／１２／１２", "2026/12/12"),
        ("哈囉，世界！", "哈囉世界"),
        ("語音辨識測試。", "語音辨識測試"),
        ("這是一個測試句子", "這是1個測試句子"),
    ],
)
def test_mandarin_normalization_20_cases(raw: str, expected: str) -> None:
    assert normalize_mandarin(raw) == expected


def test_supported_langs_excludes_zh_ja() -> None:
    assert set(SUPPORTED_LANGS) == {"zh", "nan", "zh-nan", "zh-en"}
    assert "zh-ja" not in SUPPORTED_LANGS
    with pytest.raises(ValueError):
        ASRAdapter.validate_lang("zh-ja")


def test_zh_cn_filtering_and_manifest_guard(tmp_path: Path) -> None:
    assert is_excluded_locale("zh-cn", ["zh-cn"])
    assert is_excluded_locale("ZH_CN", ["zh-cn"])
    assert is_excluded_locale("", ["zh-cn"], source_record="Common Voice/zh-cn/clips/a.mp3")
    assert not is_excluded_locale("zh-TW", ["zh-cn"])

    manifest_path = tmp_path / "manifest.csv"
    with pytest.raises(AssertionError):
        write_manifest(
            [
                {
                    "sample_id": "BAD_0001",
                    "audio_path": "data/clean_wav/bad.wav",
                    "ref_text": "測試",
                    "ref_pinyin_variants": "",
                    "client_id": "c1",
                    "age": "",
                    "gender": "",
                    "locale": "zh-cn",
                    "sentence_type": "",
                    "lang": "zh",
                }
            ],
            manifest_path,
            ["zh-cn"],
        )


def test_five_degradations_and_controls(tmp_path: Path) -> None:
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    tone = 0.25 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    cfg = {
        "random_seed": 42,
        "degradations": {
            "noise": {"noise_dir": "data/noise"},
            "reverb": {"rir_dir": "data/rir"},
            "codec": {"target_sample_rate": 8000},
            "control": {"duration_sec": 1.5},
        },
    }

    for cond, inten in (
        ("noise", 5),
        ("reverb", 0.5),
        ("speed", 1.3),
        ("codec", 16),
        ("gain", 15),
    ):
        out = degrade_audio(tone, sr, cond, inten, cfg)
        assert len(out) > 0
        assert float(np.std(out)) > 1e-3
        assert np.max(np.abs(out)) <= 1.0001

    silence = degrade_audio(np.zeros(0, dtype=np.float32), sr, "control", "silence", cfg)
    assert len(silence) == int(1.5 * sr)
    assert float(np.max(np.abs(silence))) == 0.0

    # Regression test for librosa phase_vocoder exact-frame floating point edge (42624 samples @ 0.7x)
    edge_tone = 0.25 * np.sin(2 * np.pi * 440.0 * (np.arange(42624, dtype=np.float32) / sr))
    edge_stretched = degrade_audio(edge_tone, sr, "speed", 0.7, cfg)
    assert len(edge_stretched) > 42624

    noise_only = degrade_audio(np.zeros(0, dtype=np.float32), sr, "control", "noise_only", cfg)
    assert len(noise_only) == int(1.5 * sr)
    assert float(np.max(np.abs(noise_only))) > 0.0

    wav_file = tmp_path / "sample.wav"
    save_wav_mono(wav_file, tone, sr=sr)
    loaded, loaded_sr = load_wav_mono(wav_file, target_sr=sr)
    assert loaded_sr == sr
    assert len(loaded) == len(tone)


def test_scoring_cluster_bootstrap_and_breaking_point() -> None:
    s1 = score_mandarin_utterance("再三確認", "在三確認", "clean")
    assert s1.sub_cnt == 1
    assert s1.homophone_err == 1

    ctrl_halluc = score_mandarin_utterance("", "謝謝大家觀看", "control")
    assert ctrl_halluc.hallucination_flag == 1

    ctrl_clean = score_mandarin_utterance("", "", "control")
    assert ctrl_clean.hallucination_flag == 0

    df = pd.DataFrame(
        {
            "client_id": ["spk1", "spk1", "spk2", "spk2", "spk3", "spk3"],
            "cer": [0.1, 0.12, 0.25, 0.28, 0.15, 0.18],
        }
    )
    ci = cluster_bootstrap_ci(df, n_boot=200, random_seed=42)
    assert ci["n_clusters"] == 3
    assert ci["n_samples"] == 6
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]

    bp = detect_breaking_point(
        [
            {"intensity": 20, "mean": 0.05},
            {"intensity": 10, "mean": 0.14},
            {"intensity": 5, "mean": 0.22},
        ],
        threshold=0.20,
    )
    assert bp == 5


def test_hokkien_multi_variant_scoring() -> None:
    variants = json.dumps(["tai5 pak4", "tai5 bak4"])
    res = score_hokkien_utterance("台北", variants, "tai5 pak8")
    assert res["matched_variant_id"] == 0
    assert res["ser_tone"] == 0.5
    assert res["ser_base"] == 0.0
    assert res["pure_tone_err"] == 1
    assert res["syllable_group"] == "1-2_syllables"


def test_resume_db_exp_id(tmp_path: Path) -> None:
    db_path = tmp_path / "results.db"
    conn = init_db(db_path)
    exp_id = build_exp_id("ZHTW_0001", "noise", "10", "whisper-small", "zh", {"temperature": 0})
    conn.execute(
        """
        INSERT INTO experiment_results (
            exp_id, sample_id, condition_type, intensity, model_name, requested_lang, decode_params
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (exp_id, "ZHTW_0001", "noise", "10", "whisper-small", "zh", "{}"),
    )
    conn.commit()
    completed = get_completed_exp_ids(conn)
    conn.close()
    assert exp_id in completed
