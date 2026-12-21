"""Batch experiment scheduler with SQLite/CSV persistence and resume-on-restart."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from src.asr_adapters import ASRAdapter, TaiwanTonguesCEAdapter, WhisperLocalAdapter
from src.degrade import degrade_audio, load_wav_mono, save_wav_mono
from src.scoring import score_hokkien_utterance, score_mandarin_utterance

RESULTS_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS experiment_results (
    exp_id TEXT PRIMARY KEY,
    sample_id TEXT NOT NULL,
    client_id TEXT,
    age TEXT,
    gender TEXT,
    sentence_type TEXT,
    condition_type TEXT NOT NULL,
    intensity TEXT NOT NULL,
    model_name TEXT NOT NULL,
    requested_lang TEXT NOT NULL,
    detected_lang TEXT,
    decode_params TEXT NOT NULL,
    ref_text TEXT,
    hyp_text TEXT,
    ref_norm TEXT,
    hyp_norm TEXT,
    cer REAL,
    sub_cnt INTEGER,
    del_cnt INTEGER,
    ins_cnt INTEGER,
    homophone_err INTEGER,
    hallucination_flag INTEGER,
    ser_tone REAL,
    ser_base REAL,
    pure_tone_err INTEGER,
    matched_variant_id INTEGER,
    has_pinyin_output INTEGER,
    han_cer REAL,
    latency_ms REAL,
    error TEXT
);
"""


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def build_exp_id(
    sample_id: str,
    condition_type: str,
    intensity: str,
    model_name: str,
    requested_lang: str,
    decode_params: Dict[str, Any],
) -> str:
    """Create a deterministic unique experiment key for resume matching."""
    payload = json.dumps(
        {
            "sample_id": sample_id,
            "condition_type": condition_type,
            "intensity": str(intensity),
            "model_name": model_name,
            "requested_lang": requested_lang,
            "decode_params": decode_params,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def build_adapters(cfg: Dict[str, Any]) -> List[ASRAdapter]:
    """Instantiate enabled ASR adapters from config.yaml."""
    decode_params = cfg.get("decode_params", {"temperature": 0, "beam_size": 5})
    models_cfg = cfg.get("models", {})
    adapters: List[ASRAdapter] = []

    whisper_cfg = models_cfg.get("whisper_local", {})
    if whisper_cfg.get("enabled", False):
        adapters.append(
            WhisperLocalAdapter(
                model_size_or_path=whisper_cfg.get("model_size_or_path", "small"),
                model_name=whisper_cfg.get("model_name", "whisper-small"),
                device=whisper_cfg.get("device", "auto"),
                compute_type=whisper_cfg.get("compute_type", "float16"),
                cpu_compute_type=whisper_cfg.get("cpu_compute_type", "int8"),
                decode_params=decode_params,
            )
        )

    ttce_cfg = models_cfg.get("taiwan_tongues_ce", {})
    if ttce_cfg.get("enabled", False):
        adapters.append(
            TaiwanTonguesCEAdapter(
                model_path=ttce_cfg.get("model_path", "models/taiwan-tongues-asr-ce"),
                model_name=ttce_cfg.get("model_name", "taiwan-tongues-asr-ce"),
                device=ttce_cfg.get("device", "auto"),
                compute_type=ttce_cfg.get("compute_type", "float16"),
                cpu_compute_type=ttce_cfg.get("cpu_compute_type", "int8"),
                decode_params=decode_params,
            )
        )

    return adapters


def _get_factor_levels(deg_cfg: Dict[str, Any], factor: str) -> List[str]:
    key_map = {
        "noise": "snr_db",
        "reverb": "rt60_sec",
        "speed": "rates",
        "codec": "bitrates_kbps",
        "gain": "gain_db",
    }
    values = deg_cfg.get(factor, {}).get(key_map.get(factor, ""), [])
    return [str(v) for v in values]


def enumerate_conditions(cfg: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Expand enabled single-factor, two-factor, and control conditions."""
    conditions: List[Tuple[str, str]] = [("clean", "0")]
    deg_cfg = cfg.get("degradations", {})

    for factor in ("noise", "reverb", "speed", "codec", "gain"):
        if deg_cfg.get(factor, {}).get("enabled", False):
            for level in _get_factor_levels(deg_cfg, factor):
                conditions.append((factor, level))

    if deg_cfg.get("control", {}).get("enabled", False):
        for ctype in deg_cfg["control"].get("types", ["silence", "noise_only"]):
            conditions.append(("control", str(ctype)))

    tf_cfg = deg_cfg.get("two_factor", {})
    if tf_cfg.get("enabled", False):
        fx = tf_cfg.get("factor_x", "noise")
        fy = tf_cfg.get("factor_y", "speed")
        for vx in _get_factor_levels(deg_cfg, fx):
            for vy in _get_factor_levels(deg_cfg, fy):
                conditions.append(("two_factor", f"{fx}={vx},{fy}={vy}"))

    return conditions


def init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(RESULTS_SCHEMA_SQL)
    conn.commit()
    return conn


def get_completed_exp_ids(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute(
        "SELECT exp_id FROM experiment_results WHERE error IS NULL OR error = ''"
    ).fetchall()
    return {row[0] for row in rows}


def export_db_to_csv(conn: sqlite3.Connection, csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_sql_query("SELECT * FROM experiment_results", conn)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")


def _synthesize_degraded_audio(
    base_audio: np.ndarray,
    target_sr: int,
    cond_type: str,
    intensity: str,
    cfg: Dict[str, Any],
    rng: np.random.Generator,
) -> np.ndarray:
    if cond_type == "two_factor":
        out = base_audio.astype(np.float32)
        for part in intensity.split(","):
            factor, val = part.split("=", 1)
            out = degrade_audio(out, target_sr, factor.strip(), val.strip(), cfg, rng=rng)
        return out
    return degrade_audio(base_audio, target_sr, cond_type, intensity, cfg, rng=rng)


def run(config_path: str, manifest_override: Optional[str] = None, limit: Optional[int] = None) -> None:
    cfg = load_config(config_path)
    ds_cfg = cfg.get("dataset", {})
    out_cfg = cfg.get("outputs", {})
    deg_cfg = cfg.get("degradations", {})
    scoring_cfg = cfg.get("scoring", {})

    manifest_path = Path(manifest_override or ds_cfg.get("manifest_path", "data/manifest.csv"))
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest_df = pd.read_csv(manifest_path, dtype=str).fillna("")
    if limit is not None:
        manifest_df = manifest_df.head(limit)

    if manifest_df.empty:
        print("Manifest is empty. Nothing to run.")
        return

    adapters = build_adapters(cfg)
    if not adapters:
        print("No ASR adapters enabled in config.yaml.")
        return

    conditions = enumerate_conditions(cfg)
    decode_params = cfg.get("decode_params", {"temperature": 0, "beam_size": 5})
    decode_params_json = json.dumps(decode_params, sort_keys=True, ensure_ascii=False)
    target_sr = int(ds_cfg.get("target_sample_rate", 16000))
    audio_out_dir = Path(deg_cfg.get("output_dir", "outputs/audio"))
    hokkien_enabled = bool(scoring_cfg.get("hokkien", {}).get("enabled", False))
    short_max_syl = int(scoring_cfg.get("hokkien", {}).get("short_utterance_max_syllables", 2))
    seed = int(cfg.get("random_seed", 42))

    conn = init_db(Path(out_cfg.get("db_path", "outputs/results.db")))
    completed_ids = get_completed_exp_ids(conn)

    tasks: List[Tuple[Dict[str, str], str, str, ASRAdapter, str]] = []
    for _, row in manifest_df.iterrows():
        sample = row.to_dict()
        req_lang = sample.get("lang") or "zh"
        for cond_type, intensity in conditions:
            for adapter in adapters:
                exp_id = build_exp_id(
                    sample["sample_id"],
                    cond_type,
                    intensity,
                    adapter.model_name,
                    req_lang,
                    decode_params,
                )
                if exp_id not in completed_ids:
                    tasks.append((sample, cond_type, intensity, adapter, exp_id))

    print(
        f"Total pending tasks: {len(tasks)} (already completed: {len(completed_ids)})."
    )

    try:
        for sample, cond_type, intensity, adapter, exp_id in tqdm(tasks, desc="Running ASR stress-test"):
            sample_id = sample["sample_id"]
            req_lang = sample.get("lang") or "zh"

            if cond_type == "clean":
                eval_audio_path = Path(sample["audio_path"])
            else:
                safe_intensity = intensity.replace(",", "_").replace("=", "-")
                eval_audio_path = audio_out_dir / cond_type / f"{sample_id}__{cond_type}_{safe_intensity}.wav"
                if not eval_audio_path.exists():
                    base_audio = (
                        np.zeros(0, dtype=np.float32)
                        if cond_type == "control"
                        else load_wav_mono(sample["audio_path"], target_sr=target_sr)[0]
                    )
                    rng = np.random.default_rng(
                        seed + abs(hash((sample_id, cond_type, intensity))) % (2**31)
                    )
                    degraded = _synthesize_degraded_audio(
                        base_audio, target_sr, cond_type, intensity, cfg, rng=rng
                    )
                    save_wav_mono(eval_audio_path, degraded, sr=target_sr)

            result = adapter.transcribe(str(eval_audio_path), lang=req_lang)
            m_score = score_mandarin_utterance(
                ref_text="" if cond_type == "control" else sample.get("ref_text", ""),
                hyp_text=result.text,
                condition_type=cond_type,
                norm_cfg=scoring_cfg.get("normalize", {}),
            )

            h_score = {
                "ser_tone": None,
                "ser_base": None,
                "pure_tone_err": None,
                "matched_variant_id": None,
                "has_pinyin_output": None,
                "han_cer": None,
            }
            if hokkien_enabled and req_lang in ("nan", "zh-nan") and cond_type != "control":
                h_score = score_hokkien_utterance(
                    ref_text=sample.get("ref_text", ""),
                    ref_pinyin_variants_json=sample.get("ref_pinyin_variants", ""),
                    hyp_text=result.text,
                    short_max_syllables=short_max_syl,
                )

            conn.execute(
                """
                INSERT OR REPLACE INTO experiment_results (
                    exp_id, sample_id, client_id, age, gender, sentence_type,
                    condition_type, intensity, model_name, requested_lang, detected_lang,
                    decode_params, ref_text, hyp_text, ref_norm, hyp_norm,
                    cer, sub_cnt, del_cnt, ins_cnt, homophone_err, hallucination_flag,
                    ser_tone, ser_base, pure_tone_err, matched_variant_id,
                    has_pinyin_output, han_cer, latency_ms, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exp_id,
                    sample_id,
                    sample.get("client_id", ""),
                    sample.get("age", ""),
                    sample.get("gender", ""),
                    sample.get("sentence_type", ""),
                    cond_type,
                    str(intensity),
                    adapter.model_name,
                    result.requested_lang,
                    result.detected_lang,
                    decode_params_json,
                    sample.get("ref_text", ""),
                    result.text,
                    m_score.ref_norm,
                    m_score.hyp_norm,
                    m_score.cer,
                    m_score.sub_cnt,
                    m_score.del_cnt,
                    m_score.ins_cnt,
                    m_score.homophone_err,
                    m_score.hallucination_flag,
                    h_score["ser_tone"],
                    h_score["ser_base"],
                    h_score["pure_tone_err"],
                    h_score["matched_variant_id"],
                    h_score["has_pinyin_output"],
                    h_score["han_cer"],
                    result.latency_ms,
                    result.error,
                ),
            )
            conn.commit()
    finally:
        export_db_to_csv(conn, Path(out_cfg.get("csv_path", "outputs/results.csv")))
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run resumable ASR stress-test experiments.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--manifest", default=None, help="Optional override path to manifest.csv")
    parser.add_argument("--limit", type=int, default=None, help="Optional max samples from manifest")
    args = parser.parse_args()
    run(args.config, manifest_override=args.manifest, limit=args.limit)


if __name__ == "__main__":
    main()
