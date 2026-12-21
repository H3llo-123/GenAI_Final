"""Prepare, filter (exclude locale=zh-cn), and decode dataset into 16kHz mono WAV.

Supports both HuggingFace WebDataset .tar archives (e.g. Taiwan-Tongues-ASR-CE-dataset)
and TSV/CSV + audio clip directories.

Usage:
    python scripts/prepare_dataset.py --config config.yaml [--demo] [--limit 20]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import tarfile
import tempfile
import wave
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import yaml

MANIFEST_COLUMNS: List[str] = [
    "sample_id",
    "audio_path",
    "ref_text",
    "ref_pinyin_variants",
    "client_id",
    "age",
    "gender",
    "locale",
    "sentence_type",
    "lang",
]


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def is_excluded_locale(
    locale: Optional[str],
    exclude_locales: Iterable[str],
    source_record: Optional[str] = None,
) -> bool:
    """Return True if the record locale (or source_record) matches an excluded locale (e.g. zh-cn)."""
    excluded = {loc.strip().lower().replace("_", "-") for loc in exclude_locales}
    if locale:
        norm_locale = locale.strip().lower().replace("_", "-")
        if norm_locale in excluded:
            return True
    if source_record:
        norm_src = source_record.strip().lower().replace("_", "-")
        for loc in excluded:
            if f"/{loc}/" in norm_src or norm_src.endswith(f"/{loc}"):
                return True
    return False


def _write_pcm16_mono_wav(dst_path: Path, pcm_bytes: bytes, target_sr: int) -> Path:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dst_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(target_sr)
        wf.writeframes(pcm_bytes)
    return dst_path


def _decode_with_pyav(source: str | io.BytesIO, dst_path: Path, target_sr: int) -> Path:
    import av

    with av.open(source) as container:
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if audio_stream is None:
            raise RuntimeError("No audio stream found in input media.")

        resampler = av.AudioResampler(format="s16", layout="mono", rate=target_sr)
        pcm_chunks: List[bytes] = []
        for frame in container.decode(audio_stream):
            for resampled in resampler.resample(frame):
                pcm_chunks.append(resampled.to_ndarray().astype(np.int16).tobytes())
        for resampled in resampler.resample(None):
            pcm_chunks.append(resampled.to_ndarray().astype(np.int16).tobytes())

    return _write_pcm16_mono_wav(dst_path, b"".join(pcm_chunks), target_sr)


def _decode_with_ffmpeg(src_path: Path, dst_path: Path, target_sr: int) -> Path:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src_path),
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "-sample_fmt",
        "s16",
        str(dst_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return dst_path


def decode_to_16k_mono_wav(
    src_path: Path,
    dst_path: Path,
    target_sr: int = 16000,
) -> Path:
    """Decode an audio file (e.g., .mp3) to 16kHz mono 16-bit PCM WAV."""
    try:
        return _decode_with_pyav(str(src_path), dst_path, target_sr)
    except ImportError:
        return _decode_with_ffmpeg(src_path, dst_path, target_sr)


def decode_bytes_to_16k_mono_wav(
    audio_bytes: bytes,
    dst_path: Path,
    target_sr: int = 16000,
    ext: str = ".mp3",
) -> Path:
    """Decode in-memory audio bytes (e.g., from a .tar archive) to 16kHz mono PCM WAV."""
    try:
        return _decode_with_pyav(io.BytesIO(audio_bytes), dst_path, target_sr)
    except ImportError:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = Path(tmp.name)
        try:
            return _decode_with_ffmpeg(tmp_path, dst_path, target_sr)
        finally:
            tmp_path.unlink(missing_ok=True)


def _read_tabular_metadata(meta_path: Path) -> List[Dict[str, Any]]:
    delimiter = "\t" if meta_path.suffix.lower() == ".tsv" else ","
    with open(meta_path, "r", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh, delimiter=delimiter))


def _normalize_pinyin_variants(raw_value: Any) -> str:
    if raw_value is None or raw_value == "":
        return ""
    if isinstance(raw_value, list):
        return json.dumps(raw_value, ensure_ascii=False)
    text = str(raw_value).strip()
    if text.startswith("["):
        return text
    variants = [v.strip() for v in text.split("|") if v.strip()]
    return json.dumps(variants, ensure_ascii=False) if variants else ""


def _to_relative_posix(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def infer_sentence_type(text: str) -> str:
    """Heuristically tag Mandarin sentence difficulty category when unlabelled."""
    import re

    t = (text or "").strip()
    if not t:
        return ""
    if re.search(r"\d+|[\d零一二兩三四五六七八九十百千萬億]+[年月日點分號元度%％]", t):
        return "數字日期"
    place_or_entity_kw = (
        "台北", "臺北", "新北", "桃園", "新竹", "苗栗", "台中", "臺中", "彰化", "南投",
        "雲林", "嘉義", "台南", "臺南", "高雄", "屏東", "宜蘭", "花蓮", "台東", "臺東",
        "基隆", "澎湖", "金門", "馬祖", "台灣", "臺灣", "車站", "機場", "醫院", "大學",
        "中學", "高中", "國小", "公園", "交流道", "大橋", "大道", "路", "街", "先生", "小姐",
    )
    if any(kw in t for kw in place_or_entity_kw):
        return "人名地名"
    homophone_kw = ("再三", "實施", "確認", "複習", "必須", "必需", "應該", "權利", "權力", "反應", "反映", "形式", "形勢", "已經", "以經")
    if any(kw in t for kw in homophone_kw):
        return "同音字"
    clean_len = len(re.sub(r"[^\w\u4e00-\u9fff]", "", t))
    return "短詞" if clean_len <= 6 else "長句"


def _build_manifest_row(
    sample_id: str,
    dst_wav: Path,
    ref_text: str,
    rec: Dict[str, Any],
    default_locale: str,
    default_lang: str,
    project_root: Path,
    fallback_idx: int,
) -> Dict[str, str]:
    locale = str(rec.get("locale") or "").strip()
    if not locale and "zh-TW" in str(rec.get("source_record") or ""):
        locale = "zh-TW"
    if not locale:
        locale = default_locale

    return {
        "sample_id": sample_id,
        "audio_path": _to_relative_posix(dst_wav, project_root),
        "ref_text": ref_text.strip(),
        "ref_pinyin_variants": _normalize_pinyin_variants(
            rec.get("ref_pinyin_variants") or rec.get("pinyin")
        ),
        "client_id": str(rec.get("client_id") or f"spk_{fallback_idx:04d}").strip(),
        "age": str(rec.get("age") or "").strip(),
        "gender": str(rec.get("gender") or "").strip(),
        "locale": locale,
        "sentence_type": str(rec.get("sentence_type") or infer_sentence_type(ref_text)).strip(),
        "lang": str(rec.get("lang") or default_lang).strip(),
    }


def prepare_from_tar_archives(
    tar_files: List[Path],
    clean_dir: Path,
    subset_name: str,
    lang: str,
    exclude_locales: List[str],
    target_sr: int = 16000,
    project_root: Optional[Path] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, str]]:
    """Extract and decode WebDataset .tar archives (audio + .json + .txt)."""
    root = project_root or Path.cwd()
    prefix = "NAN" if lang == "nan" else "ZHTW"
    rows: List[Dict[str, str]] = []
    excluded_count = 0
    sample_idx = 0

    for tar_path in sorted(tar_files):
        grouped: Dict[str, Dict[str, tarfile.TarInfo]] = defaultdict(dict)
        with tarfile.open(tar_path, "r") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                stem = Path(member.name).stem
                ext = Path(member.name).suffix.lower()
                grouped[stem][ext] = member

            for stem in sorted(grouped.keys()):
                if limit is not None and len(rows) >= limit:
                    break
                parts = grouped[stem]
                audio_ext = next(
                    (ext for ext in (".mp3", ".wav", ".flac", ".ogg", ".m4a") if ext in parts),
                    None,
                )
                if audio_ext is None:
                    continue

                rec: Dict[str, Any] = {}
                if ".json" in parts:
                    raw_json = tf.extractfile(parts[".json"])
                    if raw_json is not None:
                        rec = json.load(raw_json)

                txt_sentence = ""
                if ".txt" in parts:
                    raw_txt = tf.extractfile(parts[".txt"])
                    if raw_txt is not None:
                        txt_sentence = raw_txt.read().decode("utf-8").strip()

                if is_excluded_locale(
                    rec.get("locale"), exclude_locales, rec.get("source_record")
                ):
                    excluded_count += 1
                    continue

                sample_idx += 1
                sample_id = str(rec.get("sample_id") or f"{prefix}_{sample_idx:04d}")
                dst_wav = clean_dir / subset_name / f"{sample_id}.wav"

                audio_fh = tf.extractfile(parts[audio_ext])
                if audio_fh is None:
                    continue
                decode_bytes_to_16k_mono_wav(
                    audio_fh.read(), dst_wav, target_sr=target_sr, ext=audio_ext
                )

                ref_text = str(rec.get("sentence") or rec.get("ref_text") or txt_sentence)
                rows.append(
                    _build_manifest_row(
                        sample_id=sample_id,
                        dst_wav=dst_wav,
                        ref_text=ref_text,
                        rec=rec,
                        default_locale="zh-TW" if lang == "zh" else subset_name,
                        default_lang=lang,
                        project_root=root,
                        fallback_idx=sample_idx,
                    )
                )

    print(
        f"[{subset_name}] Prepared {len(rows)} samples from .tar (excluded {excluded_count} zh-cn/filtered rows)."
    )
    return rows


def prepare_from_directory(
    source_dir: Path,
    clean_dir: Path,
    subset_name: str,
    lang: str,
    exclude_locales: List[str],
    target_sr: int = 16000,
    project_root: Optional[Path] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, str]]:
    """Process WebDataset .tar files or TSV/CSV metadata + clips under source_dir."""
    if not source_dir.exists():
        return []

    tar_files = sorted(source_dir.rglob("*.tar"))
    if tar_files:
        return prepare_from_tar_archives(
            tar_files=tar_files,
            clean_dir=clean_dir,
            subset_name=subset_name,
            lang=lang,
            exclude_locales=exclude_locales,
            target_sr=target_sr,
            project_root=project_root,
            limit=limit,
        )

    meta_files = sorted(source_dir.glob("*.tsv")) + sorted(source_dir.glob("*.csv"))
    if not meta_files:
        return []

    root = project_root or Path.cwd()
    prefix = "NAN" if lang == "nan" else "ZHTW"
    rows: List[Dict[str, str]] = []
    excluded_count = 0

    for meta_file in meta_files:
        records = _read_tabular_metadata(meta_file)
        for idx, rec in enumerate(records, start=1):
            if limit is not None and len(rows) >= limit:
                break
            if is_excluded_locale(rec.get("locale"), exclude_locales, rec.get("source_record")):
                excluded_count += 1
                continue

            rel_audio = str(rec.get("path") or rec.get("audio_path") or "").strip()
            if not rel_audio:
                continue

            src_audio = source_dir / rel_audio
            if not src_audio.exists() and (source_dir / "clips" / rel_audio).exists():
                src_audio = source_dir / "clips" / rel_audio
            if not src_audio.exists():
                continue

            sample_id = str(rec.get("sample_id") or f"{prefix}_{idx:04d}")
            dst_wav = clean_dir / subset_name / f"{sample_id}.wav"
            decode_to_16k_mono_wav(src_audio, dst_wav, target_sr=target_sr)

            ref_text = str(rec.get("sentence") or rec.get("ref_text") or "")
            rows.append(
                _build_manifest_row(
                    sample_id=sample_id,
                    dst_wav=dst_wav,
                    ref_text=ref_text,
                    rec=rec,
                    default_locale=subset_name,
                    default_lang=lang,
                    project_root=root,
                    fallback_idx=idx,
                )
            )

    print(
        f"[{subset_name}] Prepared {len(rows)} samples (excluded {excluded_count} zh-cn/filtered rows)."
    )
    return rows


def write_manifest(
    rows: List[Dict[str, str]],
    manifest_path: Path,
    exclude_locales: List[str],
) -> None:
    """Write standardized manifest.csv after asserting zero excluded locales remain."""
    for row in rows:
        if is_excluded_locale(row.get("locale"), exclude_locales):
            raise AssertionError(
                f"Filtered locale leaked into manifest: {row.get('sample_id')} ({row.get('locale')})"
            )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and clean ASR dataset.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use data/demo directory instead of dataset source_dir",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of samples per subset (for quick smoke tests)",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Optional override output path for manifest CSV",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds_cfg = cfg.get("dataset", {})
    exclude_locales = ds_cfg.get("exclude_locales", ["zh-cn"])
    target_sr = int(ds_cfg.get("target_sample_rate", 16000))
    raw_dir = Path(ds_cfg.get("raw_mp3_dir", "data/raw_mp3"))
    demo_dir = Path(ds_cfg.get("demo_dir", "data/demo"))
    clean_dir = Path(ds_cfg.get("clean_wav_dir", "data/clean_wav"))
    manifest_path = Path(args.manifest or ds_cfg.get("manifest_path", "data/manifest.csv"))

    all_rows: List[Dict[str, str]] = []
    subsets = ds_cfg.get("subsets", {})

    if args.demo:
        all_rows.extend(
            prepare_from_directory(
                source_dir=demo_dir,
                clean_dir=clean_dir,
                subset_name="demo",
                lang="zh",
                exclude_locales=exclude_locales,
                target_sr=target_sr,
                limit=args.limit,
            )
        )
    else:
        for subset_name, subset_cfg in subsets.items():
            if not subset_cfg.get("enabled", False):
                continue
            source_dir = Path(subset_cfg.get("source_dir") or (raw_dir / subset_name))
            all_rows.extend(
                prepare_from_directory(
                    source_dir=source_dir,
                    clean_dir=clean_dir,
                    subset_name=subset_name,
                    lang=subset_cfg.get("lang", "zh"),
                    exclude_locales=exclude_locales,
                    target_sr=target_sr,
                    limit=args.limit,
                )
            )

    write_manifest(all_rows, manifest_path, exclude_locales)
    print(f"Manifest written to {manifest_path} ({len(all_rows)} rows).")


if __name__ == "__main__":
    main()
