"""Mandarin text normalization, CER/edit scoring, Cluster Bootstrap, and optional Hokkien scoring."""

from __future__ import annotations

import json
import re
import unicodedata
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_PUNCT_PATTERN = re.compile(
    r'(?:(?<!\d)\.(?!\d)|[,"\'。，^¿¡；「」《》:：＄$\[\]〜～·・‧―─–－⋯、＼【】=<>{}_〈〉　）（—『』«»→„…(),`&＆﹁﹂#＃\\!?！;\s])+'
)
_DIGIT_MAP = str.maketrans("零一二兩三四五六七八九", "01223456789")

_S2T_CONVERTER = None


_NUM_PHRASE_RE = re.compile(r"(?:百分之)?[零一二兩三四五六七八九十百千萬億點]+")
_NUM_IDIOM_WHITELIST = {
    "一定", "一般", "一直", "一切", "一起", "一樣", "一再", "一貫", "一生", "一世",
    "一點", "一會", "一下子", "有朝一日", "萬一", "十分", "十分之一", "百般", "千方百計", "一半",
}


def _get_s2t_converter():
    global _S2T_CONVERTER
    if _S2T_CONVERTER is None:
        try:
            import opencc

            _S2T_CONVERTER = opencc.OpenCC("s2t")
        except ImportError:
            _S2T_CONVERTER = False
    return _S2T_CONVERTER if _S2T_CONVERTER is not False else None


def _convert_chinese_numbers(text: str) -> str:
    try:
        import cn2an
    except ImportError:
        return text

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        # Check surrounding context / idiom whitelist to avoid turning '一直'/'十分' into numbers
        start, end = match.span()
        ctx = text[max(0, start - 3) : min(len(text), end + 3)]
        if token in _NUM_IDIOM_WHITELIST or any(w in ctx for w in _NUM_IDIOM_WHITELIST):
            return token
        if start > 0 and text[start - 1] == "之":
            return token
        if token in ("一", "十", "百", "千", "萬", "億", "點") and start > 0 and text[start - 1] not in "0123456789第":
            # Avoid converting standalone '有朝一日' or '一點點' unless preceded by '第' or numeral context
            next_ch = text[end] if end < len(text) else ""
            if next_ch not in "年月日天點分秒時個名歲次元度%％":
                return token
        try:
            # Digit-by-digit strings starting with 零 (e.g., 零八零零 -> 0800) without unit chars
            if token.startswith("零") and not any(u in token for u in "十百千萬億點"):
                return token.translate(_DIGIT_MAP)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                return str(cn2an.transform(token, "cn2an"))
        except Exception:
            return token

    return _NUM_PHRASE_RE.sub(_replace, text)


def normalize_mandarin(
    text: str,
    convert_s2t: bool = True,
    full_to_half: bool = True,
    remove_punctuation: bool = True,
    chinese_num_to_arabic: bool = True,
    filter_fillers: bool = False,
    filler_words: Optional[Sequence[str]] = None,
) -> str:
    """Normalize Mandarin text for fair CER computation."""
    if not text:
        return ""

    out = text.strip()
    if full_to_half:
        out = unicodedata.normalize("NFKC", out)
    if convert_s2t:
        converter = _get_s2t_converter()
        if converter is not None:
            out = converter.convert(out)
        # Unify Taiwan variant 臺 -> 台 to avoid false CER penalties (台北/臺北, 台灣/臺灣)
        out = out.replace("臺", "台")
    if chinese_num_to_arabic:
        out = _convert_chinese_numbers(out)
    if filter_fillers and filler_words:
        for fw in filler_words:
            out = out.replace(fw, "")
    if remove_punctuation:
        out = _PUNCT_PATTERN.sub("", out)
    return out.lower()


def _char_edit_counts(ref: str, hyp: str) -> Tuple[int, int, int]:
    """Compute (sub_cnt, del_cnt, ins_cnt) at character level using DP."""
    n, m = len(ref), len(hyp)
    dp = [[(0, 0, 0, 0) for _ in range(m + 1)] for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                sub = dp[i - 1][j - 1]
                delete = dp[i - 1][j]
                insert = dp[i][j - 1]
                candidates = [
                    (sub[0] + 1, sub[1] + 1, sub[2], sub[3]),
                    (delete[0] + 1, delete[1], delete[2] + 1, delete[3]),
                    (insert[0] + 1, insert[1], insert[2], insert[3] + 1),
                ]
                dp[i][j] = min(candidates, key=lambda item: item[0])

    _, sub_cnt, del_cnt, ins_cnt = dp[n][m]
    return sub_cnt, del_cnt, ins_cnt


def count_homophone_errors(ref_norm: str, hyp_norm: str) -> int:
    """Count character substitutions sharing the same Mandarin pronunciation (when pypinyin is installed)."""
    if not ref_norm or not hyp_norm:
        return 0
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError:
        return 0

    ref_py = lazy_pinyin(ref_norm, style=Style.TONE3)
    hyp_py = lazy_pinyin(hyp_norm, style=Style.TONE3)
    homophone_cnt = 0
    for r_ch, h_ch, r_p, h_p in zip(ref_norm, hyp_norm, ref_py, hyp_py):
        if r_ch != h_ch and r_p == h_p:
            homophone_cnt += 1
    return homophone_cnt


@dataclass
class MandarinScore:
    ref_norm: str
    hyp_norm: str
    cer: float
    sub_cnt: int
    del_cnt: int
    ins_cnt: int
    homophone_err: int
    hallucination_flag: int


def score_mandarin_utterance(
    ref_text: str,
    hyp_text: str,
    condition_type: str,
    norm_cfg: Optional[Dict[str, Any]] = None,
) -> MandarinScore:
    """Score a single Mandarin utterance and flag control-group hallucinations."""
    cfg = norm_cfg or {}
    ref_norm = normalize_mandarin(
        ref_text,
        convert_s2t=bool(cfg.get("convert_s2t", True)),
        full_to_half=bool(cfg.get("full_to_half", True)),
        remove_punctuation=bool(cfg.get("remove_punctuation", True)),
        chinese_num_to_arabic=bool(cfg.get("chinese_num_to_arabic", True)),
        filter_fillers=bool(cfg.get("filter_fillers", False)),
        filler_words=cfg.get("filler_words"),
    )
    hyp_norm = normalize_mandarin(
        hyp_text,
        convert_s2t=bool(cfg.get("convert_s2t", True)),
        full_to_half=bool(cfg.get("full_to_half", True)),
        remove_punctuation=bool(cfg.get("remove_punctuation", True)),
        chinese_num_to_arabic=bool(cfg.get("chinese_num_to_arabic", True)),
        filter_fillers=bool(cfg.get("filter_fillers", False)),
        filler_words=cfg.get("filler_words"),
    )

    if condition_type == "control":
        hallucination_flag = 1 if len(hyp_norm) > 0 else 0
        return MandarinScore(
            ref_norm=ref_norm,
            hyp_norm=hyp_norm,
            cer=float(hallucination_flag),
            sub_cnt=0,
            del_cnt=0,
            ins_cnt=len(hyp_norm),
            homophone_err=0,
            hallucination_flag=hallucination_flag,
        )

    sub_cnt, del_cnt, ins_cnt = _char_edit_counts(ref_norm, hyp_norm)
    denom = max(len(ref_norm), 1)
    cer = (sub_cnt + del_cnt + ins_cnt) / denom
    homophone_err = count_homophone_errors(ref_norm, hyp_norm)

    return MandarinScore(
        ref_norm=ref_norm,
        hyp_norm=hyp_norm,
        cer=round(float(cer), 6),
        sub_cnt=sub_cnt,
        del_cnt=del_cnt,
        ins_cnt=ins_cnt,
        homophone_err=homophone_err,
        hallucination_flag=0,
    )


def _strip_tailo_tone(syllable: str) -> str:
    return re.sub(r"[1-9]$", "", syllable.strip().lower())


def _split_syllables(text: str) -> List[str]:
    return [tok for tok in re.split(r"[\s\-]+", text.strip().lower()) if tok]


def _word_edit_distance(ref_tokens: Sequence[str], hyp_tokens: Sequence[str]) -> int:
    n, m = len(ref_tokens), len(hyp_tokens)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref_tokens[i - 1] == hyp_tokens[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[n][m]


def score_hokkien_utterance(
    ref_text: str,
    ref_pinyin_variants_json: str,
    hyp_text: str,
    short_max_syllables: int = 2,
) -> Dict[str, Any]:
    """Optional Hokkien scoring: multi-variant SER (tone & base) + Hanzi CER."""
    variants: List[str] = []
    if ref_pinyin_variants_json:
        try:
            parsed = json.loads(ref_pinyin_variants_json)
            if isinstance(parsed, list):
                variants = [str(v) for v in parsed if str(v).strip()]
        except Exception:
            variants = [ref_pinyin_variants_json]

    has_pinyin = bool(re.search(r"[a-zA-Z]{2,}[1-9]?", hyp_text or ""))
    hyp_syls = _split_syllables(hyp_text) if has_pinyin else []

    han_sub, han_del, han_ins = _char_edit_counts(
        normalize_mandarin(ref_text, convert_s2t=False),
        normalize_mandarin(hyp_text, convert_s2t=False),
    )
    han_cer = (han_sub + han_del + han_ins) / max(len(ref_text.strip()), 1)

    if not variants:
        return {
            "ser_tone": None,
            "ser_base": None,
            "pure_tone_err": None,
            "matched_variant_id": None,
            "has_pinyin_output": int(has_pinyin),
            "han_cer": round(float(han_cer), 6),
            "syllable_group": "unknown",
        }

    best_idx = 0
    best_ser_tone = float("inf")
    best_ser_base = float("inf")
    best_pure_tone = 0
    best_len = 0

    for idx, variant in enumerate(variants):
        ref_syls = _split_syllables(variant)
        denom = max(len(ref_syls), 1)
        tone_dist = _word_edit_distance(ref_syls, hyp_syls)
        base_dist = _word_edit_distance(
            [_strip_tailo_tone(s) for s in ref_syls],
            [_strip_tailo_tone(s) for s in hyp_syls],
        )
        ser_t = tone_dist / denom
        ser_b = base_dist / denom
        if ser_t < best_ser_tone:
            best_idx = idx
            best_ser_tone = ser_t
            best_ser_base = ser_b
            best_pure_tone = max(0, tone_dist - base_dist)
            best_len = len(ref_syls)

    syl_group = (
        f"1-{short_max_syllables}_syllables"
        if best_len <= short_max_syllables
        else f"{short_max_syllables + 1}+_syllables"
    )
    return {
        "ser_tone": round(float(best_ser_tone), 6),
        "ser_base": round(float(best_ser_base), 6),
        "pure_tone_err": int(best_pure_tone),
        "matched_variant_id": int(best_idx),
        "has_pinyin_output": int(has_pinyin),
        "han_cer": round(float(han_cer), 6),
        "syllable_group": syl_group,
    }


def cluster_bootstrap_ci(
    df: pd.DataFrame,
    metric_col: str = "cer",
    cluster_col: str = "client_id",
    n_boot: int = 1000,
    confidence_level: float = 0.95,
    random_seed: int = 42,
) -> Dict[str, float]:
    """Compute mean and 95% confidence interval by resampling speaker clusters (client_id)."""
    if df.empty or metric_col not in df.columns:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_clusters": 0, "n_samples": 0}

    valid = df.dropna(subset=[metric_col]).copy()
    if valid.empty:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_clusters": 0, "n_samples": 0}

    if cluster_col not in valid.columns:
        valid[cluster_col] = np.arange(len(valid)).astype(str)

    clusters = [grp[metric_col].to_numpy(dtype=float) for _, grp in valid.groupby(cluster_col)]
    n_clusters = len(clusters)
    point_mean = float(valid[metric_col].mean())

    if n_clusters <= 1:
        return {
            "mean": point_mean,
            "ci_low": point_mean,
            "ci_high": point_mean,
            "n_clusters": n_clusters,
            "n_samples": int(len(valid)),
        }

    rng = np.random.default_rng(random_seed)
    boot_means = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sampled_idx = rng.integers(0, n_clusters, size=n_clusters)
        sampled_vals = np.concatenate([clusters[idx] for idx in sampled_idx])
        boot_means[i] = float(np.mean(sampled_vals))

    alpha = (1.0 - confidence_level) / 2.0
    return {
        "mean": point_mean,
        "ci_low": float(np.quantile(boot_means, alpha)),
        "ci_high": float(np.quantile(boot_means, 1.0 - alpha)),
        "n_clusters": n_clusters,
        "n_samples": int(len(valid)),
    }


def detect_breaking_point(
    summary_rows: List[Dict[str, Any]],
    threshold: float = 0.20,
    metric_key: str = "mean",
) -> Optional[Any]:
    """Return the first intensity where error rate exceeds the breaking point threshold."""
    for row in summary_rows:
        if float(row.get(metric_key, 0.0)) >= threshold:
            return row.get("intensity")
    return None
