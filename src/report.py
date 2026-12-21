"""Breaking-point detection and interactive HTML diagnostic report generator."""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import yaml
from jinja2 import Environment, FileSystemLoader, select_autoescape

from src.scoring import cluster_bootstrap_ci, detect_breaking_point

_MODEL_PALETTE = [
    ("#2563eb", "rgba(37, 99, 235, 0.16)"),
    ("#ea580c", "rgba(234, 88, 12, 0.16)"),
    ("#059669", "rgba(5, 150, 105, 0.16)"),
    ("#7c3aed", "rgba(124, 58, 237, 0.16)"),
]


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_results(cfg: Dict[str, Any]) -> pd.DataFrame:
    out_cfg = cfg.get("outputs", {})
    csv_path = Path(out_cfg.get("csv_path", "outputs/results.csv"))
    db_path = Path(out_cfg.get("db_path", "outputs/results.db"))

    if csv_path.exists():
        return pd.read_csv(csv_path)
    if db_path.exists():
        with sqlite3.connect(str(db_path)) as conn:
            return pd.read_sql_query("SELECT * FROM experiment_results", conn)
    raise FileNotFoundError("No experiment results found (neither results.csv nor results.db).")


def _build_ci_line_chart(
    df: pd.DataFrame,
    condition_type: str,
    title: str,
    xaxis_title: str,
    n_boot: int,
    conf: float,
    seed: int,
) -> str:
    sub = df[df["condition_type"] == condition_type].copy()
    if sub.empty:
        return f"<p class='empty-note'>尚無 {condition_type} 實驗數據。</p>"

    sub["intensity_num"] = pd.to_numeric(sub["intensity"], errors="coerce")
    fig = go.Figure()

    for idx, (model_name, m_df) in enumerate(sub.groupby("model_name")):
        line_color, fill_color = _MODEL_PALETTE[idx % len(_MODEL_PALETTE)]
        rows: List[Dict[str, Any]] = []
        for intensity_val, i_df in m_df.groupby("intensity_num"):
            stats = cluster_bootstrap_ci(
                i_df,
                metric_col="cer",
                cluster_col="client_id",
                n_boot=n_boot,
                confidence_level=conf,
                random_seed=seed,
            )
            stats["intensity"] = intensity_val
            rows.append(stats)

        rows.sort(key=lambda r: r["intensity"], reverse=(condition_type == "noise"))
        xs = [r["intensity"] for r in rows]
        ys = [r["mean"] * 100.0 for r in rows]
        lows = [r["ci_low"] * 100.0 for r in rows]
        highs = [r["ci_high"] * 100.0 for r in rows]

        fig.add_trace(
            go.Scatter(
                x=xs + xs[::-1],
                y=highs + lows[::-1],
                fill="toself",
                fillcolor=fill_color,
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                showlegend=False,
                name=f"{model_name} 95% CI",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                line=dict(color=line_color, width=2.5),
                name=str(model_name),
            )
        )

    fig.add_hline(y=20.0, line_dash="dash", line_color="#dc2626", annotation_text="20% 崩壞門檻")
    fig.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title="CER (%)",
        template="plotly_white",
        height=380,
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def _build_sentence_type_heatmap(df: pd.DataFrame) -> str:
    sub = df[(df["condition_type"] != "control") & (df["sentence_type"].fillna("") != "")]
    if sub.empty:
        return "<p class='empty-note'>尚未標註 sentence_type 欄位，略過劣化條件 × 句型類別熱度圖。</p>"

    pivot = (
        sub.pivot_table(
            index="condition_type",
            columns="sentence_type",
            values="cer",
            aggfunc="mean",
        )
        * 100.0
    )
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=list(pivot.columns),
            y=list(pivot.index),
            colorscale="YlOrRd",
            colorbar=dict(title="CER (%)"),
        )
    )
    fig.update_layout(
        title="圖 4：劣化條件 × 句型類別平均 CER (%) 熱度圖",
        template="plotly_white",
        height=380,
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def _build_two_factor_heatmap(df: pd.DataFrame) -> str:
    sub = df[df["condition_type"] == "two_factor"].copy()
    if sub.empty:
        return ""

    parsed = sub["intensity"].astype(str).str.split(",", n=1, expand=True)
    if parsed.shape[1] != 2:
        return ""
    sub["fx"] = parsed[0]
    sub["fy"] = parsed[1]

    blocks: List[str] = []
    for model_name, m_df in sub.groupby("model_name"):
        pivot = m_df.pivot_table(index="fy", columns="fx", values="cer", aggfunc="mean") * 100.0
        sorted_cols = sorted(
            pivot.columns,
            key=lambda s: float(str(s).split("=", 1)[1]) if "=" in str(s) else 0.0,
            reverse=True,
        )
        sorted_rows = sorted(
            pivot.index,
            key=lambda s: float(str(s).split("=", 1)[1]) if "=" in str(s) else 0.0,
        )
        pivot = pivot.reindex(index=sorted_rows, columns=sorted_cols)
        fig = go.Figure(
            data=go.Heatmap(
                z=pivot.values,
                x=list(pivot.columns),
                y=list(pivot.index),
                colorscale="YlOrRd",
                colorbar=dict(title="CER (%)"),
            )
        )
        fig.update_layout(
            title=f"雙因子交叉劣化熱度圖 — {model_name}",
            template="plotly_white",
            height=380,
        )
        blocks.append(fig.to_html(full_html=False, include_plotlyjs=False))
    return "\n".join(blocks)


def _build_demographic_bar_charts(df: pd.DataFrame) -> str:
    sub = df[df["condition_type"] != "control"].copy()
    if sub.empty:
        return "<p class='empty-note'>尚無說話者／年齡／性別分組數據。</p>"

    html_parts: List[str] = []
    for col, label in (("age", "年齡區間 (age)"), ("gender", "性別 (gender)"), ("client_id", "說話者 (client_id)")):
        if col not in sub.columns:
            continue
        valid = sub[sub[col].fillna("").astype(str).ne("")]
        if valid.empty:
            continue

        agg = (
            valid.groupby(col, dropna=False)
            .agg(
                mean_cer=("cer", "mean"),
                n_samples=("sample_id", "count"),
                n_clusters=("client_id", "nunique"),
            )
            .reset_index()
            .sort_values("mean_cer", ascending=False)
        )
        if col == "client_id" and len(agg) > 20:
            agg = agg.head(20)

        agg["bar_label"] = agg.apply(
            lambda r: f"{str(r[col])[:12]} (n={int(r['n_samples'])}, k={int(r['n_clusters'])})",
            axis=1,
        )
        fig = go.Figure(
            data=go.Bar(x=agg["bar_label"], y=agg["mean_cer"] * 100.0, marker_color="#2563eb")
        )
        fig.update_layout(
            title=f"圖 5：依 {label} 分組平均 CER (%)（含樣本數 n 與群集數 k）",
            yaxis_title="CER (%)",
            template="plotly_white",
            height=360,
        )
        html_parts.append(fig.to_html(full_html=False, include_plotlyjs=False))

    return "\n".join(html_parts) if html_parts else "<p class='empty-note'>尚無說話者／年齡／性別分組數據。</p>"


def _build_hokkien_chart(df: pd.DataFrame, short_max_syllables: int = 2) -> str:
    if "ser_tone" not in df.columns:
        return ""
    sub = df[df["ser_tone"].notna()].copy()
    if sub.empty:
        return ""

    # Estimate syllable group from ref_norm length or available metadata
    if "syllable_group" not in sub.columns:
        sub["syllable_group"] = sub["ref_norm"].fillna("").apply(
            lambda s: f"1-{short_max_syllables} 音節短句"
            if len(str(s)) <= short_max_syllables
            else f"{short_max_syllables + 1}+ 音節長句"
        )

    agg = sub.groupby("syllable_group")[["ser_tone", "ser_base"]].mean().reset_index()
    fig = go.Figure(
        data=[
            go.Bar(name="含聲調 SER (ser_tone)", x=agg["syllable_group"], y=agg["ser_tone"] * 100.0),
            go.Bar(name="忽略聲調 SER (ser_base)", x=agg["syllable_group"], y=agg["ser_base"] * 100.0),
        ]
    )
    fig.update_layout(
        barmode="group",
        title="圖 6（台語選填）：ser_tone / ser_base 與音節長度分組比較 (%)",
        yaxis_title="SER (%)",
        template="plotly_white",
        height=360,
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def _classify_error_tag(row: Dict[str, Any]) -> str:
    cond = str(row.get("condition_type", ""))
    intensity = str(row.get("intensity", ""))
    if cond == "control":
        return "純靜音幻覺" if intensity == "silence" else "純噪音幻覺"
    if (row.get("homophone_err") or 0) > 0:
        return "同音字誤判"
    tag_map = {
        "codec": "二次壓縮失真",
        "noise": "背景雜訊失真",
        "speed": "語速變化失真",
        "reverb": "空間混響失真",
        "gain": "音量/削波失真",
        "two_factor": "複合劣化失真",
    }
    return tag_map.get(cond, "一般辨識錯誤")


def generate_report(config_path: str) -> Path:
    cfg = load_config(config_path)
    df = load_results(cfg)
    scoring_cfg = cfg.get("scoring", {})
    out_cfg = cfg.get("outputs", {})

    n_boot = int(scoring_cfg.get("bootstrap_iterations", 1000))
    conf = float(scoring_cfg.get("confidence_level", 0.95))
    seed = int(cfg.get("random_seed", 42))
    threshold = float(scoring_cfg.get("breaking_point_cer_threshold", 0.20))
    short_max_syl = int(scoring_cfg.get("hokkien", {}).get("short_utterance_max_syllables", 2))

    # Breaking points table & control hallucination rate (split silence vs noise_only)
    bp_rows: List[Dict[str, Any]] = []
    for model_name, m_df in df.groupby("model_name"):
        ctrl_df = m_df[m_df["condition_type"] == "control"]
        sil_df = ctrl_df[ctrl_df["intensity"] == "silence"]
        noi_df = ctrl_df[ctrl_df["intensity"] == "noise_only"]
        sil_rate = float(sil_df["hallucination_flag"].mean() * 100.0) if not sil_df.empty else 0.0
        noi_rate = float(noi_df["hallucination_flag"].mean() * 100.0) if not noi_df.empty else 0.0
        halluc_summary = f"靜音 {sil_rate:.1f}% / 純噪音 {noi_rate:.1f}%"
        for cond in ("noise", "speed", "reverb", "codec", "gain"):
            c_df = m_df[m_df["condition_type"] == cond].copy()
            if c_df.empty:
                continue
            c_df["intensity_num"] = pd.to_numeric(c_df["intensity"], errors="coerce")
            summary = [
                {"intensity": inten, "mean": float(grp["cer"].mean())}
                for inten, grp in c_df.groupby("intensity_num")
            ]
            summary.sort(key=lambda r: r["intensity"], reverse=(cond in ("noise", "codec")))
            bp = detect_breaking_point(summary, threshold=threshold, metric_key="mean")
            bp_rows.append(
                {
                    "model_name": model_name,
                    "condition_type": cond,
                    "breaking_point": bp if bp is not None else "未達門檻",
                    "max_cer_pct": round(max(r["mean"] for r in summary) * 100.0, 2),
                    "hallucination_rate_pct": halluc_summary,
                }
            )

    # Top 3 vulnerable conditions
    non_ctrl = df[df["condition_type"].isin(["noise", "speed", "reverb", "codec", "gain"])]
    top_vulnerable = (
        non_ctrl.groupby(["condition_type", "intensity"])["cer"]
        .mean()
        .sort_values(ascending=False)
        .head(3)
        .reset_index()
        .to_dict("records")
        if not non_ctrl.empty
        else []
    )

    # Error examples with error tags
    examples_df = df.sort_values("cer", ascending=False).head(15).astype(object).fillna("")
    examples = examples_df.to_dict("records")
    for ex in examples:
        ex["error_tag"] = _classify_error_tag(ex)

    charts = {
        "noise": _build_ci_line_chart(df, "noise", "圖 1：背景雜訊強度 (SNR dB) vs CER (%)", "SNR (dB)", n_boot, conf, seed),
        "speed": _build_ci_line_chart(df, "speed", "圖 2：語速倍率 (Speed) vs CER (%)", "Speed Multiplier", n_boot, conf, seed),
        "reverb": _build_ci_line_chart(df, "reverb", "圖 3：空間混響時間 (RT60 s) vs CER (%)", "RT60 (sec)", n_boot, conf, seed),
        "heatmap": _build_sentence_type_heatmap(df),
        "two_factor": _build_two_factor_heatmap(df),
        "demographics": _build_demographic_bar_charts(df),
        "hokkien": _build_hokkien_chart(df, short_max_syllables=short_max_syl),
    }

    template_path = Path(out_cfg.get("template_path", "templates/report_template.html"))
    env = Environment(
        loader=FileSystemLoader(str(template_path.parent)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template(template_path.name)
    rendered = template.render(
        total_records=len(df),
        models=sorted(df["model_name"].dropna().unique().tolist()),
        threshold_pct=int(threshold * 100),
        secondary_compression_note=cfg.get("degradations", {})
        .get("codec", {})
        .get("secondary_compression_note", True),
        top_vulnerable=top_vulnerable,
        breaking_points=bp_rows,
        charts=charts,
        examples=examples,
    )

    report_path = Path(out_cfg.get("report_path", "outputs/report.html"))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(rendered, encoding="utf-8")
    print(f"Report written to {report_path}")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate HTML diagnostic report.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    generate_report(args.config)


if __name__ == "__main__":
    main()
