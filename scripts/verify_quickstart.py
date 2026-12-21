"""10-minute quickstart end-to-end verification script using royalty-free data/demo/.

Usage:
    python scripts/verify_quickstart.py [--config config.yaml] [--limit 5]
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import time
from pathlib import Path

import pandas as pd
import yaml

from scripts.prepare_dataset import prepare_from_directory, write_manifest
from src import report, run_experiment


def verify_quickstart(
    config_path: str = "config.yaml",
    limit: int = 5,
    keep_temp: bool = False,
    output_dir: str | None = None,
) -> None:
    t0 = time.perf_counter()
    base_cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    ds_cfg = base_cfg.get("dataset", {})
    demo_dir = Path(ds_cfg.get("demo_dir", "data/demo"))

    if not demo_dir.exists() or not any(demo_dir.glob("*.tsv")):
        raise FileNotFoundError(f"Royalty-free demo dataset not found under {demo_dir}")

    use_persistent_dir = output_dir is not None
    if use_persistent_dir:
        work_dir = Path(output_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        work_dir = Path(tempfile.mkdtemp(prefix="asr_quickstart_"))
    print(f"[Quickstart] Workspace: {work_dir}")

    try:
        # Step 1: Prepare & clean demo dataset
        clean_dir = work_dir / "clean_wav"
        manifest_path = work_dir / "manifest.csv"
        exclude_locales = ds_cfg.get("exclude_locales", ["zh-cn"])
        rows = prepare_from_directory(
            source_dir=demo_dir,
            clean_dir=clean_dir,
            subset_name="demo",
            lang="zh",
            exclude_locales=exclude_locales,
            target_sr=int(ds_cfg.get("target_sample_rate", 16000)),
            project_root=Path.cwd(),
            limit=limit,
        )
        assert len(rows) > 0, "No demo samples prepared."
        write_manifest(rows, manifest_path, exclude_locales)

        # Step 2: Build isolated single-model quickstart config
        whisper_cfg = dict(base_cfg.get("models", {}).get("whisper_local", {"enabled": True}))
        local_model_dir = Path(str(whisper_cfg.get("model_size_or_path", "small")))
        if not (local_model_dir / "model.bin").exists() and local_model_dir.parts[0] == "models":
            whisper_cfg["model_size_or_path"] = "small"

        quick_cfg = dict(base_cfg)
        quick_cfg["dataset"] = {
            **ds_cfg,
            "manifest_path": str(manifest_path),
        }
        quick_cfg["degradations"] = {
            **base_cfg.get("degradations", {}),
            "output_dir": str(work_dir / "audio"),
            "two_factor": {"enabled": False},
        }
        quick_cfg["models"] = {
            "whisper_local": whisper_cfg,
            "taiwan_tongues_ce": {"enabled": False},
        }
        quick_cfg["scoring"] = {
            **base_cfg.get("scoring", {}),
            "bootstrap_iterations": 200,
        }
        quick_cfg["outputs"] = {
            "db_path": str(work_dir / "results.db"),
            "csv_path": str(work_dir / "results.csv"),
            "report_path": str(work_dir / "report.html"),
            "template_path": base_cfg.get("outputs", {}).get(
                "template_path", "templates/report_template.html"
            ),
        }
        quick_cfg_path = work_dir / "quickstart_config.yaml"
        quick_cfg_path.write_text(
            yaml.safe_dump(quick_cfg, allow_unicode=True), encoding="utf-8"
        )

        # Step 3: Run baseline stress-test
        run_experiment.run(str(quick_cfg_path), limit=limit)

        # Step 4: Generate diagnostic report
        report_path = report.generate_report(str(quick_cfg_path))

        # Step 5: Verify outputs
        df = pd.read_csv(quick_cfg["outputs"]["csv_path"])
        assert len(df) > 0, "results.csv is empty."
        assert (
            df["error"].isna() | df["error"].astype(str).eq("")
        ).all(), "Found non-empty inference errors."
        html_text = report_path.read_text(encoding="utf-8")
        assert "plotly-graph-div" in html_text, "Report missing Plotly charts."

        elapsed = time.perf_counter() - t0
        print(
            f"[Quickstart] PASS: {len(df)} rows evaluated, report generated at {report_path} in {elapsed:.1f}s."
        )
        assert elapsed < 600.0, f"Quickstart exceeded 10-minute target ({elapsed:.1f}s)"
    finally:
        if not keep_temp and not use_persistent_dir:
            shutil.rmtree(work_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify 10-minute demo quickstart flow.")
    parser.add_argument("--config", default="config.yaml", help="Path to base config.yaml")
    parser.add_argument("--limit", type=int, default=5, help="Max demo samples to run")
    parser.add_argument("--keep-temp", action="store_true", help="Keep temporary quickstart folder")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional persistent directory to save demo outputs (e.g. outputs/demo)",
    )
    args = parser.parse_args()
    verify_quickstart(
        config_path=args.config,
        limit=args.limit,
        keep_temp=args.keep_temp,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
