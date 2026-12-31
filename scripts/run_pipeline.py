#!/usr/bin/env python3
"""End-to-end orchestrator for the School Promo Video Skill pipeline.

Stages:
  01_scrape : scripts/scrape_school.py -> runs/<id>/01_scraped/data.json
  02_render + 03_grade : scripts/render_and_grade.py -> 02_render/raw_1080p30.mp4, 03_graded/final_1080p30.mp4
  04_qa : scripts/qa_video.py -> 04_qa/qa_report.json, qa_report.md, contact_sheet.png

Includes a 1-retry auto-repair loop when QA fails solely or partly due to luminance
out of [55, 210], re-running render_and_grade.py with recommended_brightness_delta.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd: list[str], stage: str, allow_fail: bool = False) -> subprocess.CompletedProcess:
    print(f"\n[{stage}] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0 and not allow_fail:
        raise RuntimeError(f"Stage '{stage}' failed with exit code {proc.returncode}")
    return proc


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def has_luminance_failure(report: dict) -> bool:
    for item in report.get("failures", []):
        code = str(item.get("code", "")).upper()
        if "LUMINANCE" in code:
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full school promo-video auto-production pipeline.")
    parser.add_argument("--config", required=True, help="Path to job JSON configuration file.")
    parser.add_argument("--run-id", default=None, help="Run directory name under runs/ (default: timestamp).")
    parser.add_argument("--runs-dir", default=None, help="Base directory for run outputs (default: <repo>/runs).")
    parser.add_argument("--presets-dir", default=None, help="Directory containing preset JSON files.")
    parser.add_argument("--skip-scrape", default=None, help="Optional pre-existing data.json to skip scraping.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    scripts_dir = Path(__file__).resolve().parent
    config_path = Path(args.config).resolve()
    cfg = load_json(config_path)

    run_id = args.run_id or dt.datetime.now().strftime("run_%Y%m%d_%H%M%S")
    runs_dir = Path(args.runs_dir).resolve() if args.runs_dir else (repo_root / "runs")
    presets_dir = Path(args.presets_dir).resolve() if args.presets_dir else (repo_root / "presets")
    run_dir = runs_dir / run_id
    scraped_dir = run_dir / "01_scraped"
    render_dir = run_dir / "02_render"
    graded_dir = run_dir / "03_graded"
    qa_dir = run_dir / "04_qa"

    for d in (scraped_dir, render_dir, graded_dir, qa_dir):
        d.mkdir(parents=True, exist_ok=True)

    python_exe = sys.executable

    # Stage 1: Scrape
    data_json = scraped_dir / "data.json"
    if args.skip_scrape:
        src_data = Path(args.skip_scrape).resolve()
        data_json.write_text(src_data.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"[01_scrape] Skipped; copied {src_data} -> {data_json}", flush=True)
    else:
        scrape_cmd = [
            python_exe,
            str(scripts_dir / "scrape_school.py"),
            "--url",
            str(cfg["school_url"]),
            "--major",
            str(cfg["major_name"]),
            "--out",
            str(scraped_dir),
        ]
        fallback = cfg.get("fallback_awards_json")
        if fallback:
            fb_path = Path(fallback)
            if not fb_path.is_absolute():
                fb_path = (config_path.parent / fb_path).resolve()
            scrape_cmd.extend(["--fallback", str(fb_path)])
        run_cmd(scrape_cmd, "01_scrape")

    # Stage 2 & 3: Render + Grade
    style_cfg = cfg.get("style", {})
    preset_name = style_cfg.get("preset", "tech-blue")
    overrides = style_cfg.get("overrides", {})
    duration_sec = float(cfg.get("duration_sec", 15))
    io_cfg = cfg.get("intro_outro", {})
    intro_ratio = float(io_cfg.get("intro_ratio", 0.15))
    outro_ratio = float(io_cfg.get("outro_ratio", 0.15))

    def invoke_render_grade(brightness_delta: float, label: str) -> None:
        cmd = [
            python_exe,
            str(scripts_dir / "render_and_grade.py"),
            "--data",
            str(data_json),
            "--preset",
            str(preset_name),
            "--presets-dir",
            str(presets_dir),
            "--duration",
            str(duration_sec),
            "--out",
            str(run_dir),
            "--intro-ratio",
            str(intro_ratio),
            "--outro-ratio",
            str(outro_ratio),
            "--brightness-delta",
            f"{brightness_delta:.4f}",
        ]
        if overrides:
            cmd.extend(["--overrides", json.dumps(overrides, ensure_ascii=False)])
        run_cmd(cmd, label)

    def invoke_qa(target_qa_dir: Path, label: str) -> tuple[int, dict]:
        target_qa_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            python_exe,
            str(scripts_dir / "qa_video.py"),
            "--video",
            str(graded_dir / "final_1080p30.mp4"),
            "--out",
            str(target_qa_dir),
            "--render-meta",
            str(render_dir / "render_meta.json"),
        ]
        proc = run_cmd(cmd, label, allow_fail=True)
        report_path = target_qa_dir / "qa_report.json"
        report = load_json(report_path) if report_path.exists() else {"passed": False, "failures": []}
        return proc.returncode, report

    brightness_delta = 0.0
    invoke_render_grade(brightness_delta, "02_render+03_grade (attempt 1)")
    rc, report = invoke_qa(qa_dir, "04_qa (attempt 1)")

    # Auto-repair loop: at most 1 retry if luminance gate fails
    if rc != 0 and has_luminance_failure(report):
        rec_delta = float(report.get("recommended_brightness_delta", 0.0))
        if abs(rec_delta) > 1e-4:
            print(
                f"\n[auto-repair] Luminance gate failed; retrying render+grade once with brightness_delta={rec_delta:+.4f}",
                flush=True,
            )
            archive_qa = run_dir / "04_qa_attempt1"
            if archive_qa.exists():
                import shutil
                shutil.rmtree(archive_qa)
            qa_dir.rename(archive_qa)
            brightness_delta += rec_delta
            invoke_render_grade(brightness_delta, "02_render+03_grade (retry 1)")
            rc, report = invoke_qa(qa_dir, "04_qa (retry 1)")

    passed = bool(report.get("passed", False)) and rc == 0
    summary = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "data_json": str(data_json),
        "final_video": str(graded_dir / "final_1080p30.mp4"),
        "before_after_split": str(graded_dir / "before_after_split.png"),
        "contact_sheet": str(qa_dir / "contact_sheet.png"),
        "qa_report_json": str(qa_dir / "qa_report.json"),
        "qa_report_md": str(qa_dir / "qa_report.md"),
        "passed": passed,
        "applied_brightness_delta": round(brightness_delta, 4),
    }
    manifest_path = run_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== PIPELINE SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
