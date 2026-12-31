#!/usr/bin/env python3
"""Automated 1fps Video QA Tool for School Promo Video Skill.

Runs ffprobe format/stream validation, extracts 1fps PNG frames with ffmpeg,
checks luminance (ITU-R BT.709), black borders/letterboxing, four-corner
micro-text/watermarks (outro exempt), and consecutive body duplicate frames
via windowed SSIM (intro/outro exempt), all in pure PIL + numpy.

Outputs:
  - <out>/frames/frame_%03d.png
  - <out>/contact_sheet.png
  - <out>/anomalies/*.png
  - <out>/qa_report.json
  - <out>/qa_report.md

Exit code: 0 if all hard QA gates pass, 1 otherwise.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# Hard QA thresholds
REQ_WIDTH = 1920
REQ_HEIGHT = 1080
REQ_FPS_MIN = 29.97
REQ_FPS_MAX = 30.03
REQ_VIDEO_CODEC = "h264"
REQ_PIX_FMT = "yuv420p"
REQ_AUDIO_CODEC = "aac"

Y_MIN = 55.0
Y_MAX = 210.0
Y_TARGET = 120.0
BRIGHTNESS_DELTA_CLAMP = 0.35

BORDER_STRIP_RATIO = 0.04
BORDER_MEAN_Y_THRESH = 12.0
BORDER_STD_Y_THRESH = 6.0

CORNER_RATIO = 0.15
CORNER_GRAD_THRESH = 45.0
CORNER_RESIDUAL_THRESH = 28.0
CORNER_MEDIAN_KERNEL = 11
CORNER_EDGE_DENSITY_THRESH = 0.004
CORNER_BLOB_DENSITY_THRESH = 0.0025
CORNER_HIGH_EDGE_ALONE_THRESH = 0.015

SSIM_DOWNSCALE = (480, 270)
SSIM_WINDOW = 11
DUPLICATE_SSIM_THRESH = 0.995
# "连续 >= 3 帧重复" means 3+ identical consecutive frames (>= 2 consecutive pairs).
DUP_RUN_FAIL_FRAMES = 3

LUMINANCE_FORMULA = "ITU-R BT.709 (0.2126*R + 0.7152*G + 0.0722*B)"


def _parse_fps(rate_str: str | None) -> float | None:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return None
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        try:
            den = float(den_s)
            if den == 0:
                return None
            return float(num_s) / den
        except ValueError:
            return None
    try:
        return float(rate_str)
    except ValueError:
        return None


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\arial.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\arial.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def run_ffprobe(video_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run ffprobe and validate video/audio stream specs."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or "ffprobe failed").strip()
        return (
            {
                "ok": False,
                "error": err_msg,
                "duration_sec": 0.0,
                "has_video": False,
                "has_audio": False,
            },
            [
                {
                    "check": "ffprobe",
                    "scope": "file",
                    "code": "FFPROBE_ERROR",
                    "message": f"ffprobe failed: {err_msg}",
                }
            ],
        )

    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    failures: list[dict[str, Any]] = []

    duration_sec = 0.0
    for candidate in (
        fmt.get("duration"),
        video_stream.get("duration") if video_stream else None,
        audio_stream.get("duration") if audio_stream else None,
    ):
        if candidate is not None:
            try:
                val = float(candidate)
                if val > 0:
                    duration_sec = val
                    break
            except (TypeError, ValueError):
                pass

    summary: dict[str, Any] = {
        "duration_sec": round(duration_sec, 3),
        "format_name": fmt.get("format_name"),
        "size_bytes": int(fmt["size"]) if str(fmt.get("size", "")).isdigit() else None,
        "bit_rate": int(fmt["bit_rate"]) if str(fmt.get("bit_rate", "")).isdigit() else None,
        "has_video": video_stream is not None,
        "has_audio": audio_stream is not None,
    }

    if video_stream is None:
        failures.append(
            {
                "check": "ffprobe",
                "scope": "stream",
                "code": "NO_VIDEO_STREAM",
                "message": "No video stream found.",
            }
        )
    else:
        v_codec = str(video_stream.get("codec_name", "")).lower()
        width = int(video_stream.get("width") or 0)
        height = int(video_stream.get("height") or 0)
        pix_fmt = str(video_stream.get("pix_fmt", "")).lower()
        avg_fps = _parse_fps(video_stream.get("avg_frame_rate"))
        r_fps = _parse_fps(video_stream.get("r_frame_rate"))
        fps = avg_fps if avg_fps is not None else r_fps

        summary.update(
            {
                "video_codec": v_codec,
                "width": width,
                "height": height,
                "pix_fmt": pix_fmt,
                "avg_frame_rate": video_stream.get("avg_frame_rate"),
                "r_frame_rate": video_stream.get("r_frame_rate"),
                "fps": round(fps, 4) if fps is not None else None,
            }
        )

        if v_codec != REQ_VIDEO_CODEC:
            failures.append(
                {
                    "check": "ffprobe",
                    "scope": "video",
                    "code": "VIDEO_CODEC",
                    "expected": REQ_VIDEO_CODEC,
                    "actual": v_codec,
                    "message": f"Video codec must be {REQ_VIDEO_CODEC}, got {v_codec}.",
                }
            )
        if width != REQ_WIDTH or height != REQ_HEIGHT:
            failures.append(
                {
                    "check": "ffprobe",
                    "scope": "video",
                    "code": "RESOLUTION",
                    "expected": f"{REQ_WIDTH}x{REQ_HEIGHT}",
                    "actual": f"{width}x{height}",
                    "message": f"Resolution must be {REQ_WIDTH}x{REQ_HEIGHT}, got {width}x{height}.",
                }
            )
        if fps is None or not (REQ_FPS_MIN <= fps <= REQ_FPS_MAX):
            failures.append(
                {
                    "check": "ffprobe",
                    "scope": "video",
                    "code": "FRAME_RATE",
                    "expected": f"{REQ_FPS_MIN}..{REQ_FPS_MAX}",
                    "actual": round(fps, 4) if fps is not None else None,
                    "message": f"Frame rate must be in [{REQ_FPS_MIN}, {REQ_FPS_MAX}], got {fps}.",
                }
            )
        if pix_fmt != REQ_PIX_FMT:
            failures.append(
                {
                    "check": "ffprobe",
                    "scope": "video",
                    "code": "PIX_FMT",
                    "expected": REQ_PIX_FMT,
                    "actual": pix_fmt,
                    "message": f"Pixel format must be {REQ_PIX_FMT}, got {pix_fmt}.",
                }
            )

    if audio_stream is None:
        failures.append(
            {
                "check": "ffprobe",
                "scope": "stream",
                "code": "NO_AUDIO_STREAM",
                "message": "No audio stream found (expected aac).",
            }
        )
    else:
        a_codec = str(audio_stream.get("codec_name", "")).lower()
        sample_rate = audio_stream.get("sample_rate")
        channels = audio_stream.get("channels")
        summary.update(
            {
                "audio_codec": a_codec,
                "audio_sample_rate": int(sample_rate) if str(sample_rate).isdigit() else None,
                "audio_channels": int(channels) if channels is not None else None,
            }
        )
        if a_codec != REQ_AUDIO_CODEC:
            failures.append(
                {
                    "check": "ffprobe",
                    "scope": "audio",
                    "code": "AUDIO_CODEC",
                    "expected": REQ_AUDIO_CODEC,
                    "actual": a_codec,
                    "message": f"Audio codec must be {REQ_AUDIO_CODEC}, got {a_codec}.",
                }
            )

    if duration_sec <= 0:
        failures.append(
            {
                "check": "ffprobe",
                "scope": "format",
                "code": "INVALID_DURATION",
                "actual": duration_sec,
                "message": f"Invalid video duration: {duration_sec}",
            }
        )

    summary["ok"] = len(failures) == 0
    return summary, failures


def resolve_segment_bounds(
    duration_sec: float,
    render_meta_path: Path | None,
    intro_end_arg: float | None,
    outro_start_arg: float | None,
) -> dict[str, Any]:
    """Determine intro_end_sec and outro_start_sec with priority: render_meta > CLI > 15%/85%."""
    intro_end: float | None = None
    outro_start: float | None = None
    intro_src = "default_15pct"
    outro_src = "default_85pct"

    if render_meta_path is not None and render_meta_path.is_file():
        try:
            meta = json.loads(render_meta_path.read_text(encoding="utf-8"))
            if isinstance(meta.get("intro_end_sec"), (int, float)):
                intro_end = float(meta["intro_end_sec"])
                intro_src = "render_meta"
            if isinstance(meta.get("outro_start_sec"), (int, float)):
                outro_start = float(meta["outro_start_sec"])
                outro_src = "render_meta"
        except (OSError, json.JSONDecodeError):
            pass

    if intro_end is None and intro_end_arg is not None:
        intro_end = float(intro_end_arg)
        intro_src = "cli"
    if outro_start is None and outro_start_arg is not None:
        outro_start = float(outro_start_arg)
        outro_src = "cli"

    if intro_end is None:
        intro_end = duration_sec * 0.15
    if outro_start is None:
        outro_start = duration_sec * 0.85

    if duration_sec > 0:
        intro_end = max(0.0, min(intro_end, duration_sec))
        outro_start = max(intro_end, min(outro_start, duration_sec))

    return {
        "duration_sec": round(duration_sec, 3),
        "intro_end_sec": round(intro_end, 3),
        "outro_start_sec": round(outro_start, 3),
        "intro_source": intro_src,
        "outro_source": outro_src,
    }


def extract_frames_1fps(video_path: Path, frames_dir: Path) -> list[Path]:
    """Extract 1fps PNG frames using ffmpeg into frames_dir."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old_png in frames_dir.glob("frame_*.png"):
        try:
            old_png.unlink()
        except OSError:
            pass

    pattern = str(frames_dir / "frame_%03d.png")
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        "fps=1",
        pattern,
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg frame extraction failed: {(proc.stderr or proc.stdout).strip()}")

    return sorted(frames_dir.glob("frame_*.png"))


def rgb_to_y_bt709(rgb_arr: np.ndarray) -> np.ndarray:
    """Convert uint8/float RGB image (H, W, 3) to ITU-R BT.709 luminance Y in [0, 255]."""
    arr = rgb_arr.astype(np.float32, copy=False)
    return 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]


def check_black_borders(y_img: np.ndarray) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Inspect outer 4% strips for black letterbox/pillarbox bars."""
    h, w = y_img.shape
    h_strip = max(1, int(round(h * BORDER_STRIP_RATIO)))
    w_strip = max(1, int(round(w * BORDER_STRIP_RATIO)))

    strips = {
        "top": y_img[:h_strip, :],
        "bottom": y_img[h - h_strip :, :],
        "left": y_img[:, :w_strip],
        "right": y_img[:, w - w_strip :],
    }

    stats: dict[str, dict[str, float]] = {}
    failing: list[str] = []
    for name, strip in strips.items():
        mean_y = float(np.mean(strip))
        std_y = float(np.std(strip))
        is_black = mean_y < BORDER_MEAN_Y_THRESH and std_y < BORDER_STD_Y_THRESH
        stats[name] = {
            "mean_y": round(mean_y, 3),
            "std_y": round(std_y, 3),
            "failed": is_black,
        }
        if is_black:
            failing.append(name)
    return stats, failing


def check_corner_micro_text(
    y_img: np.ndarray,
) -> tuple[dict[str, dict[str, Any]], list[str], float]:
    """Detect high-contrast fine-stroke micro-text/watermarks in outer 15%x15% corners.

    Combines L1 gradient magnitude (|diff_x| + |diff_y| > 45) with residual against
    an 11x11 local median filter so smooth gradients and soft glows do not trigger.
    """
    h, w = y_img.shape
    ch = max(1, int(round(h * CORNER_RATIO)))
    cw = max(1, int(round(w * CORNER_RATIO)))

    corners = {
        "top_left": (0, ch, 0, cw),
        "top_right": (0, ch, w - cw, w),
        "bottom_left": (h - ch, h, 0, cw),
        "bottom_right": (h - ch, h, w - cw, w),
    }

    results: dict[str, dict[str, Any]] = {}
    failing: list[str] = []
    max_edge = 0.0

    for name, (y0, y1, x0, x1) in corners.items():
        patch = y_img[y0:y1, x0:x1]
        gx = np.abs(np.diff(patch, axis=1, prepend=patch[:, :1]))
        gy = np.abs(np.diff(patch, axis=0, prepend=patch[:1, :]))
        grad = gx + gy
        edge_density = float(np.mean(grad > CORNER_GRAD_THRESH))

        patch_u8 = np.clip(np.rint(patch), 0, 255).astype(np.uint8)
        med_u8 = np.asarray(
            Image.fromarray(patch_u8, mode="L").filter(
                ImageFilter.MedianFilter(size=CORNER_MEDIAN_KERNEL)
            ),
            dtype=np.float32,
        )
        residual = np.abs(patch - med_u8)
        blob_density = float(np.mean(residual > CORNER_RESIDUAL_THRESH))

        # Trigger on fine high-contrast glyph strokes or very dense hard edges.
        triggered = (
            edge_density > CORNER_EDGE_DENSITY_THRESH
            and blob_density > CORNER_BLOB_DENSITY_THRESH
        ) or (edge_density > CORNER_HIGH_EDGE_ALONE_THRESH)

        max_edge = max(max_edge, edge_density)
        results[name] = {
            "bbox": [x0, y0, x1, y1],
            "edge_density": round(edge_density, 5),
            "blob_density": round(blob_density, 5),
            "triggered": bool(triggered),
        }
        if triggered:
            failing.append(name)

    return results, failing, max_edge


def _box_mean(arr: np.ndarray, win: int) -> np.ndarray:
    """Fast pure-numpy sliding window mean via 2D integral image."""
    c = np.pad(arr, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)
    cs = c.cumsum(axis=0).cumsum(axis=1)
    s = cs[win:, win:] - cs[:-win, win:] - cs[win:, :-win] + cs[:-win, :-win]
    return s / float(win * win)


def compute_windowed_ssim(y1: np.ndarray, y2: np.ndarray, win: int = SSIM_WINDOW) -> float:
    """Compute windowed SSIM between two grayscale float32 arrays in [0, 255]."""
    x = y1.astype(np.float64, copy=False)
    y = y2.astype(np.float64, copy=False)
    if x.shape != y.shape:
        raise ValueError(f"SSIM shape mismatch: {x.shape} vs {y.shape}")

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    if min(x.shape) < win:
        mu1 = float(np.mean(x))
        mu2 = float(np.mean(y))
        v1 = float(np.var(x))
        v2 = float(np.var(y))
        cov = float(np.mean((x - mu1) * (y - mu2)))
        return float(((2 * mu1 * mu2 + c1) * (2 * cov + c2)) / ((mu1 * mu1 + mu2 * mu2 + c1) * (v1 + v2 + c2)))

    mu1 = _box_mean(x, win)
    mu2 = _box_mean(y, win)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu12 = mu1 * mu2

    sigma1_sq = np.maximum(0.0, _box_mean(x * x, win) - mu1_sq)
    sigma2_sq = np.maximum(0.0, _box_mean(y * y, win) - mu2_sq)
    sigma12 = _box_mean(x * y, win) - mu12

    num = (2.0 * mu12 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / den
    return float(np.mean(ssim_map))


def recommend_brightness_delta(
    overall_mean_y: float,
    min_y: float,
    max_y: float,
    has_low_fail: bool,
    has_high_fail: bool,
) -> float:
    """Compute recommended FFmpeg eq.brightness delta, clamped to [-0.35, 0.35]."""
    if not has_low_fail and not has_high_fail and (Y_MIN <= overall_mean_y <= Y_MAX):
        return 0.0

    if has_low_fail and not has_high_fail:
        needed_min = (75.0 - min_y) / 255.0
        needed_overall = (Y_TARGET - overall_mean_y) / 255.0
        delta = max(needed_min, needed_overall)
    elif has_high_fail and not has_low_fail:
        needed_max = (190.0 - max_y) / 255.0
        needed_overall = (Y_TARGET - overall_mean_y) / 255.0
        delta = min(needed_max, needed_overall)
    else:
        delta = (Y_TARGET - overall_mean_y) / 255.0

    delta = max(-BRIGHTNESS_DELTA_CLAMP, min(BRIGHTNESS_DELTA_CLAMP, delta))
    return round(float(delta), 4)


def annotate_anomaly_frame(
    frame_path: Path,
    metric: dict[str, Any],
    out_path: Path,
) -> None:
    """Save an annotated anomaly frame with red border, ROI highlights, and failure label."""
    img = Image.open(frame_path).convert("RGB")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = img.size

    # Highlight black border strips
    h_strip = max(1, int(round(h * BORDER_STRIP_RATIO)))
    w_strip = max(1, int(round(w * BORDER_STRIP_RATIO)))
    strip_boxes = {
        "top": (0, 0, w, h_strip),
        "bottom": (0, h - h_strip, w, h),
        "left": (0, 0, w_strip, h),
        "right": (w - w_strip, 0, w, h),
    }
    for strip_name in metric.get("black_border_strips", []):
        box = strip_boxes[strip_name]
        draw.rectangle(box, fill=(235, 64, 52, 70), outline=(255, 90, 80, 230), width=4)

    # Highlight failing corner ROIs
    font_sm = _load_font(22, bold=True)
    for cname in metric.get("corner_text_corners", []):
        cinfo = metric["corners"][cname]
        x0, y0, x1, y1 = cinfo["bbox"]
        draw.rectangle((x0, y0, x1, y1), fill=(255, 165, 0, 45), outline=(255, 80, 60, 240), width=5)
        tx = x0 + 8
        ty = y1 + 6 if y0 == 0 else max(8, y0 - 30)
        label = f"{cname}: edge={cinfo['edge_density']:.4f} blob={cinfo['blob_density']:.4f}"
        bbox = draw.textbbox((tx, ty), label, font=font_sm)
        draw.rectangle((bbox[0] - 4, bbox[1] - 2, bbox[2] + 4, bbox[3] + 2), fill=(20, 20, 24, 210))
        draw.text((tx, ty), label, fill=(255, 110, 95, 255), font=font_sm)

    # Thick outer red border
    draw.rectangle((0, 0, w - 1, h - 1), outline=(235, 64, 52, 255), width=12)

    # Top banner
    banner_h = 56
    draw.rectangle((12, 12, w - 12, 12 + banner_h), fill=(24, 20, 24, 225))
    font_banner = _load_font(26, bold=True)
    reasons = " | ".join(metric.get("fail_reasons", []))
    banner_text = (
        f"#{metric['frame_index']:02d}  t={metric['timestamp_sec']:.1f}s  "
        f"[{metric['segment']}]  Y={metric['mean_y']:.1f}  FAIL: {reasons}"
    )
    draw.text((28, 24), banner_text, fill=(255, 120, 110, 255), font=font_banner)

    composed = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    composed.save(out_path, format="PNG")


def build_contact_sheet(
    video_name: str,
    frame_paths: list[Path],
    metrics: list[dict[str, Any]],
    summary: dict[str, Any],
    segment_bounds: dict[str, Any],
    passed: bool,
    out_path: Path,
) -> None:
    """Render a clean, readable contact sheet PNG with thumbnails and caption bars."""
    n = len(frame_paths)
    if n == 0:
        img = Image.new("RGB", (1280, 240), (22, 24, 29))
        draw = ImageDraw.Draw(img)
        font = _load_font(28, bold=True)
        draw.text((40, 95), f"NO FRAMES EXTRACTED: {video_name}", fill=(240, 90, 80), font=font)
        img.save(out_path, format="PNG")
        return

    if n <= 6:
        cols = min(3, n)
    elif n <= 16:
        cols = 4
    else:
        cols = 5
    rows = (n + cols - 1) // cols

    thumb_w, thumb_h = 440, 248
    cap_h = 56
    pad = 18
    header_h = 84

    sheet_w = pad + cols * (thumb_w + pad)
    sheet_h = header_h + pad + rows * (thumb_h + cap_h + pad)

    bg_color = (22, 24, 29)
    cell_bg = (33, 36, 44)
    sheet = Image.new("RGB", (sheet_w, sheet_h), bg_color)
    draw = ImageDraw.Draw(sheet)

    font_title = _load_font(24, bold=True)
    font_sub = _load_font(16, bold=False)
    font_cap = _load_font(14, bold=False)
    font_cap_bold = _load_font(14, bold=True)
    font_tag = _load_font(12, bold=False)

    # Header bar
    draw.rectangle((0, 0, sheet_w, header_h), fill=(16, 18, 23))
    badge_text = "PASS" if passed else "FAIL"
    badge_color = (46, 196, 118) if passed else (235, 64, 52)
    draw.rounded_rectangle((pad, 18, pad + 92, 62), radius=8, fill=badge_color)
    draw.text((pad + 19, 25), badge_text, fill=(255, 255, 255), font=font_title)

    draw.text((pad + 110, 16), f"Video QA Contact Sheet  —  {video_name}", fill=(240, 242, 246), font=font_title)
    sub_line = (
        f"Frames: {summary['frame_count']}   "
        f"Y: {summary['overall_mean_y']:.1f} (min {summary['min_y']:.1f}, max {summary['max_y']:.1f})   "
        f"BlackBorder: {summary['black_border_frames']}   "
        f"CornerText: {summary['corner_text_frames']}   "
        f"DupRate: {summary['duplicate_frame_rate'] * 100:.1f}%   "
        f"MaxBodyDupRun: {summary['max_body_duplicate_run']}f   "
        f"Bounds: intro<{segment_bounds['intro_end_sec']:.1f}s / outro>={segment_bounds['outro_start_sec']:.1f}s"
    )
    draw.text((pad + 110, 48), sub_line, fill=(176, 182, 196), font=font_sub)

    seg_colors = {
        "intro": (94, 165, 255),
        "body": (178, 192, 210),
        "outro": (196, 152, 255),
    }

    for i, (fpath, m) in enumerate(zip(frame_paths, metrics)):
        r = i // cols
        c = i % cols
        x = pad + c * (thumb_w + pad)
        y = header_h + pad + r * (thumb_h + cap_h + pad)

        ok = m["passed"]
        border_col = (56, 182, 110) if ok else (235, 64, 52)
        draw.rectangle((x - 2, y - 2, x + thumb_w + 2, y + thumb_h + cap_h + 2), fill=cell_bg, outline=border_col, width=2)

        with Image.open(fpath) as im:
            thumb = im.convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (x, y))

        # Caption bar
        cy = y + thumb_h
        draw.rectangle((x, cy, x + thumb_w, cy + cap_h), fill=(29, 32, 40) if ok else (56, 26, 28))

        seg = m["segment"]
        line1_prefix = f"#{m['frame_index']:02d}  {m['timestamp_sec']:.1f}s  "
        draw.text((x + 8, cy + 7), line1_prefix, fill=(232, 236, 244), font=font_cap)
        px = x + 8 + draw.textlength(line1_prefix, font=font_cap)

        seg_txt = f"[{seg}]"
        draw.text((px, cy + 7), seg_txt, fill=seg_colors.get(seg, (200, 200, 200)), font=font_cap_bold)
        px += draw.textlength(seg_txt, font=font_cap_bold)

        mid_txt = f"  Y={m['mean_y']:.1f}  edge={m['max_corner_edge']:.4f}"
        draw.text((px, cy + 7), mid_txt, fill=(210, 215, 224), font=font_cap)

        status_txt = "OK" if ok else "FAIL"
        status_col = (64, 214, 132) if ok else (255, 96, 86)
        sw = draw.textlength(status_txt, font=font_cap_bold)
        draw.text((x + thumb_w - sw - 10, cy + 7), status_txt, fill=status_col, font=font_cap_bold)

        # Second caption line: SSIM vs prev or failure details
        if not ok:
            reason_line = "; ".join(m.get("fail_reasons", []))
            if len(reason_line) > 58:
                reason_line = reason_line[:55] + "..."
            draw.text((x + 8, cy + 31), reason_line, fill=(255, 168, 158), font=font_tag)
        else:
            ssim_prev = m.get("ssim_prev")
            ssim_str = f"SSIM_prev={ssim_prev:.4f}" if ssim_prev is not None else "SSIM_prev=—"
            exempt_str = "  (corner exempt)" if m.get("corner_text_exempt") else ""
            draw.text((x + 8, cy + 31), f"{ssim_str}{exempt_str}", fill=(142, 152, 170), font=font_tag)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG")


def write_markdown_report(report: dict[str, Any], out_path: Path) -> None:
    """Write a clean Chinese Markdown QA report."""
    passed = report["passed"]
    badge = "✅ PASS（通过）" if passed else "❌ FAIL（未通过）"
    ff = report["ffprobe_summary"]
    sb = report["segment_bounds"]
    sm = report["summary"]
    failures = report["failures"]

    lines: list[str] = [
        f"# 视频自动化 QA 质检报告",
        "",
        f"- **总判定**：{badge}",
        f"- **视频文件**：`{report['video']}`",
        f"- **生成时间**：`{report['generated_at']}`",
        f"- **亮度公式**：`{report['luminance_formula']}`",
        f"- **建议亮度修正 (`recommended_brightness_delta`)**：`{report['recommended_brightness_delta']:+.4f}`",
        "",
        "## 1. 视频流参数（ffprobe）",
        "",
        "| 参数 | 实际值 | 要求 |",
        "| :--- | :--- | :--- |",
        f"| 视频编码 | `{ff.get('video_codec', 'N/A')}` | `{REQ_VIDEO_CODEC}` |",
        f"| 分辨率 | `{ff.get('width', 0)}x{ff.get('height', 0)}` | `{REQ_WIDTH}x{REQ_HEIGHT}` |",
        f"| 帧率 (fps) | `{ff.get('fps', 'N/A')}` | `{REQ_FPS_MIN}..{REQ_FPS_MAX}` |",
        f"| 像素格式 | `{ff.get('pix_fmt', 'N/A')}` | `{REQ_PIX_FMT}` |",
        f"| 音频编码 | `{ff.get('audio_codec', 'N/A')}` | `{REQ_AUDIO_CODEC}` |",
        f"| 时长 (s) | `{ff.get('duration_sec', 0):.3f}` | > 0 |",
        "",
        "## 2. 分段边界",
        "",
        f"- `intro`：`[0.000s, {sb['intro_end_sec']:.3f}s)`（来源：`{sb['intro_source']}`）",
        f"- `body`：`[{sb['intro_end_sec']:.3f}s, {sb['outro_start_sec']:.3f}s)`",
        f"- `outro`：`[{sb['outro_start_sec']:.3f}s, {sb['duration_sec']:.3f}s]`（来源：`{sb['outro_source']}`）",
        "",
        "## 3. 核心质检指标汇总",
        "",
        "| 检查项 | 结果 | 规则与说明 |",
        "| :--- | :--- | :--- |",
        f"| 抽帧数量 (1fps) | `{sm['frame_count']}` | `ffmpeg -vf fps=1` |",
        f"| 平均亮度 Y | `{sm['overall_mean_y']:.2f}`（范围 `{sm['min_y']:.2f}` ~ `{sm['max_y']:.2f}`） | 每帧均须在 `[{Y_MIN:.0f}, {Y_MAX:.0f}]`，无豁免 |",
        f"| 黑边 / Letterbox 异常帧 | `{sm['black_border_frames']}` | 外围 4% 区域不得出现 `mean_Y < {BORDER_MEAN_Y_THRESH}` 且 `std_Y < {BORDER_STD_Y_THRESH}` |",
        f"| 四角小字 / 水印异常帧 | `{sm['corner_text_frames']}` | 外围 15%×15% 四角梯度密度与局部中值残差检测；`outro` 豁免 |",
        f"| 重复帧率 (`SSIM > {DUPLICATE_SSIM_THRESH}`) | `{sm['duplicate_frame_rate'] * 100:.2f}%`（`{sm['duplicate_pairs']}/{sm['total_pairs']}` 对） | 480×270 灰度图窗口 SSIM（11×11） |",
        f"| `body` 最长连续重复帧数 | `{sm['max_body_duplicate_run']}` 帧（连续 `{sm['max_body_duplicate_pairs']}` 对） | **判定标准**：`body` 内连续 ≥ 3 帧重复（即 ≥ 2 个连续帧对 `SSIM > {DUPLICATE_SSIM_THRESH}`）失败；`intro`/`outro` 豁免 |",
        "",
        "## 4. 失败项明细",
        "",
    ]

    if not failures:
        lines.append("无失败项，所有硬性 QA 门禁均已通过。")
    else:
        for i, fail in enumerate(failures, 1):
            lines.append(f"{i}. **[{fail.get('check', '').upper()} / {fail.get('code', '')}]** {fail.get('message', '')}")

    lines.extend(
        [
            "",
            "## 5. 逐帧指标",
            "",
            "| # | 时间 (s) | 分段 | mean Y | 最大角 edge | 黑边 | 四角小字 | SSIM_prev | 状态 |",
            "| ---: | ---: | :--- | ---: | ---: | :--- | :--- | ---: | :--- |",
        ]
    )
    for m in report["metrics"]:
        ssim_s = f"{m['ssim_prev']:.4f}" if m.get("ssim_prev") is not None else "—"
        border_s = ",".join(m["black_border_strips"]) if m["black_border_strips"] else "无"
        if m.get("corner_text_exempt"):
            corner_s = "豁免"
        elif m["corner_text_corners"]:
            corner_s = ",".join(m["corner_text_corners"])
        else:
            corner_s = "无"
        st = "OK" if m["passed"] else "FAIL"
        lines.append(
            f"| {m['frame_index']:02d} | {m['timestamp_sec']:.1f} | `{m['segment']}` | "
            f"{m['mean_y']:.1f} | {m['max_corner_edge']:.4f} | {border_s} | {corner_s} | {ssim_s} | **{st}** |"
        )

    lines.extend(
        [
            "",
            "## 6. 产物文件",
            "",
            "- 接触表（Contact Sheet）：`contact_sheet.png`",
            "- 异常帧标注目录：`anomalies/`",
            "- 1fps 原始抽帧目录：`frames/`",
            "- 机器可读报告：`qa_report.json`",
            "",
        ]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def analyze_video(
    video_path: Path,
    out_dir: Path,
    render_meta_path: Path | None = None,
    intro_end_arg: float | None = None,
    outro_start_arg: float | None = None,
) -> dict[str, Any]:
    """Run full QA pipeline and write all artifacts into out_dir."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    anomalies_dir = out_dir / "anomalies"
    anomalies_dir.mkdir(parents=True, exist_ok=True)
    for old_anom in anomalies_dir.glob("*.png"):
        try:
            old_anom.unlink()
        except OSError:
            pass

    ffprobe_summary, failures = run_ffprobe(video_path)
    duration_sec = float(ffprobe_summary.get("duration_sec") or 0.0)

    segment_bounds = resolve_segment_bounds(
        duration_sec=duration_sec,
        render_meta_path=render_meta_path,
        intro_end_arg=intro_end_arg,
        outro_start_arg=outro_start_arg,
    )
    intro_end_sec = segment_bounds["intro_end_sec"]
    outro_start_sec = segment_bounds["outro_start_sec"]

    frame_paths: list[Path] = []
    if ffprobe_summary.get("has_video") and duration_sec > 0:
        frame_paths = extract_frames_1fps(video_path, frames_dir)
    else:
        failures.append(
            {
                "check": "frames",
                "scope": "video",
                "code": "NO_FRAMES",
                "message": "Skipped frame extraction due to missing video stream or invalid duration.",
            }
        )

    metrics: list[dict[str, Any]] = []
    prev_y_small: np.ndarray | None = None
    duplicate_pairs = 0
    total_pairs = max(0, len(frame_paths) - 1)

    has_low_y_fail = False
    has_high_y_fail = False
    black_border_frames = 0
    corner_text_frames = 0
    luminance_fail_frames = 0
    y_means: list[float] = []

    for idx, fpath in enumerate(frame_paths):
        # ffmpeg fps=1 samples around t = idx + 0.5s
        ts_sec = min(idx + 0.5, max(0.0, duration_sec - 0.001)) if duration_sec > 0 else float(idx)
        if ts_sec < intro_end_sec:
            segment = "intro"
        elif ts_sec >= outro_start_sec:
            segment = "outro"
        else:
            segment = "body"

        with Image.open(fpath) as im:
            rgb_im = im.convert("RGB")
            rgb_arr = np.asarray(rgb_im, dtype=np.uint8)
            y_img = rgb_to_y_bt709(rgb_arr)
            y_small = rgb_to_y_bt709(
                np.asarray(rgb_im.resize(SSIM_DOWNSCALE, Image.Resampling.BOX), dtype=np.uint8)
            )

        mean_y = float(np.mean(y_img))
        y_means.append(mean_y)

        # Check 1: Mean Luminance
        fail_reasons: list[str] = []
        lum_failed = False
        if mean_y < Y_MIN:
            lum_failed = True
            has_low_y_fail = True
            fail_reasons.append(f"LOW_Y({mean_y:.1f}<{Y_MIN:.0f})")
            failures.append(
                {
                    "check": "luminance",
                    "scope": f"frame_{idx:02d}",
                    "frame_index": idx,
                    "timestamp_sec": round(ts_sec, 2),
                    "segment": segment,
                    "code": "LOW_LUMINANCE",
                    "value": round(mean_y, 2),
                    "threshold": [Y_MIN, Y_MAX],
                    "message": f"Frame #{idx:02d} (t={ts_sec:.1f}s, {segment}) mean Y={mean_y:.2f} < {Y_MIN:.0f}.",
                }
            )
        elif mean_y > Y_MAX:
            lum_failed = True
            has_high_y_fail = True
            fail_reasons.append(f"HIGH_Y({mean_y:.1f}>{Y_MAX:.0f})")
            failures.append(
                {
                    "check": "luminance",
                    "scope": f"frame_{idx:02d}",
                    "frame_index": idx,
                    "timestamp_sec": round(ts_sec, 2),
                    "segment": segment,
                    "code": "HIGH_LUMINANCE",
                    "value": round(mean_y, 2),
                    "threshold": [Y_MIN, Y_MAX],
                    "message": f"Frame #{idx:02d} (t={ts_sec:.1f}s, {segment}) mean Y={mean_y:.2f} > {Y_MAX:.0f}.",
                }
            )
        if lum_failed:
            luminance_fail_frames += 1

        # Check 2: Black Border / Letterbox
        border_stats, failing_strips = check_black_borders(y_img)
        if failing_strips:
            black_border_frames += 1
            fail_reasons.append("BLACK_BORDER(" + ",".join(failing_strips) + ")")
            failures.append(
                {
                    "check": "black_border",
                    "scope": f"frame_{idx:02d}",
                    "frame_index": idx,
                    "timestamp_sec": round(ts_sec, 2),
                    "segment": segment,
                    "code": "BLACK_BORDER",
                    "strips": failing_strips,
                    "details": {s: border_stats[s] for s in failing_strips},
                    "message": (
                        f"Frame #{idx:02d} (t={ts_sec:.1f}s, {segment}) black border on "
                        f"{', '.join(failing_strips)}."
                    ),
                }
            )

        # Check 3: Four-Corner Micro-Text (outro exempt)
        corner_stats, triggered_corners, max_corner_edge = check_corner_micro_text(y_img)
        corner_exempt = segment == "outro"
        corner_fail_list = [] if corner_exempt else triggered_corners
        if corner_fail_list:
            corner_text_frames += 1
            fail_reasons.append("CORNER_TEXT(" + ",".join(corner_fail_list) + ")")
            details = {
                c: {
                    "edge_density": corner_stats[c]["edge_density"],
                    "blob_density": corner_stats[c]["blob_density"],
                }
                for c in corner_fail_list
            }
            failures.append(
                {
                    "check": "corner_text",
                    "scope": f"frame_{idx:02d}",
                    "frame_index": idx,
                    "timestamp_sec": round(ts_sec, 2),
                    "segment": segment,
                    "code": "CORNER_MICRO_TEXT",
                    "corners": corner_fail_list,
                    "details": details,
                    "message": (
                        f"Frame #{idx:02d} (t={ts_sec:.1f}s, {segment}) corner micro-text detected in "
                        f"{', '.join(corner_fail_list)} (max_edge={max_corner_edge:.4f})."
                    ),
                }
            )

        # Check 4: SSIM vs previous frame
        ssim_prev: float | None = None
        is_dup_prev = False
        if prev_y_small is not None:
            ssim_prev = compute_windowed_ssim(prev_y_small, y_small)
            if ssim_prev > DUPLICATE_SSIM_THRESH:
                is_dup_prev = True
                duplicate_pairs += 1
        prev_y_small = y_small

        metrics.append(
            {
                "frame_index": idx,
                "file": fpath.name,
                "timestamp_sec": round(ts_sec, 2),
                "segment": segment,
                "mean_y": round(mean_y, 2),
                "luminance_failed": lum_failed,
                "border_strips": border_stats,
                "black_border_strips": failing_strips,
                "corners": corner_stats,
                "corner_text_exempt": corner_exempt,
                "corner_text_corners": corner_fail_list,
                "max_corner_edge": round(max_corner_edge, 5),
                "ssim_prev": round(ssim_prev, 6) if ssim_prev is not None else None,
                "is_duplicate_prev": is_dup_prev,
                "duplicate_run_failed": False,
                "fail_reasons": fail_reasons,
                "passed": len(fail_reasons) == 0,
            }
        )

    # Evaluate consecutive duplicate runs inside `body` (intro & outro exempt)
    cur_pair_streak = 0
    cur_start_idx: int | None = None
    max_body_dup_pairs = 0
    body_dup_runs: list[tuple[int, int]] = []  # (start_frame_idx, end_frame_idx inclusive)

    def _flush_run(end_idx: int) -> None:
        nonlocal cur_pair_streak, cur_start_idx
        if cur_start_idx is not None and (cur_pair_streak + 1) >= DUP_RUN_FAIL_FRAMES:
            body_dup_runs.append((cur_start_idx, end_idx))
        cur_pair_streak = 0
        cur_start_idx = None

    for i in range(1, len(metrics)):
        both_body = metrics[i - 1]["segment"] == "body" and metrics[i]["segment"] == "body"
        if both_body and metrics[i]["is_duplicate_prev"]:
            if cur_pair_streak == 0:
                cur_start_idx = i - 1
            cur_pair_streak += 1
            max_body_dup_pairs = max(max_body_dup_pairs, cur_pair_streak)
        else:
            _flush_run(i - 1)
    _flush_run(len(metrics) - 1)

    has_body_frames = any(m["segment"] == "body" for m in metrics)
    if max_body_dup_pairs > 0:
        max_body_dup_run = max_body_dup_pairs + 1
    else:
        max_body_dup_run = 1 if has_body_frames else 0

    body_dup_fail = len(body_dup_runs) > 0
    for start_i, end_i in body_dup_runs:
        run_len = end_i - start_i + 1
        pair_len = run_len - 1
        failures.append(
            {
                "check": "duplicate_frames",
                "scope": f"frames_{start_i:02d}_{end_i:02d}",
                "start_frame": start_i,
                "end_frame": end_i,
                "run_frames": run_len,
                "run_pairs": pair_len,
                "code": "BODY_DUPLICATE_RUN",
                "message": (
                    f"Consecutive duplicate run in body: frames #{start_i:02d}..#{end_i:02d} "
                    f"({run_len} frames / {pair_len} pairs with SSIM > {DUPLICATE_SSIM_THRESH})."
                ),
            }
        )
        for j in range(start_i, end_i + 1):
            metrics[j]["duplicate_run_failed"] = True
            metrics[j]["fail_reasons"].append(f"DUP_RUN({run_len}f)")
            metrics[j]["passed"] = False

    if not frame_paths:
        overall_mean_y = 0.0
        min_y = 0.0
        max_y = 0.0
        rec_delta = 0.0
    else:
        overall_mean_y = float(np.mean(y_means))
        min_y = float(np.min(y_means))
        max_y = float(np.max(y_means))
        rec_delta = recommend_brightness_delta(
            overall_mean_y=overall_mean_y,
            min_y=min_y,
            max_y=max_y,
            has_low_fail=has_low_y_fail,
            has_high_fail=has_high_y_fail,
        )

    duplicate_frame_rate = (duplicate_pairs / total_pairs) if total_pairs > 0 else 0.0

    # Save annotated anomaly frames
    for fpath, m in zip(frame_paths, metrics):
        if not m["passed"]:
            tags = re.sub(r"[^A-Za-z0-9_]+", "_", "_".join(m["fail_reasons"])).strip("_")[:60]
            anom_name = f"frame_{m['frame_index'] + 1:03d}_{tags or 'fail'}.png"
            annotate_anomaly_frame(fpath, m, anomalies_dir / anom_name)

    summary = {
        "frame_count": len(frame_paths),
        "overall_mean_y": round(overall_mean_y, 2),
        "min_y": round(min_y, 2),
        "max_y": round(max_y, 2),
        "luminance_fail_frames": luminance_fail_frames,
        "black_border_frames": black_border_frames,
        "corner_text_frames": corner_text_frames,
        "duplicate_pairs": duplicate_pairs,
        "total_pairs": total_pairs,
        "duplicate_frame_rate": round(duplicate_frame_rate, 4),
        "max_body_duplicate_pairs": max_body_dup_pairs,
        "max_body_duplicate_run": max_body_dup_run,
        "body_duplicate_fail": body_dup_fail,
        "ffprobe_passed": bool(ffprobe_summary.get("ok", False)),
    }

    passed = len(failures) == 0

    contact_sheet_path = out_dir / "contact_sheet.png"
    build_contact_sheet(
        video_name=video_path.name,
        frame_paths=frame_paths,
        metrics=metrics,
        summary=summary,
        segment_bounds=segment_bounds,
        passed=passed,
        out_path=contact_sheet_path,
    )

    report_json_path = out_dir / "qa_report.json"
    report_md_path = out_dir / "qa_report.md"

    report: dict[str, Any] = {
        "passed": passed,
        "video": str(video_path.resolve()),
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "luminance_formula": LUMINANCE_FORMULA,
        "thresholds": {
            "luminance_range": [Y_MIN, Y_MAX],
            "black_border_strip_ratio": BORDER_STRIP_RATIO,
            "black_border_mean_y_lt": BORDER_MEAN_Y_THRESH,
            "black_border_std_y_lt": BORDER_STD_Y_THRESH,
            "corner_ratio": CORNER_RATIO,
            "corner_grad_threshold": CORNER_GRAD_THRESH,
            "corner_residual_threshold": CORNER_RESIDUAL_THRESH,
            "corner_edge_density_threshold": CORNER_EDGE_DENSITY_THRESH,
            "corner_blob_density_threshold": CORNER_BLOB_DENSITY_THRESH,
            "corner_high_edge_alone_threshold": CORNER_HIGH_EDGE_ALONE_THRESH,
            "duplicate_ssim_threshold": DUPLICATE_SSIM_THRESH,
            "body_duplicate_fail_min_frames": DUP_RUN_FAIL_FRAMES,
            "body_duplicate_fail_min_pairs": DUP_RUN_FAIL_FRAMES - 1,
        },
        "ffprobe_summary": ffprobe_summary,
        "segment_bounds": segment_bounds,
        "summary": summary,
        "recommended_brightness_delta": rec_delta,
        "metrics": metrics,
        "failures": failures,
        "artifacts": {
            "frames_dir": str(frames_dir.resolve()),
            "anomalies_dir": str(anomalies_dir.resolve()),
            "contact_sheet": str(contact_sheet_path.resolve()),
            "report_md": str(report_md_path.resolve()),
        },
    }

    report_json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_markdown_report(report, report_md_path)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Automated 1fps video QA gate checker.")
    parser.add_argument("--video", required=True, help="Path to input MP4 video.")
    parser.add_argument("--out", required=True, help="Output directory for QA report and artifacts.")
    parser.add_argument("--render-meta", default=None, help="Optional render_meta.json path.")
    parser.add_argument("--intro-end", type=float, default=None, help="Intro end timestamp (sec).")
    parser.add_argument("--outro-start", type=float, default=None, help="Outro start timestamp (sec).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    video_path = Path(args.video)
    out_dir = Path(args.out)
    render_meta = Path(args.render_meta) if args.render_meta else None

    try:
        report = analyze_video(
            video_path=video_path,
            out_dir=out_dir,
            render_meta_path=render_meta,
            intro_end_arg=args.intro_end,
            outro_start_arg=args.outro_start,
        )
    except Exception as exc:
        print(f"[QA ERROR] {exc}", file=sys.stderr)
        return 1

    sm = report["summary"]
    status = "PASS" if report["passed"] else "FAIL"
    print(
        f"[QA {status}] frames={sm['frame_count']} mean_Y={sm['overall_mean_y']:.2f} "
        f"(min={sm['min_y']:.2f}, max={sm['max_y']:.2f}) "
        f"black_border={sm['black_border_frames']} corner_text={sm['corner_text_frames']} "
        f"dup_rate={sm['duplicate_frame_rate'] * 100:.1f}% max_body_dup_run={sm['max_body_duplicate_run']} "
        f"rec_delta={report['recommended_brightness_delta']:+.4f} failures={len(report['failures'])}"
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
