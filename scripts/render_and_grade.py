#!/usr/bin/env python3
"""Render a 1080p30 school/major promo video in PIL + NumPy and grade with FFmpeg.

Pipeline:
1. Load data.json and preset JSON (with optional --overrides and --brightness-delta).
2. Synthesize a pleasant stereo ambient pad WAV track using pure numpy + wave.
3. Render 1920x1080 @ 30fps RGB frames directly into FFmpeg stdin -> 02_render/raw_1080p30.mp4.
4. Write 02_render/render_meta.json.
5. Run FFmpeg color grading (eq + colorbalance + curves) and audio loudnorm -> 03_graded/final_1080p30.mp4.
6. Extract mid-video frames from raw & final MP4 and stitch 03_graded/before_after_split.png.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

WIDTH = 1920
HEIGHT = 1080
FPS = 30

# Reduced resolution for silky-smooth vectorized atmospheric backgrounds
BG_W = 480
BG_H = 270

# Safe content box strictly inside outer 15% corners (x < 288 or x > 1632, y < 162 or y > 918)
SAFE_X0 = 310
SAFE_X1 = 1610
SAFE_Y0 = 180
SAFE_Y1 = 900
SAFE_CX = (SAFE_X0 + SAFE_X1) // 2
SAFE_CY = (SAFE_Y0 + SAFE_Y1) // 2

BOLD_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\arial.ttf",
]
REGULAR_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\arial.ttf",
]

_FONT_CACHE: dict[tuple[bool, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
_BG_GRID_X, _BG_GRID_Y = np.meshgrid(
    np.linspace(0.0, 1.0, BG_W, dtype=np.float32),
    np.linspace(0.0, 1.0, BG_H, dtype=np.float32),
)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    key = (bold, int(size))
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    candidates = BOLD_FONT_CANDIDATES if bold else REGULAR_FONT_CANDIDATES
    for path in candidates:
        if os.path.exists(path):
            try:
                font = ImageFont.truetype(path, int(size))
                _FONT_CACHE[key] = font
                return font
            except OSError:
                continue
    font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def ease_out_cubic(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    if t < 0.5:
        return 4.0 * t * t * t
    return 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def ease_out_back(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * ((t - 1.0) ** 3) + c1 * ((t - 1.0) ** 2)


def rgb_tuple(val: Any, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    if isinstance(val, (list, tuple)) and len(val) >= 3:
        return (
            int(clamp(float(val[0]), 0, 255)),
            int(clamp(float(val[1]), 0, 255)),
            int(clamp(float(val[2]), 0, 255)),
        )
    return fallback


def rgba(rgb: tuple[int, int, int], alpha: int | float) -> tuple[int, int, int, int]:
    return (rgb[0], rgb[1], rgb[2], int(clamp(alpha, 0, 255)))


def lerp_color(
    c1: tuple[int, int, int], c2: tuple[int, int, int], t: float
) -> tuple[int, int, int]:
    t = clamp(t, 0.0, 1.0)
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def luma_bt709(rgb: tuple[int, int, int]) -> float:
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def pick_contrast_text(
    bg_rgb: tuple[int, int, int],
    dark: tuple[int, int, int] = (20, 30, 48),
    light: tuple[int, int, int] = (250, 252, 255),
) -> tuple[int, int, int]:
    return dark if luma_bt709(bg_rgb) > 160.0 else light


def draw_over_bbox(
    base: Image.Image,
    bbox: tuple[int, int, int, int],
    draw_fn: Any,
) -> None:
    """Alpha-composite arbitrary RGBA vector shapes drawn inside bbox cleanly onto base."""
    x0 = max(0, int(math.floor(bbox[0])) - 4)
    y0 = max(0, int(math.floor(bbox[1])) - 4)
    x1 = min(base.width, int(math.ceil(bbox[2])) + 4)
    y1 = min(base.height, int(math.ceil(bbox[3])) + 4)
    if x1 <= x0 or y1 <= y0:
        return
    patch = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
    pd = ImageDraw.Draw(patch)
    draw_fn(pd, -x0, -y0)
    base.alpha_composite(patch, (x0, y0))


def measure_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> float:
    if not text:
        return 0.0
    try:
        return float(draw.textlength(text, font=font))
    except AttributeError:
        bbox = draw.textbbox((0, 0), text, font=font)
        return float(bbox[2] - bbox[0])


def tokenize_for_wrap(text: str) -> list[str]:
    """Split text into wrappable tokens: preserve ASCII words/numbers, split CJK chars."""
    tokens: list[str] = []
    pattern = re.compile(r"[A-Za-z0-9._%+/\-]+|\s+|.")
    for m in pattern.finditer(text):
        tokens.append(m.group(0))
    return tokens


_NO_LINE_START = set("）)】,.;:，。；：、】》」』！!？?%‰")


def _fix_orphan_punctuation(lines: list[str]) -> list[str]:
    """Prevent lines from starting with closing punctuation (simple CJK kinsoku)."""
    if len(lines) <= 1:
        return lines
    fixed = list(lines)
    for i in range(1, len(fixed)):
        while fixed[i] and fixed[i][0] in _NO_LINE_START and len(fixed[i - 1]) > 1:
            # Move closing punctuation back onto the previous line directly
            # if it's just 1-2 chars or pull it up with previous trailing char
            fixed[i - 1] += fixed[i][0]
            fixed[i] = fixed[i][1:].lstrip()
    return [ln for ln in fixed if ln]


def wrap_text_px(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: float,
    max_lines: int | None = None,
) -> list[str]:
    """Wrap Chinese/English mixed text strictly by pixel width with CJK orphan protection."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return []

    paragraphs = cleaned.splitlines()
    lines: list[str] = []

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        tokens = tokenize_for_wrap(para)
        para_lines: list[str] = []
        current = ""
        for tok in tokens:
            if not current and tok.isspace():
                continue
            candidate = current + tok
            if measure_text(draw, candidate, font) <= max_width:
                current = candidate
            else:
                if current.strip():
                    # If next token is closing punctuation, keep it attached if barely overflowing
                    if len(tok) == 1 and tok in _NO_LINE_START and measure_text(draw, candidate, font) <= max_width * 1.10:
                        current = candidate
                        continue
                    para_lines.append(current.rstrip())
                    current = "" if tok.isspace() else tok
                    # If single token alone is wider than max_width, split by character
                    while current and measure_text(draw, current, font) > max_width:
                        cut = 1
                        while cut < len(current) and measure_text(draw, current[: cut + 1], font) <= max_width:
                            cut += 1
                        para_lines.append(current[:cut])
                        current = current[cut:]
                else:
                    # First token on empty line exceeds max_width: split by char
                    chunk = tok
                    while chunk and measure_text(draw, chunk, font) > max_width:
                        cut = 1
                        while cut < len(chunk) and measure_text(draw, chunk[: cut + 1], font) <= max_width:
                            cut += 1
                        para_lines.append(chunk[:cut])
                        chunk = chunk[cut:]
                    current = chunk
        if current.strip():
            para_lines.append(current.rstrip())
        lines.extend(_fix_orphan_punctuation(para_lines))

    if max_lines is not None and len(lines) > max_lines:
        kept = lines[:max_lines]
        last = kept[-1]
        ellipsis = "…"
        while last and measure_text(draw, last + ellipsis, font) > max_width:
            last = last[:-1]
        kept[-1] = (last.rstrip() + ellipsis) if last else ellipsis
        return kept

    return lines


def fit_text_block(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: float,
    max_height: float,
    start_size: int,
    min_size: int,
    bold: bool = False,
    max_lines: int = 3,
    line_spacing: float = 1.28,
) -> tuple[ImageFont.ImageFont, list[str], int]:
    """Shrink font size until wrapped text fits both width and height."""
    for size in range(int(start_size), int(min_size) - 1, -2):
        font = load_font(size, bold=bold)
        lines = wrap_text_px(draw, text, font, max_width, max_lines=None)
        if not lines:
            return font, [], size
        total_h = len(lines) * size * line_spacing
        if len(lines) <= max_lines and total_h <= max_height:
            return font, lines, size
    font = load_font(min_size, bold=bold)
    lines = wrap_text_px(draw, text, font, max_width, max_lines=max_lines)
    return font, lines, int(min_size)


def draw_centered_lines(
    draw: ImageDraw.ImageDraw,
    cx: float,
    y_top: float,
    lines: list[str],
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int, int],
    line_height: float,
) -> float:
    y = y_top
    for line in lines:
        w = measure_text(draw, line, font)
        draw.text((cx - w / 2.0, y), line, font=font, fill=fill)
        y += line_height
    return y


def draw_left_lines(
    draw: ImageDraw.ImageDraw,
    x: float,
    y_top: float,
    lines: list[str],
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int, int],
    line_height: float,
) -> float:
    y = y_top
    for line in lines:
        draw.text((x, y), line, font=font, fill=fill)
        y += line_height
    return y


_SHADOW_CACHE: dict[tuple[int, int, int, int, int], Image.Image] = {}


def draw_soft_shadow(
    base: Image.Image,
    box: tuple[int, int, int, int],
    radius: int,
    alpha: int = 58,
    blur: int = 20,
    offset_y: int = 12,
    color: tuple[int, int, int] = (10, 20, 38),
) -> None:
    alpha_i = int(clamp(alpha, 0, 255))
    if alpha_i <= 0:
        return
    x0, y0, x1, y1 = box
    cw = max(1, x1 - x0)
    ch = max(1, y1 - y0)
    pad = blur * 2 + abs(offset_y) + 4
    cache_key = (cw, ch, radius, blur, offset_y)
    mask = _SHADOW_CACHE.get(cache_key)
    if mask is None:
        w = cw + pad * 2
        h = ch + pad * 2
        # Compute blur at half resolution for ultra-fast silky smooth shadows
        sw = max(1, w // 2)
        sh = max(1, h // 2)
        small = Image.new("L", (sw, sh), 0)
        sd = ImageDraw.Draw(small)
        sd.rounded_rectangle(
            (pad // 2, (pad + offset_y) // 2, (pad + cw) // 2, (pad + ch + offset_y) // 2),
            radius=max(1, radius // 2),
            fill=255,
        )
        small = small.filter(ImageFilter.GaussianBlur(radius=max(1.0, blur / 2.0)))
        mask = small.resize((w, h), Image.Resampling.BILINEAR)
        if len(_SHADOW_CACHE) > 24:
            _SHADOW_CACHE.clear()
        _SHADOW_CACHE[cache_key] = mask
    if alpha_i < 255:
        scaled_mask = mask.point(lambda p: (p * alpha_i) // 255)
    else:
        scaled_mask = mask
    shadow = Image.new("RGBA", mask.size, (*color, 0))
    shadow.putalpha(scaled_mask)
    base.alpha_composite(shadow, (x0 - pad, y0 - pad))


def apply_diagonal_shimmer(
    overlay: Image.Image,
    box: tuple[int, int, int, int],
    radius: int,
    phase: float,
    color: tuple[int, int, int] = (255, 255, 255),
    max_alpha: int = 38,
    width_ratio: float = 0.22,
) -> None:
    """Clip a soft animated diagonal sheen sweep inside a rounded card box."""
    x0, y0, x1, y1 = box
    cw = max(1, x1 - x0)
    ch = max(1, y1 - y0)

    # Phase wraps smoothly across card width
    pos = (phase % 1.0) * 1.8 - 0.4
    u = np.linspace(0.0, 1.0, max(1, cw // 4), dtype=np.float32)
    v = np.linspace(0.0, 1.0, max(1, ch // 4), dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    coord = uu * 0.85 + vv * 0.25
    band = np.exp(-((coord - pos) / width_ratio) ** 2)
    arr_a = np.clip(band * max_alpha, 0, 255).astype(np.uint8)
    sheen_small = Image.fromarray(arr_a, mode="L").resize((cw, ch), Image.Resampling.BILINEAR)

    mask = Image.new("L", (cw, ch), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle((0, 0, cw - 1, ch - 1), radius=radius, fill=255)
    # Multiply sheen alpha with rounded-rect mask
    final_a = Image.fromarray(
        ((np.asarray(sheen_small, dtype=np.uint16) * np.asarray(mask, dtype=np.uint16)) // 255).astype(
            np.uint8
        ),
        mode="L",
    )
    sheen = Image.new("RGBA", (cw, ch), (*color, 0))
    sheen.putalpha(final_a)
    overlay.alpha_composite(sheen, (x0, y0))


def parse_metric_number(raw_val: str) -> tuple[str, float, str, int, bool] | None:
    """Extract prefix, numeric value, suffix, decimals, and comma-formatting flag."""
    s = str(raw_val or "").strip()
    m = re.search(r"(?<![A-Za-z0-9.])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?", s)
    if not m:
        return None
    # Skip if it looks like a year range or fraction like "2024-2025" or "1/5"
    if re.search(r"\d\s*[-–/]\s*\d", s):
        return None
    num_str = m.group(1)
    dec_str = m.group(2) or ""
    use_commas = "," in num_str
    value = float(num_str.replace(",", "") + (("." + dec_str) if dec_str else ""))
    prefix = s[: m.start()]
    suffix = s[m.end() :]
    return prefix, value, suffix, len(dec_str), use_commas


def format_animated_metric(raw_val: str, progress: float) -> str:
    parsed = parse_metric_number(raw_val)
    if parsed is None:
        return str(raw_val)
    prefix, target, suffix, decimals, use_commas = parsed
    cur = target * clamp(progress, 0.0, 1.0)
    if decimals > 0:
        formatted = f"{cur:,.{decimals}f}" if use_commas else f"{cur:.{decimals}f}"
    else:
        rounded = int(round(cur))
        formatted = f"{rounded:,}" if use_commas else f"{rounded}"
    return f"{prefix}{formatted}{suffix}"


def clean_domain(url: str) -> str:
    if not url:
        return ""
    try:
        parsed = urlparse(url)
        host = parsed.netloc or parsed.path.split("/")[0]
        return host.lower().removeprefix("www.")
    except Exception:
        return ""


def merge_preset(base_preset: dict[str, Any], overrides: dict[str, Any] | None, brightness_delta: float) -> dict[str, Any]:
    eq = dict(base_preset.get("eq", {}))
    cb = dict(base_preset.get("colorbalance", {}))
    palette = dict(base_preset.get("palette", {}))
    curves = str(base_preset.get("curves", "all='0/0.04 0.5/0.55 1/0.98'"))

    if overrides:
        if isinstance(overrides.get("eq"), dict):
            eq.update(overrides["eq"])
        if isinstance(overrides.get("colorbalance"), dict):
            cb.update(overrides["colorbalance"])
        if isinstance(overrides.get("curves"), str) and overrides["curves"].strip():
            curves = overrides["curves"].strip()
        if isinstance(overrides.get("palette"), dict):
            palette.update(overrides["palette"])

    # Defaults for eq keys
    eq_norm = {
        "brightness": float(clamp(float(eq.get("brightness", 0.0)) + float(brightness_delta), -0.5, 0.5)),
        "contrast": float(clamp(float(eq.get("contrast", 1.0)), 0.1, 3.0)),
        "saturation": float(clamp(float(eq.get("saturation", 1.0)), 0.0, 3.0)),
        "gamma": float(clamp(float(eq.get("gamma", 1.0)), 0.1, 5.0)),
    }

    cb_keys = ("rs", "gs", "bs", "rm", "gm", "bm", "rh", "gh", "bh")
    cb_norm = {k: float(clamp(float(cb.get(k, 0.0)), -1.0, 1.0)) for k in cb_keys}

    pal_norm = {
        "bg_top": rgb_tuple(palette.get("bg_top"), (28, 56, 102)),
        "bg_bottom": rgb_tuple(palette.get("bg_bottom"), (68, 128, 188)),
        "accent": rgb_tuple(palette.get("accent"), (64, 212, 255)),
        "accent_secondary": rgb_tuple(palette.get("accent_secondary"), (125, 240, 220)),
        "card_bg": rgb_tuple(palette.get("card_bg"), (255, 255, 255)),
        "card_alpha": int(clamp(float(palette.get("card_alpha", 232)), 120, 255)),
        "text_primary": rgb_tuple(palette.get("text_primary"), (20, 36, 68)),
        "text_on_dark": rgb_tuple(palette.get("text_on_dark"), (248, 252, 255)),
        "text_muted": rgb_tuple(palette.get("text_muted"), (82, 108, 145)),
        "glow": rgb_tuple(palette.get("glow"), (120, 200, 255)),
    }

    return {
        "name": str(base_preset.get("name", "custom")),
        "eq": eq_norm,
        "colorbalance": cb_norm,
        "curves": curves,
        "palette": pal_norm,
    }


def generate_ambient_wav(
    wav_path: Path,
    duration_sec: float,
    intro_end_sec: float,
    outro_start_sec: float,
    sample_rate: int = 44100,
) -> None:
    """Synthesize a warm, gentle stereo ambient chord pad matching exact video duration."""
    num_samples = max(1, int(round(duration_sec * sample_rate)))
    t = np.arange(num_samples, dtype=np.float64) / sample_rate

    # Warm major-9th / suspended chords (Hz): Fmaj9 -> Cmaj9 -> G6 -> Am9
    chords = [
        [174.61, 220.00, 261.63, 329.63, 392.00],  # Fmaj9
        [130.81, 196.00, 246.94, 293.66, 329.63],  # Cmaj9
        [196.00, 246.94, 293.66, 329.63, 392.00],  # G6
        [220.00, 261.63, 329.63, 392.00, 493.88],  # Am9
    ]

    chord_len = max(2.2, min(4.5, duration_sec / max(2.0, min(4.0, round(duration_sec / 3.0)))))
    left = np.zeros(num_samples, dtype=np.float64)
    right = np.zeros(num_samples, dtype=np.float64)

    # Accumulate overlapping crossfaded chords
    fade_len = min(1.0, chord_len * 0.42)
    step = chord_len
    n_chords = int(math.ceil(duration_sec / step)) + 1

    for idx in range(n_chords):
        start_t = idx * step - fade_len * 0.5
        end_t = start_t + step + fade_len
        i0 = max(0, int(start_t * sample_rate))
        i1 = min(num_samples, int(end_t * sample_rate))
        if i1 <= i0:
            continue
        seg_t = t[i0:i1]
        local = seg_t - start_t
        env = np.ones_like(local)
        in_mask = local < fade_len
        if np.any(in_mask):
            env[in_mask] = 0.5 - 0.5 * np.cos(np.pi * np.clip(local[in_mask] / fade_len, 0.0, 1.0))
        out_mask = local > (end_t - start_t - fade_len)
        if np.any(out_mask):
            rem = (end_t - start_t) - local[out_mask]
            env[out_mask] = 0.5 - 0.5 * np.cos(np.pi * np.clip(rem / fade_len, 0.0, 1.0))

        freqs = chords[idx % len(chords)]
        seg_l = np.zeros_like(seg_t)
        seg_r = np.zeros_like(seg_t)
        for fi, f in enumerate(freqs):
            weight = 1.0 / (1.0 + fi * 0.38)
            detune = 0.35 + fi * 0.11
            phase_l = (idx * 0.7 + fi * 1.1)
            phase_r = phase_l + 0.55
            # Fundamental + soft 2nd harmonic
            tone_l = np.sin(2.0 * np.pi * (f - detune * 0.5) * seg_t + phase_l)
            tone_l += 0.18 * np.sin(2.0 * np.pi * f * 2.0 * seg_t + phase_l * 0.5)
            tone_r = np.sin(2.0 * np.pi * (f + detune * 0.5) * seg_t + phase_r)
            tone_r += 0.18 * np.sin(2.0 * np.pi * f * 2.0 * seg_t + phase_r * 0.5)
            seg_l += weight * tone_l
            seg_r += weight * tone_r

        left[i0:i1] += env * seg_l
        right[i0:i1] += env * seg_r

    # Subtle breathing LFO modulation
    lfo_l = 0.88 + 0.12 * np.sin(2.0 * np.pi * 0.19 * t)
    lfo_r = 0.88 + 0.12 * np.sin(2.0 * np.pi * 0.21 * t + 0.9)
    left *= lfo_l
    right *= lfo_r

    # Soft harmonic bell chime at intro, body start, and outro start
    for cue_t, freq in [(0.15, 523.25), (intro_end_sec, 659.25), (outro_start_sec, 587.33)]:
        if 0.0 <= cue_t < duration_sec - 0.1:
            dt = t - cue_t
            active = dt >= 0.0
            chime = np.zeros_like(t)
            chime[active] = (
                np.exp(-dt[active] * 2.2)
                * (1.0 - np.exp(-dt[active] * 60.0))
                * (0.65 * np.sin(2.0 * np.pi * freq * dt[active]) + 0.22 * np.sin(2.0 * np.pi * freq * 1.5 * dt[active]))
            )
            left += chime * 0.35
            right += chime * 0.32

    # Gentle master fade in/out
    fade_in = min(0.6, duration_sec * 0.15)
    fade_out = min(0.9, duration_sec * 0.20)
    master = np.ones(num_samples, dtype=np.float64)
    if fade_in > 0:
        fi_n = max(1, int(fade_in * sample_rate))
        master[:fi_n] *= np.linspace(0.0, 1.0, fi_n) ** 1.2
    if fade_out > 0:
        fo_n = max(1, int(fade_out * sample_rate))
        master[-fo_n:] *= np.linspace(1.0, 0.0, fo_n) ** 1.5

    left *= master
    right *= master

    peak = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))), 1e-6)
    target_peak = 0.28
    left = np.clip(left / peak * target_peak, -0.98, 0.98)
    right = np.clip(right / peak * target_peak, -0.98, 0.98)

    stereo = np.stack([left, right], axis=1)
    pcm = (stereo * 32767.0).astype("<i2")

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


class PromoRenderer:
    def __init__(
        self,
        data: dict[str, Any],
        preset: dict[str, Any],
        total_frames: int,
        intro_frames: int,
        body_frames: int,
        outro_frames: int,
    ) -> None:
        self.data = data
        self.preset = preset
        self.pal = preset["palette"]
        self.total_frames = total_frames
        self.duration_sec = total_frames / FPS
        self.intro_frames = intro_frames
        self.body_frames = body_frames
        self.outro_frames = outro_frames

        self.school_name = str(data.get("school_name", "示范高校")).strip()
        self.major_name = str(data.get("major_name", "重点专业")).strip()
        self.tagline = str(data.get("tagline", "卓越育人 · 创新引领")).strip()
        self.source_domain = clean_domain(str(data.get("source_url", "")))
        self.metrics = list(data.get("metrics") or [])
        self.awards = list(data.get("awards") or [])

        # Dynamic body split: Core Metrics ~42%, Awards ~58%
        if self.metrics and self.awards:
            self.metrics_frames = max(1, int(round(self.body_frames * 0.42)))
            self.awards_frames = max(1, self.body_frames - self.metrics_frames)
        elif self.metrics:
            self.metrics_frames = self.body_frames
            self.awards_frames = 0
        else:
            self.metrics_frames = 0
            self.awards_frames = self.body_frames

        self.metrics_end_frame = self.intro_frames + self.metrics_frames
        self.outro_start_frame = self.intro_frames + self.body_frames

        # Keep preset luminance well-balanced so graded mean Y lands comfortably in [95, 165]
        bg_mid_y = 0.5 * (luma_bt709(self.pal["bg_top"]) + luma_bt709(self.pal["bg_bottom"]))
        eq_b = preset["eq"]["brightness"]
        eq_g = preset["eq"]["gamma"]
        # Estimate curves midtone lift from preset curves string (e.g. 0.5/0.56 -> +0.06)
        m_mid = re.search(r"0\.5\s*/\s*([0-9.]+)", str(preset.get("curves", "")))
        curve_lift = (float(m_mid.group(1)) - 0.5) if m_mid else 0.04
        # Gentle adaptive gain compensating grading lift so all presets sit around graded Y ~ 130-156
        self.glow_strength = clamp(
            0.52 - (bg_mid_y - 72.0) / 170.0 - max(0.0, eq_g - 1.05) * 0.7 - max(0.0, eq_b) * 1.4 - curve_lift * 1.2,
            0.18,
            0.52,
        )
        self.bg_shade = clamp(
            0.84 - max(0.0, (bg_mid_y - 72.0) / 190.0) - max(0.0, eq_b) * 1.5 - max(0.0, curve_lift - 0.03) * 1.8,
            0.54,
            0.88,
        )
        self.card_alpha_effective = int(clamp(self.pal["card_alpha"] - (16 if bg_mid_y > 95 else 6), 210, 236))

        # High-contrast accent colors for text & solid pills on bright cards
        accent = self.pal["accent"]
        self.accent_on_card = accent if luma_bt709(accent) < 120 else lerp_color(accent, self.pal["text_primary"], 0.54)
        self.accent2_on_card = (
            self.pal["accent_secondary"]
            if luma_bt709(self.pal["accent_secondary"]) < 120
            else lerp_color(self.pal["accent_secondary"], self.pal["text_primary"], 0.54)
        )

        # Precompute normalized float32 colors for fast background synthesis
        self.c_bg_top = np.array(self.pal["bg_top"], dtype=np.float32) * self.bg_shade
        self.c_bg_bot = np.array(self.pal["bg_bottom"], dtype=np.float32) * self.bg_shade
        self.c_accent = np.array(self.pal["accent"], dtype=np.float32)
        self.c_accent2 = np.array(self.pal["accent_secondary"], dtype=np.float32)
        self.c_glow = np.array(self.pal["glow"], dtype=np.float32)

        # Precompute awards pagination
        self.award_pages = self._build_award_pages()

        # Reusable light canvas for shadow/card compositing checks
        self._dummy_draw = ImageDraw.Draw(Image.new("RGBA", (16, 16)))

    def _build_award_pages(self) -> list[list[dict[str, Any]]]:
        n = len(self.awards)
        if n == 0:
            return []
        awards_sec = self.awards_frames / FPS
        if n == 1:
            per_page = 1
        elif awards_sec >= n * 2.4 and n <= 6:
            per_page = 1
        elif awards_sec >= math.ceil(n / 2) * 1.1:
            per_page = 2
        elif awards_sec >= math.ceil(n / 3) * 0.9:
            per_page = 3
        else:
            per_page = min(4, n)
        return [self.awards[i : i + per_page] for i in range(0, n, per_page)]

    def render_background(self, t_sec: float) -> Image.Image:
        """Render full-bleed smooth animated gradient + moving orbs + sweeping beam + wave ribbons."""
        x = _BG_GRID_X
        y = _BG_GRID_Y

        # Slowly oscillating diagonal gradient axis (keeps smooth tonal variation every second)
        angle = 0.55 + 0.35 * math.sin(t_sec * 0.55)
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        grad_t = (x - 0.5) * cos_a + (y - 0.5) * sin_a + 0.5
        # Subtle breathing shift
        grad_t = np.clip(grad_t + 0.08 * math.sin(t_sec * 0.85), 0.0, 1.0)

        # Slight smooth palette breath so consecutive 1fps frames always shift cleanly
        shift_mix = 0.5 + 0.5 * math.sin(t_sec * 0.72)
        top_c = self.c_bg_top * (0.94 + 0.12 * shift_mix)
        bot_c = self.c_bg_bot * (1.04 - 0.08 * shift_mix)

        img = top_c[None, None, :] * (1.0 - grad_t[..., None]) + bot_c[None, None, :] * grad_t[..., None]

        # 3 large soft drifting glow orbs (low spatial frequency -> never triggers corner edge QA!)
        orbs = [
            (0.24 + 0.24 * math.sin(t_sec * 0.78 + 0.2), 0.28 + 0.18 * math.cos(t_sec * 0.62), 0.42, self.c_glow, 0.34),
            (0.76 + 0.22 * math.cos(t_sec * 0.68 + 1.1), 0.66 + 0.20 * math.sin(t_sec * 0.74 + 0.4), 0.46, self.c_accent, 0.26),
            (0.50 + 0.30 * math.sin(t_sec * 0.52 + 2.4), 0.46 + 0.22 * math.cos(t_sec * 0.86 + 1.6), 0.38, self.c_accent2, 0.22),
        ]
        for ox, oy, rad, col, strength in orbs:
            d2 = ((x - ox) * 1.35) ** 2 + ((y - oy) * 0.95) ** 2
            orb = np.exp(-d2 / (rad * rad)) * (strength * self.glow_strength)
            img += orb[..., None] * col[None, None, :] * 0.72

        # Soft wide diagonal sweeping light beam traversing left -> right continuously
        beam_pos = ((t_sec * 0.36) % 1.9) - 0.45
        beam_coord = x * 0.82 + y * 0.28
        beam = np.exp(-((beam_coord - beam_pos) / 0.18) ** 2) * (0.20 * self.glow_strength)
        img += beam[..., None] * (235.0 - img * 0.35)

        # Two wide, ultra-soft undulating sine-wave ribbons across mid/lower canvas
        for idx, (amp, freq, speed, y0, thick, col, alpha_w) in enumerate([
            (0.065, 4.6, 1.35, 0.62, 0.085, self.c_accent, 0.20),
            (0.055, 5.4, -1.10, 0.71, 0.075, self.c_accent2, 0.17),
        ]):
            wave_y = y0 + amp * np.sin(x * freq + t_sec * speed + idx * 1.7)
            ribbon = np.exp(-((y - wave_y) / thick) ** 2)
            # Soft horizontal fade so corners stay spotless
            edge_fade = np.clip(np.sin(np.clip(x, 0.0, 1.0) * np.pi), 0.0, 1.0) ** 1.25
            ribbon_a = ribbon * edge_fade * (alpha_w * self.glow_strength)
            img += ribbon_a[..., None] * (col[None, None, :] - img * 0.25)

        # Subtle center luminosity lift (keeps safe box radiant and outer corners rich)
        center_lift = np.exp(-(((x - 0.5) / 0.48) ** 2 + ((y - 0.5) / 0.45) ** 2))
        img += center_lift[..., None] * (12.0 * self.glow_strength)

        arr = np.clip(img, 8.0, 248.0).astype(np.uint8)
        bg = Image.fromarray(arr, mode="RGB").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
        return bg.convert("RGBA")

    def _draw_progress_bar(
        self,
        frame_rgba: Image.Image,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        progress: float,
        t_sec: float,
    ) -> None:
        r = max(2, (y1 - y0) // 2)
        fill_w = max(r * 2, int((x1 - x0) * clamp(progress, 0.0, 1.0)))
        fx1 = min(x1, x0 + fill_w)
        bar_col = lerp_color(self.pal["accent"], self.pal["accent_secondary"], 0.5 + 0.5 * math.sin(t_sec * 1.6))

        def _draw_track(d: ImageDraw.ImageDraw, ox: int, oy: int) -> None:
            d.rounded_rectangle((x0 + ox, y0 + oy, x1 + ox, y1 + oy), radius=r, fill=rgba(self.pal["text_on_dark"], 82))

        def _draw_fill(d: ImageDraw.ImageDraw, ox: int, oy: int) -> None:
            d.rounded_rectangle((x0 + ox, y0 + oy, fx1 + ox, y1 + oy), radius=r, fill=rgba(bar_col, 242))

        draw_over_bbox(frame_rgba, (x0, y0, x1, y1), _draw_track)
        draw_over_bbox(frame_rgba, (x0, y0, fx1, y1), _draw_fill)

    def _render_intro(self, frame_rgba: Image.Image, local_idx: int, t_sec: float) -> None:
        p = local_idx / max(1, self.intro_frames - 1) if self.intro_frames > 1 else 1.0
        enter = ease_out_cubic(p / 0.42)
        exit_fade = 1.0 - ease_in_out_cubic((p - 0.86) / 0.14) if p > 0.86 else 1.0
        alpha_scale = clamp(0.28 + 0.72 * enter, 0.0, 1.0) * clamp(0.35 + 0.65 * exit_fade, 0.0, 1.0)

        # Gentle floating drift + breathing soft ring behind hero card (strictly inside safe area)
        float_y = int(round((1.0 - enter) * 34 + math.sin(t_sec * 1.8) * 6.0))
        overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)

        # Concentric soft accent rings behind card (kept inside safe box!)
        ring_pulse = 1.0 + 0.05 * math.sin(t_sec * 2.1)
        for r_base, a_val, col in [
            (315, 36, self.pal["accent"]),
            (270, 48, self.pal["accent_secondary"]),
        ]:
            rx = int(r_base * 1.48 * ring_pulse)
            ry = int(r_base * 0.96 * ring_pulse)
            bbox = (
                max(SAFE_X0 + 8, SAFE_CX - rx),
                max(SAFE_Y0 + 8, SAFE_CY - ry),
                min(SAFE_X1 - 8, SAFE_CX + rx),
                min(SAFE_Y1 - 8, SAFE_CY + ry),
            )
            od.ellipse(bbox, outline=rgba(col, a_val * alpha_scale), width=3)

        # Hero frosted bright card strictly inside safe box
        card_box = (380, 245 + float_y, 1540, 825 + float_y)
        draw_soft_shadow(overlay, card_box, radius=30, alpha=int(62 * alpha_scale), blur=26, offset_y=16)
        od.rounded_rectangle(
            card_box,
            radius=30,
            fill=rgba(self.pal["card_bg"], self.card_alpha_effective * alpha_scale),
            outline=rgba((255, 255, 255), 170 * alpha_scale),
            width=2,
        )
        # Composite rings + card + shadow FIRST, then shimmer, then crisp foreground details
        frame_rgba.alpha_composite(overlay)
        apply_diagonal_shimmer(frame_rgba, card_box, radius=30, phase=t_sec * 0.45, max_alpha=int(34 * alpha_scale))

        fg = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        od = ImageDraw.Draw(fg)

        # Top crisp accent ribbon inside card
        ribbon_h = 8
        od.rounded_rectangle(
            (card_box[0] + 24, card_box[1], card_box[2] - 24, card_box[1] + ribbon_h),
            radius=4,
            fill=rgba(lerp_color(self.pal["accent"], self.pal["accent_secondary"], 0.5 + 0.5 * math.sin(t_sec * 1.5)), 235 * alpha_scale),
        )

        # Top pill badge inside card
        pill_text = "学校风采 · 专业巡礼"
        pill_font = load_font(24, bold=True)
        pill_w = int(measure_text(od, pill_text, pill_font)) + 56
        pill_x0 = SAFE_CX - pill_w // 2
        pill_y0 = card_box[1] + 58
        pill_bg = self.accent_on_card
        od.rounded_rectangle(
            (pill_x0, pill_y0, pill_x0 + pill_w, pill_y0 + 48),
            radius=24,
            fill=rgba(pill_bg, 238 * alpha_scale),
        )
        pill_fg = pick_contrast_text(pill_bg, self.pal["text_primary"], (250, 252, 255))
        draw_centered_lines(od, SAFE_CX, pill_y0 + 9, [pill_text], pill_font, rgba(pill_fg, 255 * alpha_scale), 30)

        # School Name (hero title)
        inner_w = (card_box[2] - card_box[0]) - 130
        s_font, s_lines, s_size = fit_text_block(
            od, self.school_name, inner_w, 150, start_size=76, min_size=46, bold=True, max_lines=2, line_spacing=1.18
        )
        y_cur = draw_centered_lines(
            od, SAFE_CX, pill_y0 + 78, s_lines, s_font, rgba(self.pal["text_primary"], 255 * alpha_scale), s_size * 1.18
        )

        # Expanding accent divider line
        div_half = int(260 * ease_out_cubic(clamp(p / 0.55, 0.0, 1.0)))
        div_y = int(y_cur + 18)
        if div_half > 8:
            od.rounded_rectangle(
                (SAFE_CX - div_half, div_y, SAFE_CX + div_half, div_y + 5),
                radius=3,
                fill=rgba(self.accent_on_card, 230 * alpha_scale),
            )

        # Major Name
        m_font, m_lines, m_size = fit_text_block(
            od, self.major_name, inner_w, 120, start_size=46, min_size=28, bold=True, max_lines=2, line_spacing=1.24
        )
        y_cur = draw_centered_lines(
            od, SAFE_CX, div_y + 28, m_lines, m_font, rgba(self.accent_on_card, 255 * alpha_scale), m_size * 1.24
        )

        # Tagline
        rem_h = max(60, (card_box[3] - 64) - (y_cur + 18))
        t_font, t_lines, t_size = fit_text_block(
            od, self.tagline, inner_w - 40, rem_h, start_size=28, min_size=20, bold=False, max_lines=2, line_spacing=1.35
        )
        draw_centered_lines(
            od, SAFE_CX, y_cur + 22, t_lines, t_font, rgba(self.pal["text_muted"], 245 * alpha_scale), t_size * 1.35
        )

        # Subtle bottom progress glow inside card
        bar_w = int(340 + 180 * math.sin(t_sec * 1.4))
        od.rounded_rectangle(
            (SAFE_CX - bar_w // 2, card_box[3] - 28, SAFE_CX + bar_w // 2, card_box[3] - 22),
            radius=3,
            fill=rgba(self.accent2_on_card, 195 * alpha_scale),
        )

        frame_rgba.alpha_composite(fg)

    def _render_metrics(self, frame_rgba: Image.Image, local_idx: int, t_sec: float) -> None:
        p = local_idx / max(1, self.metrics_frames - 1) if self.metrics_frames > 1 else 1.0
        overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)

        # Header strictly inside safe box [310..1610, 180..900]
        hdr_title = "核心指标 · 学科实力"
        hdr_font = load_font(46, bold=True)
        hdr_sub = f"{self.school_name}  ·  {self.major_name}"
        sub_font, sub_lines, _ = fit_text_block(
            od, hdr_sub, 1140, 42, start_size=24, min_size=18, bold=False, max_lines=1
        )
        title_enter = ease_out_cubic(p / 0.25)
        ty = int(188 + (1.0 - title_enter) * 18)
        draw_centered_lines(od, SAFE_CX, ty, [hdr_title], hdr_font, rgba(self.pal["text_on_dark"], 255), 54)
        # Animated underline
        ul_half = int(120 + 60 * math.sin(t_sec * 1.4) + 70 * title_enter)
        od.rounded_rectangle(
            (SAFE_CX - ul_half, ty + 58, SAFE_CX + ul_half, ty + 64),
            radius=3,
            fill=rgba(self.pal["accent"], 235),
        )
        if sub_lines:
            draw_centered_lines(od, SAFE_CX, ty + 74, sub_lines, sub_font, rgba(self.pal["text_on_dark"], 210), 30)

        # Display up to 4 cards symmetrically inside [340..1580, 316..816]
        items = self.metrics[:4]
        n = len(items)
        grid_x0, grid_x1 = 345, 1575
        grid_y0, grid_y1 = 316, 818
        gap_x, gap_y = 44, 34

        if n == 1:
            positions = [(grid_x0 + 180, grid_y0 + 100, grid_x1 - 180, grid_y1 - 100)]
        elif n == 2:
            cw = (grid_x1 - grid_x0 - gap_x) // 2
            positions = [
                (grid_x0, grid_y0 + 95, grid_x0 + cw, grid_y1 - 95),
                (grid_x0 + cw + gap_x, grid_y0 + 95, grid_x1, grid_y1 - 95),
            ]
        elif n == 3:
            cw = (grid_x1 - grid_x0 - gap_x * 2) // 3
            positions = [
                (grid_x0 + i * (cw + gap_x), grid_y0 + 90, grid_x0 + i * (cw + gap_x) + cw, grid_y1 - 90)
                for i in range(3)
            ]
        else:
            cw = (grid_x1 - grid_x0 - gap_x) // 2
            ch = (grid_y1 - grid_y0 - gap_y) // 2
            positions = [
                (grid_x0, grid_y0, grid_x0 + cw, grid_y0 + ch),
                (grid_x0 + cw + gap_x, grid_y0, grid_x1, grid_y0 + ch),
                (grid_x0, grid_y0 + ch + gap_y, grid_x0 + cw, grid_y1),
                (grid_x0 + cw + gap_x, grid_y0 + ch + gap_y, grid_x1, grid_y1),
            ]

        for i, item in enumerate(items):
            stagger_start = i * 0.08
            local_enter = ease_out_back((p - stagger_start) / 0.36)
            count_prog = ease_out_cubic((p - stagger_start) / 0.56)
            alpha_card = clamp((p - stagger_start) / 0.22, 0.25, 1.0)
            bob = math.sin(t_sec * 2.1 + i * 1.15) * 6.0
            dy = int(round((1.0 - clamp(local_enter, 0.0, 1.12)) * 28 + bob))

            bx0, by0, bx1, by1 = positions[i]
            card_box = (bx0, by0 + dy, bx1, by1 + dy)
            cw_i = bx1 - bx0
            ch_i = by1 - by0

            draw_soft_shadow(overlay, card_box, radius=24, alpha=int(52 * alpha_card), blur=20, offset_y=12)
            od.rounded_rectangle(
                card_box,
                radius=24,
                fill=rgba(self.pal["card_bg"], self.card_alpha_effective * alpha_card),
                outline=rgba((255, 255, 255), 175 * alpha_card),
                width=2,
            )
            # Composite card + shadow first, then shimmer, then track tint, then crisp foreground
            frame_rgba.alpha_composite(overlay)
            overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
            od = ImageDraw.Draw(overlay)

            apply_diagonal_shimmer(
                frame_rgba, card_box, radius=24, phase=t_sec * 0.42 + i * 0.27, max_alpha=int(30 * alpha_card)
            )

            accent_c = self.accent_on_card if i % 2 == 0 else self.accent2_on_card
            # Left vertical accent bar
            od.rounded_rectangle(
                (card_box[0] + 18, card_box[1] + 28, card_box[0] + 26, card_box[3] - 36),
                radius=4,
                fill=rgba(accent_c, 238 * alpha_card),
            )

            # Value + optional unit
            raw_val = str(item.get("value", "")).strip()
            disp_val = format_animated_metric(raw_val, count_prog)
            unit = str(item.get("unit", "") or "").strip()

            inner_x = card_box[0] + 54
            inner_w = cw_i - 84
            val_font, val_lines, val_size = fit_text_block(
                od, disp_val, inner_w - (70 if unit else 0), ch_i * 0.48, start_size=68 if n != 3 else 54, min_size=34, bold=True, max_lines=1
            )
            vy = card_box[1] + int(ch_i * 0.22)
            if val_lines:
                od.text((inner_x, vy), val_lines[0], font=val_font, fill=rgba(accent_c, 255 * alpha_card))
                val_w = measure_text(od, val_lines[0], val_font)
                if unit:
                    u_font = load_font(max(20, val_size // 2 - 2), bold=True)
                    od.text(
                        (inner_x + val_w + 10, vy + val_size * 0.36),
                        unit,
                        font=u_font,
                        fill=rgba(self.pal["text_muted"], 240 * alpha_card),
                    )

            # Metric label
            label_text = str(item.get("label", "")).strip()
            lbl_font, lbl_lines, lbl_size = fit_text_block(
                od, label_text, inner_w, ch_i * 0.32, start_size=29 if n != 3 else 25, min_size=19, bold=True, max_lines=2, line_spacing=1.22
            )
            draw_left_lines(
                od, inner_x, vy + val_size * 1.18, lbl_lines, lbl_font, rgba(self.pal["text_primary"], 248 * alpha_card), lbl_size * 1.22
            )

            # Track drawn cleanly via alpha_composite BEFORE solid fill (never punches a hole!)
            tx0 = card_box[0] + 54
            tx1 = card_box[2] - 38
            ty_bar = card_box[3] - 28
            fill_frac = clamp(0.22 + 0.72 * count_prog + 0.06 * math.sin(t_sec * 2.2 + i), 0.12, 1.0)
            draw_over_bbox(
                frame_rgba,
                (tx0, ty_bar, tx1, ty_bar + 7),
                lambda d, ox, oy, a=tx0, b=ty_bar, c=tx1, ac=alpha_card: d.rounded_rectangle(
                    (a + ox, b + oy, c + ox, b + 7 + oy),
                    radius=4,
                    fill=rgba(self.pal["text_muted"], 44 * ac),
                ),
            )
            od.rounded_rectangle(
                (tx0, ty_bar, int(tx0 + (tx1 - tx0) * fill_frac), ty_bar + 7),
                radius=4,
                fill=rgba(accent_c, 232 * alpha_card),
            )

            frame_rgba.alpha_composite(overlay)
            overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
            od = ImageDraw.Draw(overlay)

        # Global body progress bar strictly inside safe box
        overall_body_p = (local_idx) / max(1, self.body_frames - 1)
        self._draw_progress_bar(frame_rgba, 460, 860, 1460, 870, overall_body_p, t_sec)

    def _render_awards(self, frame_rgba: Image.Image, local_idx: int, t_sec: float) -> None:
        overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)

        # Header strictly inside safe box
        hdr_font = load_font(46, bold=True)
        draw_centered_lines(od, SAFE_CX, 188, ["代表性荣誉与成果"], hdr_font, rgba(self.pal["text_on_dark"], 255), 54)
        ul_half = int(125 + 48 * math.cos(t_sec * 1.5))
        od.rounded_rectangle(
            (SAFE_CX - ul_half, 246, SAFE_CX + ul_half, 252),
            radius=3,
            fill=rgba(self.pal["accent_secondary"], 235),
        )

        # Subtle centered count pill under header (nowhere near corners!)
        total_n = len(self.awards)
        pages = self.award_pages
        num_pages = max(1, len(pages))
        page_f = (local_idx / max(1, self.awards_frames)) * num_pages
        page_idx = min(num_pages - 1, int(page_f))
        page_p = page_f - page_idx  # 0..1 within current page
        page_items = pages[page_idx] if pages else []

        pill_info = f"共 {total_n} 项荣誉成果" + (f"  ·  {page_idx + 1}/{num_pages}" if num_pages > 1 else "")
        pf = load_font(21, bold=True)
        pw = int(measure_text(od, pill_info, pf)) + 44
        pill_box = (SAFE_CX - pw // 2, 266, SAFE_CX + pw // 2, 304)
        od.rounded_rectangle(
            pill_box,
            radius=19,
            fill=rgba(self.pal["text_primary"], 132),
            outline=rgba(self.pal["accent"], 185),
            width=1,
        )
        draw_centered_lines(od, SAFE_CX, 272, [pill_info], pf, rgba(self.pal["text_on_dark"], 250), 26)
        frame_rgba.alpha_composite(overlay)

        # Calculate page transition motion
        enter = ease_out_cubic(page_p / 0.24) if num_pages > 1 else ease_out_cubic(page_p / 0.22)
        exit_p = (page_p - 0.88) / 0.12 if (num_pages > 1 and page_idx < num_pages - 1 and page_p > 0.88) else 0.0
        exit_fade = 1.0 - ease_in_out_cubic(exit_p)
        page_alpha = clamp(0.32 + 0.68 * enter, 0.0, 1.0) * clamp(0.35 + 0.65 * exit_fade, 0.0, 1.0)
        slide_x = int(round((1.0 - enter) * 48 - exit_p * 36))

        # Global starting index of items on this page
        base_idx = sum(len(pages[j]) for j in range(page_idx))

        # Card layout strictly inside [345..1575, 326..816]
        area_x0, area_x1 = 350, 1570
        area_y0, area_y1 = 328, 814
        k = len(page_items)
        gap = 26
        if k == 1:
            card_h = 310
            start_y = area_y0 + (area_y1 - area_y0 - card_h) // 2
        else:
            card_h = min(215, (area_y1 - area_y0 - gap * (k - 1)) // k)
            total_h = card_h * k + gap * (k - 1)
            start_y = area_y0 + (area_y1 - area_y0 - total_h) // 2

        for idx, award in enumerate(page_items):
            global_i = base_idx + idx
            float_y = math.sin(t_sec * 1.9 + global_i * 1.1) * 5.0
            card_delay = idx * 0.06
            item_enter = ease_out_cubic((page_p - card_delay) / 0.25)
            dx_item = slide_x + int(round((1.0 - item_enter) * 26))
            y0 = start_y + idx * (card_h + gap) + int(round(float_y))
            card_box = (area_x0 + dx_item, y0, area_x1 + dx_item, y0 + card_h)

            card_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
            cd = ImageDraw.Draw(card_layer)
            draw_soft_shadow(card_layer, card_box, radius=24, alpha=int(52 * page_alpha), blur=20, offset_y=12)
            cd.rounded_rectangle(
                card_box,
                radius=24,
                fill=rgba(self.pal["card_bg"], self.card_alpha_effective * page_alpha),
                outline=rgba((255, 255, 255), 175 * page_alpha),
                width=2,
            )
            frame_rgba.alpha_composite(card_layer)

            # Diagonal shimmer sweep on card face (beneath text!)
            apply_diagonal_shimmer(
                frame_rgba, card_box, radius=24, phase=t_sec * 0.48 + global_i * 0.31, max_alpha=int(32 * page_alpha)
            )

            accent_c = self.accent_on_card if global_i % 2 == 0 else self.accent2_on_card
            idx_cx = card_box[0] + 84
            idx_cy = (card_box[1] + card_box[3]) // 2
            circle_r = 38 if k <= 2 else 30

            # Soft tinted circle fill composited cleanly on top of white card (NO hole!)
            draw_over_bbox(
                frame_rgba,
                (idx_cx - circle_r - 2, idx_cy - circle_r - 2, idx_cx + circle_r + 2, idx_cy + circle_r + 2),
                lambda d, ox, oy, cx=idx_cx, cy=idx_cy, r=circle_r, ac=accent_c, pa=page_alpha: d.ellipse(
                    (cx - r + ox, cy - r + oy, cx + r + ox, cy + r + oy),
                    fill=rgba(ac, 36 * pa),
                    outline=rgba(ac, 165 * pa),
                    width=2,
                ),
            )

            fg = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
            od = ImageDraw.Draw(fg)

            # Left color stripe
            od.rounded_rectangle(
                (card_box[0] + 18, card_box[1] + 24, card_box[0] + 26, card_box[3] - 24),
                radius=4,
                fill=rgba(accent_c, 238 * page_alpha),
            )

            # Award index text centered inside circle
            num_str = f"{global_i + 1:02d}"
            idx_font = load_font(36 if k <= 2 else 28, bold=True)
            num_w = measure_text(od, num_str, idx_font)
            od.text(
                (idx_cx - num_w / 2.0, idx_cy - (24 if k <= 2 else 19)),
                num_str,
                font=idx_font,
                fill=rgba(accent_c, 255 * page_alpha),
            )

            # Pills row: year + level
            content_x = card_box[0] + 146
            content_w = (card_box[2] - 42) - content_x
            pill_y = card_box[1] + (34 if k <= 2 else 18)
            pill_h = 40 if k <= 2 else 32
            pill_f = load_font(22 if k <= 2 else 18, bold=True)

            year_text = str(award.get("year", "")).strip() or "近年"
            level_text = str(award.get("level", "")).strip() or "重点荣誉"

            cur_px = content_x
            # Year pill (solid accent)
            yw = int(measure_text(od, year_text, pill_f)) + 34
            od.rounded_rectangle(
                (cur_px, pill_y, cur_px + yw, pill_y + pill_h),
                radius=pill_h // 2,
                fill=rgba(accent_c, 240 * page_alpha),
            )
            y_fg = pick_contrast_text(accent_c, self.pal["text_primary"], (250, 252, 255))
            od.text(
                (cur_px + 17, pill_y + (pill_h - (26 if k <= 2 else 22)) // 2 - 1),
                year_text,
                font=pill_f,
                fill=rgba(y_fg, 255 * page_alpha),
            )
            cur_px += yw + 14

            # Level pill (soft tinted pill)
            lvl_bg = lerp_color(self.pal["card_bg"], self.pal["text_primary"], 0.10)
            lw = int(measure_text(od, level_text, pill_f)) + 34
            if cur_px + lw > card_box[2] - 32:
                lw = max(60, card_box[2] - 32 - cur_px)
            od.rounded_rectangle(
                (cur_px, pill_y, cur_px + lw, pill_y + pill_h),
                radius=pill_h // 2,
                fill=rgba(lvl_bg, 240 * page_alpha),
                outline=rgba(accent_c, 150 * page_alpha),
                width=2,
            )
            od.text(
                (cur_px + 17, pill_y + (pill_h - (26 if k <= 2 else 22)) // 2 - 1),
                level_text,
                font=pill_f,
                fill=rgba(self.pal["text_primary"], 248 * page_alpha),
            )

            # Award bold wrapped title
            title_text = str(award.get("title", "")).strip()
            title_y = pill_y + pill_h + (20 if k <= 2 else 10)
            avail_h = (card_box[3] - (26 if k <= 2 else 14)) - title_y
            t_start = 40 if k == 1 else (31 if k == 2 else 24)
            t_font, t_lines, t_size = fit_text_block(
                od, title_text, content_w, max(36, avail_h), start_size=t_start, min_size=18, bold=True, max_lines=3 if k == 1 else 2, line_spacing=1.28
            )
            draw_left_lines(
                od, content_x, title_y, t_lines, t_font, rgba(self.pal["text_primary"], 252 * page_alpha), t_size * 1.28
            )

            # Optional source domain hint for single-card hero layout
            if k == 1:
                src_dom = clean_domain(str(award.get("source_url", ""))) or self.source_domain
                if src_dom:
                    sf = load_font(20, bold=False)
                    od.text(
                        (content_x, card_box[3] - 46),
                        f"来源：{src_dom}",
                        font=sf,
                        fill=rgba(self.pal["text_muted"], 215 * page_alpha),
                    )

            frame_rgba.alpha_composite(fg)

        # Page dots strictly inside safe box
        if num_pages > 1:
            dots_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
            dd = ImageDraw.Draw(dots_layer)
            dot_gap = 24
            dots_w = (num_pages - 1) * dot_gap
            dot_y = 838
            for di in range(num_pages):
                dx = SAFE_CX - dots_w // 2 + di * dot_gap
                r = 7 if di == page_idx else 5
                col = self.pal["accent"] if di == page_idx else self.pal["text_on_dark"]
                a = 245 if di == page_idx else 118
                dd.ellipse((dx - r, dot_y - r, dx + r, dot_y + r), fill=rgba(col, a))
            frame_rgba.alpha_composite(dots_layer)

        # Global body progress bar strictly inside safe box
        overall_body_p = (self.metrics_frames + local_idx) / max(1, self.body_frames - 1)
        self._draw_progress_bar(frame_rgba, 460, 860, 1460, 870, overall_body_p, t_sec)

    def _render_outro(self, frame_rgba: Image.Image, local_idx: int, t_sec: float) -> None:
        p = local_idx / max(1, self.outro_frames - 1) if self.outro_frames > 1 else 1.0
        enter = ease_out_cubic(p / 0.42)
        float_y = int(round((1.0 - enter) * 28 + math.sin(t_sec * 1.6) * 5.0))
        alpha_scale = clamp(0.32 + 0.68 * enter, 0.0, 1.0)

        overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)

        # Soft animated double glow ring inside safe box
        pulse = 1.0 + 0.06 * math.sin(t_sec * 2.4)
        for rx_b, ry_b, a_v, col in [
            (540, 290, 44, self.pal["accent"]),
            (490, 258, 56, self.pal["accent_secondary"]),
        ]:
            rx, ry = int(rx_b * pulse), int(ry_b * pulse)
            bbox = (
                max(SAFE_X0 + 6, SAFE_CX - rx),
                max(SAFE_Y0 + 6, SAFE_CY - ry),
                min(SAFE_X1 - 6, SAFE_CX + rx),
                min(SAFE_Y1 - 6, SAFE_CY + ry),
            )
            od.ellipse(bbox, outline=rgba(col, a_v * alpha_scale), width=3)

        card_box = (410, 255 + float_y, 1510, 815 + float_y)
        draw_soft_shadow(overlay, card_box, radius=30, alpha=int(58 * alpha_scale), blur=26, offset_y=16)
        od.rounded_rectangle(
            card_box,
            radius=30,
            fill=rgba(self.pal["card_bg"], self.card_alpha_effective * alpha_scale),
            outline=rgba((255, 255, 255), 180 * alpha_scale),
            width=2,
        )
        frame_rgba.alpha_composite(overlay)
        apply_diagonal_shimmer(frame_rgba, card_box, radius=30, phase=t_sec * 0.45 + 0.2, max_alpha=int(34 * alpha_scale))

        fg = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        od = ImageDraw.Draw(fg)

        # Top pill
        pill_text = "期待相遇 · 共创未来"
        pf = load_font(24, bold=True)
        pw = int(measure_text(od, pill_text, pf)) + 54
        py0 = card_box[1] + 62
        od.rounded_rectangle(
            (SAFE_CX - pw // 2, py0, SAFE_CX + pw // 2, py0 + 48),
            radius=24,
            fill=rgba(self.accent2_on_card, 240 * alpha_scale),
        )
        p_fg = pick_contrast_text(self.accent2_on_card, self.pal["text_primary"], (250, 252, 255))
        draw_centered_lines(od, SAFE_CX, py0 + 9, [pill_text], pf, rgba(p_fg, 255 * alpha_scale), 30)

        inner_w = (card_box[2] - card_box[0]) - 120
        s_font, s_lines, s_size = fit_text_block(
            od, self.school_name, inner_w, 130, start_size=68, min_size=42, bold=True, max_lines=2, line_spacing=1.18
        )
        y_cur = draw_centered_lines(
            od, SAFE_CX, py0 + 78, s_lines, s_font, rgba(self.pal["text_primary"], 255 * alpha_scale), s_size * 1.18
        )

        div_half = int(220 * ease_out_cubic(clamp(p / 0.55, 0.0, 1.0)))
        div_y = int(y_cur + 16)
        if div_half > 8:
            od.rounded_rectangle(
                (SAFE_CX - div_half, div_y, SAFE_CX + div_half, div_y + 5),
                radius=3,
                fill=rgba(self.accent_on_card, 232 * alpha_scale),
            )

        m_font, m_lines, m_size = fit_text_block(
            od, self.major_name, inner_w, 110, start_size=42, min_size=26, bold=True, max_lines=2, line_spacing=1.22
        )
        y_cur = draw_centered_lines(
            od, SAFE_CX, div_y + 26, m_lines, m_font, rgba(self.accent_on_card, 255 * alpha_scale), m_size * 1.22
        )

        cta_text = "欢迎报考 · 探索更多前沿机遇"
        cta_font = load_font(30, bold=True)
        y_cur = draw_centered_lines(
            od, SAFE_CX, y_cur + 28, [cta_text], cta_font, rgba(self.pal["text_primary"], 238 * alpha_scale), 38
        )

        if self.source_domain:
            dom_font = load_font(22, bold=False)
            draw_centered_lines(
                od, SAFE_CX, min(card_box[3] - 64, y_cur + 14), [self.source_domain], dom_font, rgba(self.pal["text_muted"], 215 * alpha_scale), 28
            )

        frame_rgba.alpha_composite(fg)

    def render_frame_rgb(self, frame_idx: int) -> bytes:
        t_sec = frame_idx / FPS
        frame = self.render_background(t_sec)
        if frame_idx < self.intro_frames:
            self._render_intro(frame, frame_idx, t_sec)
        elif frame_idx < self.metrics_end_frame:
            self._render_metrics(frame, frame_idx - self.intro_frames, t_sec)
        elif frame_idx < self.outro_start_frame:
            self._render_awards(frame, frame_idx - self.metrics_end_frame, t_sec)
        else:
            self._render_outro(frame, frame_idx - self.outro_start_frame, t_sec)
        return frame.convert("RGB").tobytes()


def run_ffmpeg_cmd(cmd: list[str], desc: str) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed during {desc} (exit {proc.returncode}):\n{proc.stderr[-2500:]}")


def extract_frame_image(video_path: Path, ts_sec: float) -> Image.Image:
    cmd = [
        "ffmpeg",
        "-v", "error",
        "-ss", f"{max(0.0, ts_sec):.4f}",
        "-i", str(video_path),
        "-frames:v", "1",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{WIDTH}x{HEIGHT}",
        "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0 or len(proc.stdout) < WIDTH * HEIGHT * 3:
        raise RuntimeError(
            f"Failed to extract frame from {video_path} at {ts_sec:.3f}s: {proc.stderr.decode('utf-8', errors='replace')}"
        )
    return Image.frombytes("RGB", (WIDTH, HEIGHT), proc.stdout[: WIDTH * HEIGHT * 3])


def create_before_after_split(raw_mp4: Path, final_mp4: Path, out_png: Path, mid_sec: float) -> None:
    raw_img = extract_frame_image(raw_mp4, mid_sec)
    final_img = extract_frame_image(final_mp4, mid_sec)

    half = WIDTH // 2
    canvas = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 255))
    canvas.paste(raw_img.crop((0, 0, half, HEIGHT)), (0, 0))
    canvas.paste(final_img.crop((half, 0, WIDTH, HEIGHT)), (half, 0))

    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    # Crisp divider line at x=half
    od.rectangle((half - 4, 0, half + 4, HEIGHT), fill=(15, 22, 34, 150))
    od.rectangle((half - 2, 0, half + 2, HEIGHT), fill=(255, 255, 255, 245))

    # Clean readable center-top pill labels (strictly away from outer 15% corners)
    lbl_font = load_font(28, bold=True)
    for label, cx, bg_col in [
        ("RAW 调色前", half // 2, (36, 48, 68)),
        ("GRADED 调色后", half + half // 2, (24, 128, 186)),
    ]:
        tw = int(measure_text(od, label, lbl_font))
        pw = tw + 56
        ph = 52
        px0 = cx - pw // 2
        py0 = 46
        od.rounded_rectangle(
            (px0, py0, px0 + pw, py0 + ph),
            radius=26,
            fill=rgba(bg_col, 225),
            outline=(255, 255, 255, 210),
            width=2,
        )
        od.text((px0 + 28, py0 + 8), label, font=lbl_font, fill=(250, 252, 255, 255))

    canvas.alpha_composite(overlay)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_png, format="PNG")


def build_grade_vf(eq: dict[str, float], cb: dict[str, float], curves: str) -> str:
    eq_str = (
        f"eq=brightness={eq['brightness']:.4f}"
        f":contrast={eq['contrast']:.4f}"
        f":saturation={eq['saturation']:.4f}"
        f":gamma={eq['gamma']:.4f}"
    )
    cb_str = (
        "colorbalance="
        f"rs={cb['rs']:.4f}:gs={cb['gs']:.4f}:bs={cb['bs']:.4f}"
        f":rm={cb['rm']:.4f}:gm={cb['gm']:.4f}:bm={cb['bm']:.4f}"
        f":rh={cb['rh']:.4f}:gh={cb['gh']:.4f}:bh={cb['bh']:.4f}"
    )
    curves_clean = curves.strip()
    if curves_clean.startswith("curves="):
        curves_str = curves_clean
    else:
        curves_str = f"curves={curves_clean}"
    return f"{eq_str},{cb_str},{curves_str},scale={WIDTH}:{HEIGHT},fps={FPS},format=yuv420p"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render & FFmpeg-grade a 1080p30 school promo video.")
    parser.add_argument("--data", required=True, help="Path to data.json")
    parser.add_argument("--preset", required=True, help="Preset name (e.g. tech-blue)")
    parser.add_argument("--presets-dir", required=True, help="Directory containing preset JSON files")
    parser.add_argument("--duration", required=True, type=float, help="Target video duration in seconds")
    parser.add_argument("--out", required=True, help="Output run directory")
    parser.add_argument("--overrides", default=None, help="Optional JSON string overriding eq/colorbalance/curves/palette")
    parser.add_argument("--brightness-delta", type=float, default=0.0, help="Delta added to eq.brightness")
    parser.add_argument("--intro-ratio", type=float, default=0.15, help="Intro duration ratio (default 0.15)")
    parser.add_argument("--outro-ratio", type=float, default=0.15, help="Outro duration ratio (default 0.15)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.duration <= 0:
        raise ValueError("--duration must be > 0")
    if args.intro_ratio < 0 or args.outro_ratio < 0 or (args.intro_ratio + args.outro_ratio) >= 0.95:
        raise ValueError("--intro-ratio and --outro-ratio must be >= 0 and sum to < 0.95")

    data_path = Path(args.data)
    with data_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    preset_name = args.preset[:-5] if args.preset.endswith(".json") else args.preset
    preset_path = Path(args.presets_dir) / f"{preset_name}.json"
    if not preset_path.exists():
        raise FileNotFoundError(f"Preset not found: {preset_path}")
    with preset_path.open("r", encoding="utf-8") as f:
        base_preset = json.load(f)

    overrides = None
    if args.overrides:
        overrides = json.loads(args.overrides)
        if not isinstance(overrides, dict):
            raise ValueError("--overrides must decode to a JSON object")

    preset = merge_preset(base_preset, overrides, args.brightness_delta)

    # Timeline math
    total_frames = max(3, int(round(args.duration * FPS)))
    actual_duration_sec = total_frames / FPS
    intro_frames = max(1, int(round(total_frames * args.intro_ratio))) if args.intro_ratio > 0 else 0
    outro_frames = max(1, int(round(total_frames * args.outro_ratio))) if args.outro_ratio > 0 else 0
    if intro_frames + outro_frames >= total_frames:
        intro_frames = max(0, (total_frames - 1) // 2)
        outro_frames = max(0, total_frames - 1 - intro_frames)
    body_frames = total_frames - intro_frames - outro_frames

    intro_end_sec = round(intro_frames / FPS, 4)
    outro_start_sec = round((intro_frames + body_frames) / FPS, 4)

    out_dir = Path(args.out)
    render_dir = out_dir / "02_render"
    graded_dir = out_dir / "03_graded"
    render_dir.mkdir(parents=True, exist_ok=True)
    graded_dir.mkdir(parents=True, exist_ok=True)

    wav_path = render_dir / "ambient.wav"
    raw_mp4 = render_dir / "raw_1080p30.mp4"
    meta_path = render_dir / "render_meta.json"
    final_mp4 = graded_dir / "final_1080p30.mp4"
    split_png = graded_dir / "before_after_split.png"

    # 1. Synthesize ambient pad WAV
    print(f"[render] Synthesizing ambient audio ({actual_duration_sec:.2f}s) -> {wav_path}")
    generate_ambient_wav(wav_path, actual_duration_sec, intro_end_sec, outro_start_sec)

    # 2. Render raw 1080p30 video piped directly to FFmpeg
    renderer = PromoRenderer(data, preset, total_frames, intro_frames, body_frames, outro_frames)
    print(
        f"[render] Rendering {total_frames} frames ({actual_duration_sec:.2f}s @ {FPS}fps) "
        f"[intro={intro_frames}, metrics={renderer.metrics_frames}, awards={renderer.awards_frames}, outro={outro_frames}] "
        f"preset={preset['name']}"
    )

    ffmpeg_render_cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{WIDTH}x{HEIGHT}",
        "-r", str(FPS),
        "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        str(raw_mp4),
    ]

    proc = subprocess.Popen(
        ffmpeg_render_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    try:
        for i in range(total_frames):
            proc.stdin.write(renderer.render_frame_rgb(i))
            if (i + 1) % max(1, total_frames // 6) == 0 or (i + 1) == total_frames:
                print(f"[render] Frame {i + 1}/{total_frames}")
    finally:
        proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg raw render failed (exit {ret}):\n{stderr_out[-2500:]}")

    # 3. Write render_meta.json
    meta = {
        "duration_sec": round(actual_duration_sec, 4),
        "fps": FPS,
        "width": WIDTH,
        "height": HEIGHT,
        "total_frames": total_frames,
        "intro_end_sec": intro_end_sec,
        "outro_start_sec": outro_start_sec,
        "metrics_end_sec": round(renderer.metrics_end_frame / FPS, 4),
        "preset": preset["name"],
        "applied_eq": preset["eq"],
        "applied_colorbalance": preset["colorbalance"],
        "applied_curves": preset["curves"],
        "brightness_delta": float(args.brightness_delta),
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[render] Wrote metadata -> {meta_path}")

    # 4. FFmpeg grading & loudness normalization
    vf = build_grade_vf(preset["eq"], preset["colorbalance"], preset["curves"])
    af = "loudnorm=I=-14:TP=-1.5:LRA=11"
    ffmpeg_grade_cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(raw_mp4),
        "-vf", vf,
        "-af", af,
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        str(final_mp4),
    ]
    print(f"[grade] Grading -> {final_mp4}")
    print(f"[grade] vf={vf}")
    run_ffmpeg_cmd(ffmpeg_grade_cmd, "grading & loudnorm")

    # 5. Mid-video before/after split comparison
    mid_sec = actual_duration_sec * 0.5
    print(f"[split] Generating before/after split at t={mid_sec:.2f}s -> {split_png}")
    create_before_after_split(raw_mp4, final_mp4, split_png, mid_sec)
    print("[done] Render and grade completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
