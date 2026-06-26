import os
import re
import uuid
import random
import shutil
import subprocess
import threading
import time
import queue
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import unicodedata

import cv2
import psutil
from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
from PIL import Image, ImageDraw, ImageFont
from werkzeug.utils import secure_filename


APP_ROOT = Path(__file__).resolve().parent
DATA_DIR = APP_ROOT / "data"

ALLOWED_VIDEO_EXTS = {".mp4"}
ALLOWED_SUB_EXTS = {".srt"}
ALLOWED_FONT_EXTS = {".ttf", ".otf"}

# A reasonable default; user can change via slider.
DEFAULT_FONT_SIZE = 42
DEFAULT_FONT_SIZE_MAX = 160
DEFAULT_BOTTOM_MARGIN_MAX = 300
DEFAULT_CRF = 23

# Safety caps for user-provided "max" controls.
FONT_SIZE_MAX_LIMIT = 400
BOTTOM_MARGIN_MAX_LIMIT = 1200

# Try common fonts across Windows, macOS, and Linux; fall back to PIL default bitmap font.
FONT_CANDIDATES = [
    # Windows
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "arial.ttf",
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "segoeui.ttf",
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "calibri.ttf",
    # macOS
    Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    Path("/System/Library/Fonts/Helvetica.ttc"),
    Path("/Library/Fonts/Arial.ttf"),
    Path("/System/Library/Fonts/Supplemental/Verdana.ttf"),
    # Linux (common distros)
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
    Path("/usr/share/fonts/truetype/freefont/FreeSans.ttf"),
    Path("/usr/share/fonts/TTF/DejaVuSans.ttf"),
]

# CJK font candidates (Chinese, Japanese, Korean) — used when text contains CJK characters.
CJK_FONT_CANDIDATES = [
    # Noto Sans CJK (collection .ttc files — widely available on Linux)
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJKtc-Regular.otf"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJKjp-Regular.otf"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJKkr-Regular.otf"),
    # WenQuanYi Micro Hei
    Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
    # macOS CJK
    Path("/System/Library/Fonts/PingFang.ttc"),
    Path("/System/Library/Fonts/STHeiti Medium.ttc"),
    Path("/System/Library/Fonts/Hiragino Sans GB.ttc"),
    # Windows CJK
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "msyh.ttc",
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "simsun.ttc",
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "simhei.ttf",
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "malgun.ttf",
]


def _is_cjk_text(text: str) -> bool:
    """Return True if *text* contains any CJK (Chinese/Japanese/Korean) characters."""
    for ch in text:
        cp = ord(ch)
        # CJK Unified Ideographs
        if 0x4E00 <= cp <= 0x9FFF:
            return True
        # CJK Extension A
        if 0x3400 <= cp <= 0x4DBF:
            return True
        # CJK Extension B
        if 0x20000 <= cp <= 0x2A6DF:
            return True
        # CJK Compatibility Ideographs
        if 0xF900 <= cp <= 0xFAFF:
            return True
        # Hiragana
        if 0x3040 <= cp <= 0x309F:
            return True
        # Katakana
        if 0x30A0 <= cp <= 0x30FF:
            return True
        # Hangul Syllables
        if 0xAC00 <= cp <= 0xD7AF:
            return True
        # CJK Radicals Supplement
        if 0x2E80 <= cp <= 0x2EFF:
            return True
        # Kangxi Radicals
        if 0x2F00 <= cp <= 0x2FDF:
            return True
        # Common CJK punctuation
        if 0x3000 <= cp <= 0x303F:
            return True
    return False


# Default overlay settings (can be edited in the UI)
DEFAULT_OVERLAY_SETTINGS: Dict[str, object] = {
    "font_size": DEFAULT_FONT_SIZE,
    "font_size_max": DEFAULT_FONT_SIZE_MAX,
    "font_key": "auto",  # auto | arial | segoeui | calibri | custom
    "text_color": "#FFFFFF",
    "box_color": "#000000",
    "box_opacity": 140,  # 0-255
    "stroke_color": "#000000",
    "stroke_width": 3,  # px
    "bottom_margin": 40,  # px distance from bottom
    "bottom_margin_max": DEFAULT_BOTTOM_MARGIN_MAX,
    # Output quality (x264 CRF / nvenc CQ/QP approximation). Lower => higher quality, bigger output.
    "crf": DEFAULT_CRF,
    # If ffmpeg supports NVIDIA NVENC, we will try GPU encoding first.
    # Subtitles rendering (libass) is still done on CPU, but NVENC can
    # significantly speed up the encode step.
    "use_gpu": True,
    # Smart auto-wrap: balance subtitle line lengths instead of greedy fill.
    # In the libass path this also sets WrapStyle 0 so libass balances lines.
    "smart_wrap": False,
}


app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key-change-me")
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024 * 1024  # 15GB


@dataclass(frozen=True)
class Cue:
    start_s: float
    end_s: float
    text: str


# In-memory job store. For a real deployment, swap to Redis/DB.
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()

RENDER_CONTROLS: dict[str, "RenderControl"] = {}


class RenderCancelled(Exception):
    """Raised when a render is cancelled by the user."""


@dataclass
class RenderControl:
    pause_flag: threading.Event
    cancel_flag: threading.Event
    proc_pid: Optional[int] = None


def _get_control(job_id: str) -> RenderControl:
    # Create on demand; safe default is "not paused, not cancelled".
    with JOBS_LOCK:
        ctrl = RENDER_CONTROLS.get(job_id)
        if ctrl is None:
            ctrl = RenderControl(pause_flag=threading.Event(), cancel_flag=threading.Event(), proc_pid=None)
            RENDER_CONTROLS[job_id] = ctrl
        return ctrl


def _wait_if_paused(job_id: str, ctrl: RenderControl) -> None:
    """
    Block while paused, minimizing resource usage.
    If cancelled while paused, raise RenderCancelled.
    """
    while ctrl.pause_flag.is_set():
        if ctrl.cancel_flag.is_set():
            raise RenderCancelled("Cancelled.")
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if job:
                job["render"] = job.get("render") or {}
                # Keep existing progress fields; only update status/message.
                job["render"].update(
                    {
                        "status": "paused",
                        "message": "Paused.",
                    }
                )
        time.sleep(0.25)


def _set_render_status(job_id: str, *, status: str, message: str) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        job["render"] = job.get("render") or {}
        job["render"].update({"status": status, "message": message})


def _ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def _allowed_ext(filename: str, allowed: set[str]) -> bool:
    return Path(filename).suffix.lower() in allowed


def _clamp_int(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(v)))


def _parse_hex_color(s: str, default: str) -> Tuple[int, int, int]:
    s = (s or "").strip()
    if not s:
        s = default
    if not s.startswith("#"):
        s = "#" + s
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", s):
        s = default
    r = int(s[1:3], 16)
    g = int(s[3:5], 16)
    b = int(s[5:7], 16)
    return r, g, b


def _available_fonts() -> Dict[str, Path]:
    """
    Maps stable keys to font files (if found) across Windows, macOS, and Linux.
    Includes CJK fonts for Chinese/Japanese/Korean text.
    """
    windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
    mapping = {
        # Windows
        "arial": windir / "Fonts" / "arial.ttf",
        "segoeui": windir / "Fonts" / "segoeui.ttf",
        "calibri": windir / "Fonts" / "calibri.ttf",
        # macOS
        "arial_mac": Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        "arial_mac_lib": Path("/Library/Fonts/Arial.ttf"),
        "helvetica": Path("/System/Library/Fonts/Helvetica.ttc"),
        "verdana": Path("/System/Library/Fonts/Supplemental/Verdana.ttf"),
        # Linux
        "dejavusans": Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        "dejavusans_alt": Path("/usr/share/fonts/TTF/DejaVuSans.ttf"),
        "liberationsans": Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
        "freesans": Path("/usr/share/fonts/truetype/freefont/FreeSans.ttf"),
        # CJK — Noto Sans CJK (Linux)
        "noto_sans_cjk": Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        "noto_sans_cjk_sc": Path("/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf"),
        "noto_sans_cjk_tc": Path("/usr/share/fonts/opentype/noto/NotoSansCJKtc-Regular.otf"),
        "noto_sans_cjk_jp": Path("/usr/share/fonts/opentype/noto/NotoSansCJKjp-Regular.otf"),
        "noto_sans_cjk_kr": Path("/usr/share/fonts/opentype/noto/NotoSansCJKkr-Regular.otf"),
        # CJK — WenQuanYi Micro Hei (Linux)
        "wqy_microhei": Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
        # CJK — macOS
        "pingfang": Path("/System/Library/Fonts/PingFang.ttc"),
        "hiragino_gb": Path("/System/Library/Fonts/Hiragino Sans GB.ttc"),
        # CJK — Windows
        "msyh": windir / "Fonts" / "msyh.ttc",
        "simsun": windir / "Fonts" / "simsun.ttc",
        "simhei": windir / "Fonts" / "simhei.ttf",
        "malgun": windir / "Fonts" / "malgun.ttf",
    }
    # Filter to those that exist.
    return {k: v for k, v in mapping.items() if v.exists()}


def font_options_for_ui() -> List[Dict[str, str]]:
    opts = [{"key": "auto", "label": "Auto (best available)"}]
    avail = _available_fonts()
    # Windows fonts
    for k, label in [("arial", "Arial"), ("segoeui", "Segoe UI"), ("calibri", "Calibri")]:
        if k in avail:
            opts.append({"key": k, "label": label})
    # macOS fonts
    for k, label in [("arial_mac", "Arial (macOS)"), ("arial_mac_lib", "Arial (macOS Library)"), ("helvetica", "Helvetica"), ("verdana", "Verdana (macOS)")]:
        if k in avail:
            opts.append({"key": k, "label": label})
    # Linux fonts
    for k, label in [("dejavusans", "DejaVu Sans"), ("dejavusans_alt", "DejaVu Sans (alt)"), ("liberationsans", "Liberation Sans"), ("freesans", "FreeSans")]:
        if k in avail:
            opts.append({"key": k, "label": label})
    # CJK fonts
    for k, label in [
        ("noto_sans_cjk", "Noto Sans CJK"),
        ("noto_sans_cjk_sc", "Noto Sans CJK SC (Chinese Simplified)"),
        ("noto_sans_cjk_tc", "Noto Sans CJK TC (Chinese Traditional)"),
        ("noto_sans_cjk_jp", "Noto Sans CJK JP (Japanese)"),
        ("noto_sans_cjk_kr", "Noto Sans CJK KR (Korean)"),
        ("wqy_microhei", "WenQuanYi Micro Hei (Chinese)"),
        ("pingfang", "PingFang (macOS Chinese)"),
        ("hiragino_gb", "Hiragino Sans GB (macOS Chinese)"),
        ("msyh", "Microsoft YaHei (Windows Chinese)"),
        ("simsun", "SimSun (Windows Chinese)"),
        ("simhei", "SimHei (Windows Chinese)"),
        ("malgun", "Malgun Gothic (Windows Korean)"),
    ]:
        if k in avail:
            opts.append({"key": k, "label": label})
    opts.append({"key": "custom", "label": "Custom uploaded font (.ttf/.otf)"})
    return opts


_SRT_TIME_RE = re.compile(
    r"(?P<h>\d{2}):(?P<m>\d{2}):(?P<s>\d{2}),(?P<ms>\d{3})"
)


def _parse_timecode(tc: str) -> float:
    m = _SRT_TIME_RE.fullmatch(tc.strip())
    if not m:
        raise ValueError(f"Invalid timecode: {tc!r}")
    return (
        int(m.group("h")) * 3600
        + int(m.group("m")) * 60
        + int(m.group("s"))
        + int(m.group("ms")) / 1000.0
    )


def parse_srt(path: Path) -> List[Cue]:
    """
    Minimal .srt parser:
    - blocks separated by blank lines
    - time line: "00:00:01,000 --> 00:00:02,000"
    - remaining lines are subtitle text
    """
    raw = path.read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"\r?\n\r?\n+", raw.strip())
    cues: List[Cue] = []

    for block in blocks:
        lines = [ln.strip("\ufeff") for ln in block.splitlines() if ln.strip() != ""]
        if len(lines) < 2:
            continue

        # Some files start with an index line; tolerate both.
        time_line_idx = 1 if re.match(r"^\d+$", lines[0]) else 0
        if time_line_idx >= len(lines):
            continue

        time_line = lines[time_line_idx]
        if "-->" not in time_line:
            continue

        left, right = [x.strip() for x in time_line.split("-->", 1)]
        try:
            start_s = _parse_timecode(left)
            end_s = _parse_timecode(right.split()[0].strip())
        except Exception:
            continue

        text_lines = lines[time_line_idx + 1 :]
        text = "\n".join(text_lines).strip()
        if not text:
            continue

        cues.append(Cue(start_s=start_s, end_s=end_s, text=text))

    cues.sort(key=lambda c: c.start_s)
    return cues


def load_font(*, font_size: int, font_key: str, custom_font_path: Optional[Path], text: str = "") -> ImageFont.ImageFont:
    """
    font_key: auto | arial | segoeui | calibri | custom | <cjk_key>
    text: if provided and font_key is "auto", CJK text triggers CJK font selection.
    """
    candidates: List[Path] = []

    avail = _available_fonts()
    if font_key in avail:
        candidates.append(avail[font_key])
    elif font_key == "custom" and custom_font_path:
        candidates.append(custom_font_path)
    else:
        # auto — if text contains CJK characters, prefer CJK fonts
        if custom_font_path and custom_font_path.exists():
            candidates.append(custom_font_path)
        if text and _is_cjk_text(text):
            candidates.extend(CJK_FONT_CANDIDATES)
        candidates.extend(FONT_CANDIDATES)

    for p in candidates:
        try:
            if p and p.exists():
                return ImageFont.truetype(str(p), font_size)
        except Exception:
            continue
    return ImageFont.load_default()


def _extract_overlay_settings(job_dir: Path, *, form, files, prior: Optional[Dict[str, object]]) -> Dict[str, object]:
    prior = dict(prior or DEFAULT_OVERLAY_SETTINGS)

    # Handle optional custom font upload
    font_file = files.get("font_file") if files is not None else None
    custom_font_path: Optional[Path] = None
    if font_file and getattr(font_file, "filename", ""):
        if _allowed_ext(font_file.filename, ALLOWED_FONT_EXTS):
            safe = secure_filename(font_file.filename)
            # Save as stable name to keep a single "active" custom font.
            ext = Path(safe).suffix.lower() or ".ttf"
            custom_font_path = job_dir / f"custom_font{ext}"
            font_file.save(str(custom_font_path))
        else:
            # Ignore invalid font upload; keep prior.
            custom_font_path = Path(prior.get("custom_font_path")) if prior.get("custom_font_path") else None
    else:
        custom_font_path = Path(prior.get("custom_font_path")) if prior.get("custom_font_path") else None

    # Read numeric + string fields
    def get_int(name: str, default: int, lo: int, hi: int) -> int:
        try:
            return _clamp_int(int(form.get(name, default)), lo, hi)
        except Exception:
            return _clamp_int(default, lo, hi)

    font_size_max = get_int("font_size_max", int(prior.get("font_size_max", DEFAULT_FONT_SIZE_MAX)), 16, FONT_SIZE_MAX_LIMIT)
    # Ensure the slider max cannot be below the minimum.
    font_size_max = max(16, font_size_max)
    font_size = get_int("font_size", int(prior.get("font_size", DEFAULT_FONT_SIZE)), 16, font_size_max)

    box_opacity = get_int("box_opacity", int(prior.get("box_opacity", 140)), 0, 255)
    stroke_width = get_int("stroke_width", int(prior.get("stroke_width", 3)), 0, 16)

    bottom_margin_max = get_int(
        "bottom_margin_max",
        int(prior.get("bottom_margin_max", DEFAULT_BOTTOM_MARGIN_MAX)),
        0,
        BOTTOM_MARGIN_MAX_LIMIT,
    )
    bottom_margin_max = max(0, bottom_margin_max)
    bottom_margin = get_int("bottom_margin", int(prior.get("bottom_margin", 40)), 0, bottom_margin_max)

    crf = get_int("crf", int(prior.get("crf", DEFAULT_CRF)), 0, 51)

    # GPU toggle (NVENC). Checkbox: present => "on", absent => keep prior.
    # Also allow explicit values for API/testing ("true/false", "1/0").
    use_gpu_raw = form.get("use_gpu", None)
    if use_gpu_raw is None:
        use_gpu = bool(prior.get("use_gpu", True))
    else:
        use_gpu = str(use_gpu_raw).strip().lower() in {"1", "true", "yes", "on"}

    smart_wrap_raw = form.get("smart_wrap", None)
    if smart_wrap_raw is None:
        smart_wrap = bool(prior.get("smart_wrap", False))
    else:
        smart_wrap = str(smart_wrap_raw).strip().lower() in {"1", "true", "yes", "on"}

    font_key = (form.get("font_key") or prior.get("font_key") or "auto").strip().lower()
    VALID_FONT_KEYS = {
        "auto", "custom",
        # Windows
        "arial", "segoeui", "calibri",
        # macOS
        "arial_mac", "arial_mac_lib", "helvetica", "verdana",
        # Linux
        "dejavusans", "dejavusans_alt", "liberationsans", "freesans",
        # CJK
        "noto_sans_cjk", "noto_sans_cjk_sc", "noto_sans_cjk_tc",
        "noto_sans_cjk_jp", "noto_sans_cjk_kr", "wqy_microhei",
        "pingfang", "hiragino_gb", "msyh", "simsun", "simhei", "malgun",
    }
    if font_key not in VALID_FONT_KEYS:
        font_key = "auto"

    # Colors
    text_color = form.get("text_color") or prior.get("text_color") or "#FFFFFF"
    box_color = form.get("box_color") or prior.get("box_color") or "#000000"
    stroke_color = form.get("stroke_color") or prior.get("stroke_color") or "#000000"

    settings: Dict[str, object] = {
        "font_size": font_size,
        "font_size_max": font_size_max,
        "font_key": font_key,
        "text_color": text_color,
        "box_color": box_color,
        "box_opacity": box_opacity,
        "stroke_color": stroke_color,
        "stroke_width": stroke_width,
        "bottom_margin": bottom_margin,
        "bottom_margin_max": bottom_margin_max,
        "crf": crf,
        "custom_font_path": str(custom_font_path) if custom_font_path else "",
        "use_gpu": use_gpu,
        "smart_wrap": smart_wrap,
    }
    return settings


def probe_input_crf(video_path: Path) -> Optional[float]:
    """
    Best-effort: try to extract CRF from ffprobe tags (x264/x265 sometimes store ENCODER_SETTINGS).
    Returns a float/int CRF if found, otherwise None.
    """
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream_tags=ENCODER_SETTINGS,encoder,comment,encoding_tool",
                "-of",
                "default=nw=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
        # Look for patterns like "crf=23.0" or "crf=23"
        m = re.search(r"\bcrf\s*=\s*(\d+(?:\.\d+)?)\b", txt, flags=re.IGNORECASE)
        if not m:
            return None
        v = float(m.group(1))
        # Sanity clamp
        if 0.0 <= v <= 51.0:
            return v
        return None
    except Exception:
        return None


def _greedy_wrap_paragraph(words: List[str], font: ImageFont.ImageFont, max_width_px: int) -> List[str]:
    """Greedy (left-to-right fill) line wrapping for a list of words."""
    if not words:
        return []
    lines: List[str] = []
    cur = words[0]
    for w in words[1:]:
        test = f"{cur} {w}"
        if font.getlength(test) <= max_width_px:
            cur = test
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def _smart_wrap_paragraph(words: List[str], font: ImageFont.ImageFont, max_width_px: int) -> List[str]:
    """
    Balanced line wrapping: binary-searches for the narrowest effective line
    width that still requires the same number of lines as greedy wrapping.
    This distributes text more evenly across lines so that no single line is
    much shorter than the others (avoids orphaned last words).
    """
    greedy = _greedy_wrap_paragraph(words, font, max_width_px)
    n_lines = len(greedy)
    if n_lines <= 1:
        return greedy

    lo, hi = 1, max_width_px
    best = greedy
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = _greedy_wrap_paragraph(words, font, mid)
        if len(candidate) <= n_lines:
            best = candidate
            hi = mid - 1
        else:
            lo = mid + 1
    return best


def wrap_text_to_width(text: str, font: ImageFont.ImageFont, max_width_px: int, *, smart: bool = False) -> str:
    """
    Wrap *text* to fit within *max_width_px*.

    smart=False (default): greedy fill — each line is packed as full as possible.
    smart=True: balanced fill — lines are made roughly equal in width.
    """
    wrapped_lines: List[str] = []
    for paragraph in text.splitlines():
        words = paragraph.split()
        if not words:
            wrapped_lines.append("")
            continue
        if smart:
            wrapped_lines.extend(_smart_wrap_paragraph(words, font, max_width_px))
        else:
            wrapped_lines.extend(_greedy_wrap_paragraph(words, font, max_width_px))
    return "\n".join(wrapped_lines)


def cue_at_time(cues: List[Cue], t_s: float, start_idx: int = 0) -> Tuple[Optional[Cue], int]:
    """
    Returns (cue, next_idx_hint) where next_idx_hint can be reused for increasing t_s.
    """
    i = start_idx
    while i < len(cues) and cues[i].end_s < t_s:
        i += 1
    if i < len(cues) and cues[i].start_s <= t_s <= cues[i].end_s:
        return cues[i], i
    return None, i


def cues_active_at_time_multi(
    multi_cues: List[List[Cue]], t_s: float, hints: List[int],
) -> Tuple[List[Cue], List[int]]:
    """
    Given multiple cue lists (one per .srt file), return all active cues at *t_s*
    and updated index hints for each list.

    Returns (active_cues, updated_hints).
    """
    active: List[Cue] = []
    new_hints: List[int] = []
    for cues, hint in zip(multi_cues, hints):
        cue, new_hint = cue_at_time(cues, t_s, hint)
        if cue is not None:
            active.append(cue)
        new_hints.append(new_hint)
    return active, new_hints


def pick_time_with_subtitle_multi(
    multi_cues: List[List[Cue]], duration_s: float,
) -> float:
    """
    Pick a random timestamp where at least one cue is active across any .srt file.
    Prefers times where multiple cues overlap (for a richer preview).
    """
    all_valid: List[float] = []
    for cues in multi_cues:
        valid = [c for c in cues if c.end_s > c.start_s]
        for c in valid:
            start = c.start_s + 0.01
            end = c.end_s - 0.01
            if end <= start:
                start, end = c.start_s, c.end_s
            all_valid.append(random.uniform(start, end))

    if not all_valid:
        return random.uniform(0, max(0.01, duration_s - 0.01)) if duration_s else 0.0

    return random.choice(all_valid)


def get_video_info(video_path: Path) -> Tuple[float, float, int, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("Could not open video.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    duration_s = float(frame_count) / float(fps) if frame_count and fps else 0.0
    return duration_s, fps, width, height


def extract_frame_at_time(video_path: Path, t_s: float):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("Could not open video.")
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t_s) * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError("Could not read frame.")
    return frame


def get_total_frames(video_path: Path) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return total


# ---------------------------------------------------------------------------
# ASS subtitle helpers (for ffmpeg subtitles filter with libass)
# ---------------------------------------------------------------------------

def _hex_to_ass_color(hex_color: str) -> str:
    """Convert '#RRGGBB' to ASS BGR format '&H00BBGGRR'."""
    r, g, b = _parse_hex_color(hex_color, "#FFFFFF")
    return f"&H00{b:02X}{g:02X}{r:02X}"


def _font_key_to_family(font_key: str) -> str:
    """Map an internal font_key to a font family name for ASS/ffmpeg."""
    mapping = {
        "arial": "Arial",
        "segoeui": "Segoe UI",
        "calibri": "Calibri",
        "arial_mac": "Arial",
        "arial_mac_lib": "Arial",
        "helvetica": "Helvetica",
        "verdana": "Verdana",
        "dejavusans": "DejaVu Sans",
        "dejavusans_alt": "DejaVu Sans",
        "liberationsans": "Liberation Sans",
        "freesans": "FreeSans",
        "noto_sans_cjk": "Noto Sans CJK",
        "noto_sans_cjk_sc": "Noto Sans CJK SC",
        "noto_sans_cjk_tc": "Noto Sans CJK TC",
        "noto_sans_cjk_jp": "Noto Sans CJK JP",
        "noto_sans_cjk_kr": "Noto Sans CJK KR",
        "wqy_microhei": "WenQuanYi Micro Hei",
        "pingfang": "PingFang SC",
        "hiragino_gb": "Hiragino Sans GB",
        "msyh": "Microsoft YaHei",
        "simsun": "SimSun",
        "simhei": "SimHei",
        "malgun": "Malgun Gothic",
    }
    return mapping.get(font_key, "Arial")


def _font_family_from_file(font_path: Path) -> Optional[str]:
    """
    Best-effort: extract the font family name from a .ttf/.otf file by reading
    the OpenType 'name' table.

    This is primarily needed for **uploaded custom fonts**, where the filename
    stem often does not match the internal Font Family name that libass uses
    for font matching.
    """
    try:
        data = font_path.read_bytes()
        if len(data) < 12:
            return None

        # Offset table (big-endian):
        # 0..3   sfntVersion
        # 4..5   numTables
        num_tables = int.from_bytes(data[4:6], "big", signed=False)
        table_dir = 12
        # Each table record is 16 bytes.
        name_offset = None
        name_length = None
        for i in range(num_tables):
            rec = table_dir + i * 16
            if rec + 16 > len(data):
                break
            tag = data[rec : rec + 4]
            if tag == b"name":
                name_offset = int.from_bytes(data[rec + 8 : rec + 12], "big", signed=False)
                name_length = int.from_bytes(data[rec + 12 : rec + 16], "big", signed=False)
                break
        if name_offset is None or name_length is None:
            return None
        if name_offset + name_length > len(data):
            return None

        name_table = data[name_offset : name_offset + name_length]
        if len(name_table) < 6:
            return None

        # name table header:
        # 0..1 format
        # 2..3 count
        # 4..5 stringOffset (from start of name table)
        count = int.from_bytes(name_table[2:4], "big", signed=False)
        string_offset = int.from_bytes(name_table[4:6], "big", signed=False)
        if string_offset >= len(name_table):
            return None

        # name record is 12 bytes
        # Prefer nameID 16 (Typographic Family), then 1 (Font Family).
        preferred_name_ids = [16, 1]

        best: Optional[Tuple[int, str]] = None  # (score, value)

        for i in range(count):
            rec = 6 + i * 12
            if rec + 12 > len(name_table):
                break
            platform_id = int.from_bytes(name_table[rec : rec + 2], "big", signed=False)
            encoding_id = int.from_bytes(name_table[rec + 2 : rec + 4], "big", signed=False)
            # language_id = int.from_bytes(name_table[rec + 4 : rec + 6], "big", signed=False)
            name_id = int.from_bytes(name_table[rec + 6 : rec + 8], "big", signed=False)
            length = int.from_bytes(name_table[rec + 8 : rec + 10], "big", signed=False)
            offset = int.from_bytes(name_table[rec + 10 : rec + 12], "big", signed=False)

            if name_id not in preferred_name_ids:
                continue

            start = string_offset + offset
            end = start + length
            if start < 0 or end > len(name_table) or end <= start:
                continue

            raw = name_table[start:end]

            # Platform 3 is Windows; encoding typically UTF-16BE.
            if platform_id == 3:
                try:
                    s = raw.decode("utf-16-be", errors="ignore").strip()
                except Exception:
                    s = ""
            # Platform 1 is Macintosh; encoding often MacRoman.
            elif platform_id == 1:
                try:
                    s = raw.decode("mac_roman", errors="ignore").strip()
                except Exception:
                    s = ""
            else:
                try:
                    s = raw.decode("utf-8", errors="ignore").strip()
                except Exception:
                    s = ""

            if not s:
                continue

            # Scoring: prefer Windows platform, and prefer nameID 16 over 1.
            score = 0
            if platform_id == 3:
                score += 10
            if name_id == 16:
                score += 5
            # Some fonts have multiple localized names; don't overfit here.
            if best is None or score > best[0]:
                best = (score, s)

        return best[1] if best else None
    except Exception:
        return None


def _resolve_font_for_ass(overlay_settings: Dict[str, object], sample_text: str = "") -> Tuple[str, Optional[Path]]:
    """
    Resolve the font family name and font file path for libass,
    matching the logic used by load_font() for the Pillow preview.

    Returns (font_family, font_file_path).
    """
    font_key = str(overlay_settings.get("font_key") or "auto")
    custom_font_path_s = str(overlay_settings.get("custom_font_path") or "")
    custom_font_path = Path(custom_font_path_s) if custom_font_path_s else None

    # Determine the actual font file that Pillow would use
    font_file: Optional[Path] = None

    avail = _available_fonts()
    if font_key in avail:
        font_file = avail[font_key]
    elif font_key == "custom" and custom_font_path and custom_font_path.exists():
        font_file = custom_font_path
    else:
        # auto — match load_font() logic exactly
        if custom_font_path and custom_font_path.exists():
            font_file = custom_font_path
        elif sample_text and _is_cjk_text(sample_text):
            for p in CJK_FONT_CANDIDATES:
                if p.exists():
                    font_file = p
                    break
        if font_file is None:
            for p in FONT_CANDIDATES:
                if p.exists():
                    font_file = p
                    break

    # Derive family name from the resolved font file or key
    if font_file and font_file.exists():
        # IMPORTANT: libass matches by the *internal font family name*.
        # Filenames frequently do not match (especially for uploaded fonts),
        # so try extracting the family name from the font metadata.
        family = _font_family_from_file(font_file) or font_file.stem
        return family, font_file

    if font_key != "auto":
        return _font_key_to_family(font_key), None

    return "Arial", None


def _seconds_to_ass_time(seconds: float) -> str:
    """Convert seconds to ASS timecode format H:MM:SS.CC (centiseconds)."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    cs = int(round((seconds - int(seconds)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape_ffmpeg_path(p: Path) -> str:
    """Escape colons and backslashes in a path for ffmpeg filter syntax."""
    s = str(p).replace("\\", "/").replace(":", "\\:")
    return s


def _merge_cues_to_ass(
    multi_cues: List[List[Cue]],
    overlay_settings: Dict[str, object],
    video_width: int = 1920,
    video_height: int = 1080,
) -> Tuple[str, Optional[Path]]:
    """
    Merge multiple cue lists into a single ASS subtitle script.
    When cues from different .srt files overlap, their texts are placed
    on separate lines within the same dialogue event.

    PlayResX/PlayResY are set to the video dimensions so that Fontsize
    maps 1:1 to pixel height (matching the Pillow preview).

    Returns (ass_content, font_file_path) so the caller can pass the
    font directory to ffmpeg via fontsdir.
    """
    font_size = int(overlay_settings.get("font_size") or DEFAULT_FONT_SIZE)
    text_color = _hex_to_ass_color(str(overlay_settings.get("text_color") or "#FFFFFF"))
    box_color = _hex_to_ass_color(str(overlay_settings.get("box_color") or "#000000"))
    stroke_color = _hex_to_ass_color(str(overlay_settings.get("stroke_color") or "#000000"))
    box_opacity = _clamp_int(int(overlay_settings.get("box_opacity") or 140), 0, 255)
    stroke_width = _clamp_int(int(overlay_settings.get("stroke_width") or 3), 0, 16)
    bottom_margin_max = _clamp_int(
        int(overlay_settings.get("bottom_margin_max") or DEFAULT_BOTTOM_MARGIN_MAX),
        0,
        BOTTOM_MARGIN_MAX_LIMIT,
    )
    bottom_margin = _clamp_int(int(overlay_settings.get("bottom_margin") or 40), 0, bottom_margin_max)
    smart_wrap = bool(overlay_settings.get("smart_wrap", False))

    # Gather sample text for CJK auto-detection
    sample_text = ""
    for cues in multi_cues:
        for cue in cues:
            sample_text += cue.text
            if len(sample_text) > 100:
                break
        if len(sample_text) > 100:
            break

    font_family, font_file = _resolve_font_for_ass(overlay_settings, sample_text=sample_text)

    # ASS uses &HAABBGGRR for colors. The alpha is the first byte after &H.
    # box_opacity is 0-255, so we convert: 255=fully opaque → 0x00, 0=transparent → 0xFF
    box_alpha = 255 - box_opacity
    box_color_with_alpha = f"&H{box_alpha:02X}{box_color[4:]}"  # replace &H00 with &HAA

    # Set PlayRes to video dimensions so Fontsize maps 1:1 to pixels.
    play_res_x = max(video_width, 1)
    play_res_y = max(video_height, 1)

    # Wrap width: preview wraps at width * 0.86; set MarginL/R so libass
    # uses a similar effective width.
    margin_lr = int(play_res_x * 0.07)  # 7% on each side = 86% usable

    # Scale font size to match Pillow's pixel height.
    # libass renders Fontsize as pixels when PlayResY == video height.
    ass_font_size = font_size

    # BorderStyle:
    #   1 = outline + shadow (outline only, no filled background)
    #   3 = opaque box (shadow-like, not a true filled rectangle)
    #   4 = background box (filled rectangle behind text — closest to Pillow preview)
    # We use 4 to match the filled rectangle drawn by Pillow.
    border_style = 4

    # WrapStyle 0: libass smart wrapping (balanced line lengths).
    # WrapStyle 1: end-of-line wrapping (greedy fill, no balancing).
    wrap_style = 0 if smart_wrap else 1

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {play_res_x}",
        f"PlayResY: {play_res_y}",
        "Collisions: Normal",
        "PlayDepth: 0",
        f"WrapStyle: {wrap_style}",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,{font_family},{ass_font_size},{text_color},&H000000FF,{stroke_color},{box_color_with_alpha},0,0,0,0,100,100,0,0,{border_style},{stroke_width},0,2,{margin_lr},{margin_lr},{bottom_margin},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    # Collect all unique time boundaries from all cue lists
    boundaries: List[float] = []
    for cues in multi_cues:
        for cue in cues:
            boundaries.append(cue.start_s)
            boundaries.append(cue.end_s)
    boundaries = sorted(set(boundaries))

    # For each time segment, find active cues from all lists
    for i in range(len(boundaries) - 1):
        seg_start = boundaries[i]
        seg_end = boundaries[i + 1]
        if seg_end <= seg_start:
            continue

        active_texts: List[str] = []
        for cues in multi_cues:
            for cue in cues:
                if cue.start_s <= seg_start and cue.end_s >= seg_end:
                    if smart_wrap:
                        # Replace internal newlines with spaces so libass can
                        # reflow and balance lines using WrapStyle 0.
                        active_texts.append(cue.text.replace("\n", " "))
                    else:
                        active_texts.append(cue.text.replace("\n", "\\N"))
                    break  # Only one cue per .srt file per segment

        if active_texts:
            combined = "\\N".join(active_texts)
            start_tc = _seconds_to_ass_time(seg_start)
            end_tc = _seconds_to_ass_time(seg_end)
            lines.append(f"Dialogue: 0,{start_tc},{end_tc},Default,,0,0,0,,{combined}")

    return "\n".join(lines), font_file


def _check_ffmpeg_libass() -> bool:
    """Check if ffmpeg supports the subtitles filter (i.e., has libass)."""
    try:
        proc = subprocess.run(
            ["ffmpeg", "-filters"],
            capture_output=True, text=True, timeout=10,
        )
        return "subtitles" in proc.stdout
    except Exception:
        return False


_FFMPEG_ENCODERS_CACHE: Optional[str] = None


def _ffmpeg_encoders_text() -> str:
    """
    Returns the output of `ffmpeg -encoders` (cached).
    Used to detect NVENC availability.
    """
    global _FFMPEG_ENCODERS_CACHE
    if _FFMPEG_ENCODERS_CACHE is not None:
        return _FFMPEG_ENCODERS_CACHE
    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        _FFMPEG_ENCODERS_CACHE = (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception:
        _FFMPEG_ENCODERS_CACHE = ""
    return _FFMPEG_ENCODERS_CACHE


def _ffmpeg_has_encoder(encoder_name: str) -> bool:
    txt = _ffmpeg_encoders_text()
    # Encoder lines typically contain: " V....D h264_nvenc ..."
    return bool(re.search(rf"(^|\s){re.escape(encoder_name)}(\s|$)", txt, flags=re.IGNORECASE | re.MULTILINE))


_FFMPEG_HWACCELS_CACHE: Optional[str] = None


def _ffmpeg_hwaccels_text() -> str:
    """
    Returns the output of `ffmpeg -hwaccels` (cached).
    Used to detect CUDA hwaccel availability (NVDEC).
    """
    global _FFMPEG_HWACCELS_CACHE
    if _FFMPEG_HWACCELS_CACHE is not None:
        return _FFMPEG_HWACCELS_CACHE
    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-hwaccels"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        _FFMPEG_HWACCELS_CACHE = (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception:
        _FFMPEG_HWACCELS_CACHE = ""
    return _FFMPEG_HWACCELS_CACHE


def _ffmpeg_has_hwaccel(hwaccel_name: str) -> bool:
    """
    True if `ffmpeg -hwaccels` lists the given hwaccel (e.g. 'cuda').
    Note: this only checks capability exposure; actual runtime support still
    depends on drivers and input codec compatibility.
    """
    txt = _ffmpeg_hwaccels_text()
    # Typical output lines: "cuda", "dxva2", ...
    return bool(re.search(rf"(^|\s){re.escape(hwaccel_name)}(\s|$)", txt, flags=re.IGNORECASE | re.MULTILINE))


def _truthy_env(name: str) -> bool:
    return str(os.environ.get(name, "")).strip().lower() in {"1", "true", "yes", "on"}


def _gpu_requested(overlay_settings: Dict[str, object]) -> bool:
    """
    Decide if we should try GPU acceleration.
    - User can disable via UI checkbox (use_gpu=false) or env var.
    """
    if _truthy_env("SRT_MERGER_FORCE_CPU") or _truthy_env("SRT_MERGER_DISABLE_GPU"):
        return False
    v = overlay_settings.get("use_gpu", True)
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in {"1", "true", "yes", "on"}


def _run_ffmpeg_with_progress(*, cmd: List[str], video_path: Path, progress_cb=None) -> None:
    """
    Run ffmpeg and call progress_cb(pct, 100) based on stderr timestamps.
    Raises RuntimeError on failure.
    """
    raise NotImplementedError("Use _run_ffmpeg_with_progress_controlled().")


def _run_ffmpeg_with_progress_controlled(
    *,
    job_id: str,
    cmd: List[str],
    video_path: Path,
    progress_cb=None,
    ctrl: Optional[RenderControl] = None,
) -> None:
    """
    Run ffmpeg with:
    - progress parsing from stderr (timestamp-based)
    - pause/resume by suspending/resuming the ffmpeg process (Windows-friendly via psutil)
    - cancel by terminating the process
    """
    total_duration = 0.0
    try:
        total_duration, _, _, _ = get_video_info(video_path)
    except Exception:
        pass

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    if ctrl is not None:
        ctrl.proc_pid = proc.pid

    # Reader thread: consume stderr lines and update progress.
    q: "queue.Queue[str]" = queue.Queue()

    def _stderr_reader():
        try:
            if not proc.stderr:
                return
            for line in iter(proc.stderr.readline, ""):
                if not line:
                    break
                q.put(line)
        except Exception:
            # Ignore reader exceptions; main thread will handle process exit codes.
            return

    reader = threading.Thread(target=_stderr_reader, daemon=True)
    reader.start()

    time_re = re.compile(r"time=(\d+):(\d+):(\d+)\.(\d+)")
    suspended = False

    # Main loop: control pause/cancel and drain progress updates.
    while proc.poll() is None:
        if ctrl is not None:
            if ctrl.cancel_flag.is_set():
                try:
                    proc.terminate()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                raise RenderCancelled("Cancelled.")

            if ctrl.pause_flag.is_set():
                if not suspended:
                    try:
                        psutil.Process(proc.pid).suspend()
                        suspended = True
                        _set_render_status(job_id, status="paused", message="Paused.")
                    except Exception:
                        # If suspend fails, fall back to a light sleep loop.
                        suspended = False
                # While paused, wait (and keep checking cancel).
                try:
                    _wait_if_paused(job_id, ctrl)
                except RenderCancelled:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
                    raise
                # Resume if we were actually suspended.
                if suspended:
                    try:
                        psutil.Process(proc.pid).resume()
                        suspended = False
                        _set_render_status(job_id, status="running", message="Rendering...")
                    except Exception:
                        suspended = False

        # Drain queued stderr lines to update progress.
        drained = 0
        while drained < 200:
            try:
                line = q.get_nowait()
            except queue.Empty:
                break
            drained += 1
            if progress_cb and total_duration > 0:
                m = time_re.search(line)
                if m:
                    current = (
                        int(m.group(1)) * 3600
                        + int(m.group(2)) * 60
                        + int(m.group(3))
                        + int(m.group(4)) / 100.0
                    )
                    pct = min(current / total_duration, 1.0) * 100.0
                    try:
                        progress_cb(int(pct), 100)
                    except Exception:
                        pass

        time.sleep(0.2)

    # Process is done. Drain remaining output and join reader briefly.
    try:
        reader.join(timeout=1.0)
    except Exception:
        pass

    if proc.returncode != 0:
        try:
            stderr_tail = ""
            if proc.stderr:
                stderr_tail = (proc.stderr.read() or "")[-4000:]
        except Exception:
            stderr_tail = ""
        raise RuntimeError(f"ffmpeg failed (exit {proc.returncode}): {stderr_tail}")

    if progress_cb:
        try:
            progress_cb(100, 100)
        except Exception:
            pass


def _ffmpeg_render_subtitles(
    *,
    job_id: str,
    video_path: Path,
    multi_cues: List[List[Cue]],
    overlay_settings: Dict[str, object],
    out_path: Path,
    tmp_dir: Path,
    progress_cb=None,
    ctrl: Optional[RenderControl] = None,
) -> None:
    """
    Render subtitles using ffmpeg's subtitles filter (libass) with H.264 output.
    This replaces the old Python per-frame loop + mp4v approach.
    """
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Get video dimensions for accurate ASS scaling
    _, _, video_width, video_height = get_video_info(video_path)

    # Generate ASS subtitle file with video dimensions for 1:1 pixel mapping
    ass_content, font_file = _merge_cues_to_ass(
        multi_cues, overlay_settings, video_width=video_width, video_height=video_height
    )
    ass_path = tmp_dir / "subtitles.ass"
    ass_path.write_text(ass_content, encoding="utf-8")

    # Build the subtitles filter
    # Escape the ASS path for ffmpeg filter syntax
    escaped_ass = _escape_ffmpeg_path(ass_path)

    # Always pass fontsdir when we have a resolved font file so libass uses
    # the exact same font as the Pillow preview.
    if font_file and font_file.exists():
        fonts_dir = _escape_ffmpeg_path(font_file.parent)
        sub_filter = f"subtitles='{escaped_ass}':fontsdir='{fonts_dir}'"
    else:
        sub_filter = f"subtitles='{escaped_ass}'"

    # Build ffmpeg command
    # Write to a temp file first to avoid leaving a half-written output.mp4 on failure.
    tmp_out = out_path.with_suffix(".tmp.mp4")
    if tmp_out.exists():
        try:
            tmp_out.unlink()
        except Exception:
            pass

    crf = _clamp_int(int(overlay_settings.get("crf") or DEFAULT_CRF), 0, 51)

    # CPU path (always supported if ffmpeg works)
    cmd_cpu = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vf",
        sub_filter,
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(crf),
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        str(tmp_out),
    ]

    # GPU path (NVIDIA NVENC) — optional, auto-fallback to CPU.
    # Note: subtitles burn-in (libass) happens on CPU; NVENC accelerates encoding.
    cmd_gpu_candidates: List[List[str]] = []
    if _gpu_requested(overlay_settings) and _ffmpeg_has_encoder("h264_nvenc"):
        # Prefer CQ-based VBR. Some ffmpeg builds may not support -cq for nvenc;
        # in that case we will try -qp as a fallback.
        cmd_gpu_candidates.append(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(video_path),
                "-vf",
                sub_filter,
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p4",
                "-rc:v",
                "vbr",
                "-cq:v",
                str(crf),
                "-b:v",
                "0",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                str(tmp_out),
            ]
        )
        cmd_gpu_candidates.append(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(video_path),
                "-vf",
                sub_filter,
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p4",
                "-rc:v",
                "vbr",
                "-qp",
                str(crf),
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                str(tmp_out),
            ]
        )

    last_err: Optional[Exception] = None

    # Try GPU first if available, then fall back to CPU.
    for cmd_try in (cmd_gpu_candidates + [cmd_cpu]):
        try:
            _run_ffmpeg_with_progress_controlled(
                job_id=job_id,
                cmd=cmd_try,
                video_path=video_path,
                progress_cb=progress_cb,
                ctrl=ctrl,
            )
            last_err = None
            break
        except Exception as e:
            last_err = e
            # Ensure temp output is removed before retrying another mode.
            try:
                if tmp_out.exists():
                    tmp_out.unlink()
            except Exception:
                pass
            continue

    if last_err is not None:
        raise RuntimeError(f"ffmpeg render failed: {last_err}")

    # Commit temp output.
    try:
        if out_path.exists():
            out_path.unlink()
    except Exception:
        pass
    tmp_out.replace(out_path)


def _ffmpeg_generate_preview_frame(
    *,
    video_path: Path,
    multi_cues: List[List[Cue]],
    overlay_settings: Dict[str, object],
    t_s: float,
    out_path: Path,
    tmp_dir: Path,
) -> None:
    """
    Generate a single preview frame using the same libass subtitle pipeline as
    the final ffmpeg render, so font selection, size, wrapping, and positioning
    match the output video as closely as possible.
    """
    tmp_dir.mkdir(parents=True, exist_ok=True)

    _, _, video_width, video_height = get_video_info(video_path)
    ass_content, font_file = _merge_cues_to_ass(
        multi_cues,
        overlay_settings,
        video_width=video_width,
        video_height=video_height,
    )
    ass_path = tmp_dir / "preview_subtitles.ass"
    ass_path.write_text(ass_content, encoding="utf-8")

    escaped_ass = _escape_ffmpeg_path(ass_path)
    if font_file and font_file.exists():
        fonts_dir = _escape_ffmpeg_path(font_file.parent)
        sub_filter = f"subtitles='{escaped_ass}':fontsdir='{fonts_dir}'"
    else:
        sub_filter = f"subtitles='{escaped_ass}'"

    if out_path.exists():
        try:
            out_path.unlink()
        except Exception:
            pass

    # IMPORTANT:
    # We want preview generation to be FAST (seek close to the target frame),
    # but also correct: the `subtitles` (libass) filter chooses cues based on
    # frame timestamps (PTS).
    #
    # Using `-ss` before `-i` is fast, but can cause timestamps to start at 0,
    # which makes libass always show the first cue.
    #
    # Solution: do *fast input seeking* (`-ss` before `-i`) AND keep timestamps
    # via `-copyts`, so the first decoded frame still has PTS ~= t_s and libass
    # selects the correct cue, without decoding from the beginning of the file.
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{max(0.0, t_s):.3f}",
        "-copyts",
        "-i",
        str(video_path),
        "-vf",
        sub_filter,
        "-frames:v",
        "1",
        "-q:v",
        "2",
        str(out_path),
    ]

    # Best-effort CUDA acceleration for preview generation:
    # - Subtitle burn-in (libass/subtitles filter) is still CPU-only.
    # - But we can accelerate *decode* using CUDA (NVDEC) when available,
    #   then download frames to system memory for libass to process.
    cmd_gpu: Optional[List[str]] = None
    if _gpu_requested(overlay_settings) and _ffmpeg_has_hwaccel("cuda"):
        # When using `-hwaccel_output_format cuda`, decoded frames live on GPU,
        # so we must `hwdownload` before the CPU-only `subtitles` filter.
        #
        # Note: this is best-effort and may fail on some ffmpeg builds/drivers,
        # so we always fall back to the CPU command above.
        vf_gpu = f"hwdownload,format=nv12,{sub_filter},format=yuv420p"
        cmd_gpu = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{max(0.0, t_s):.3f}",
            "-hwaccel",
            "cuda",
            "-hwaccel_output_format",
            "cuda",
            "-copyts",
            "-i",
            str(video_path),
            "-vf",
            vf_gpu,
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(out_path),
        ]

    last_err: Optional[str] = None
    for cmd_try in ([cmd_gpu] if cmd_gpu else []) + [cmd]:
        proc = subprocess.run(cmd_try, capture_output=True, text=True)
        if proc.returncode == 0 and out_path.exists():
            last_err = None
            break
        last_err = (proc.stderr or proc.stdout or "")[:2000]
        # Clean partial outputs between attempts.
        try:
            if out_path.exists():
                out_path.unlink()
        except Exception:
            pass

    if last_err is not None:
        raise RuntimeError(f"ffmpeg preview failed: {last_err}")


def render_video_with_subtitles(
    *,
    job_id: str,
    video_path: Path,
    multi_cues: List[List[Cue]],
    overlay_settings: Dict[str, object],
    out_path: Path,
    tmp_dir: Path,
    progress_cb=None,  # callable(processed:int, total:int)
    ctrl: Optional[RenderControl] = None,
) -> None:
    """
    Render subtitles into video. Uses ffmpeg subtitles filter (libass) with
    H.264 encoding for fast, high-quality output with small file size.
    Falls back to the old Python frame-by-frame method if libass is unavailable.
    """
    if _check_ffmpeg_libass():
        _ffmpeg_render_subtitles(
            job_id=job_id,
            video_path=video_path,
            multi_cues=multi_cues,
            overlay_settings=overlay_settings,
            out_path=out_path,
            tmp_dir=tmp_dir,
            progress_cb=progress_cb,
            ctrl=ctrl,
        )
    else:
        # Fallback: use the old Python-based rendering
        _render_video_with_subtitles_fallback(
            job_id=job_id,
            video_path=video_path,
            multi_cues=multi_cues,
            overlay_settings=overlay_settings,
            out_path=out_path,
            tmp_dir=tmp_dir,
            progress_cb=progress_cb,
            ctrl=ctrl,
        )


def _render_video_with_subtitles_fallback(
    *,
    job_id: str,
    video_path: Path,
    multi_cues: List[List[Cue]],
    overlay_settings: Dict[str, object],
    out_path: Path,
    tmp_dir: Path,
    progress_cb=None,
    ctrl: Optional[RenderControl] = None,
) -> None:
    """
    Fallback renderer: processes frames one-by-one in Python using OpenCV + Pillow,
    then muxes audio with ffmpeg. Used when libass is not available.
    """
    tmp_dir.mkdir(parents=True, exist_ok=True)
    video_no_audio = tmp_dir / "video_no_audio.mp4"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("Could not open video.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_no_audio), fourcc, fps, (w, h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not open video writer (mp4v).")

    idx = 0
    cue_idx_hints = [0] * len(multi_cues)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    try:
        while True:
            if ctrl is not None:
                if ctrl.cancel_flag.is_set():
                    raise RenderCancelled("Cancelled.")
                _wait_if_paused(job_id, ctrl)

            ok, frame = cap.read()
            if not ok or frame is None:
                break

            t_s = idx / float(fps)
            active_cues, cue_idx_hints = cues_active_at_time_multi(multi_cues, t_s, cue_idx_hints)
            if active_cues:
                combined_text = "\n".join(cue.text for cue in active_cues)
                frame = burn_subtitle_on_frame(frame, combined_text, overlay_settings)

            writer.write(frame)
            idx += 1
            if progress_cb and (idx % 5 == 0):
                try:
                    progress_cb(idx, total_frames)
                except Exception:
                    pass
    finally:
        cap.release()
        writer.release()

    if progress_cb:
        try:
            progress_cb(idx, total_frames)
        except Exception:
            pass

    # Mux audio back
    _ffmpeg_mux_audio(video_no_audio=video_no_audio, original_video=video_path, out_path=out_path)


def _ffmpeg_mux_audio(*, video_no_audio: Path, original_video: Path, out_path: Path) -> None:
    """
    Mux the original audio track (if any) into the rendered video.
    Used only by the fallback renderer.
    """
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_no_audio),
        "-i",
        str(original_video),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-c:v",
        "copy",
        "-c:a",
        "copy",
        "-shortest",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg mux failed: {proc.stderr[:2000]}")


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        default_font_size=DEFAULT_FONT_SIZE,
        default_font_size_max=DEFAULT_FONT_SIZE_MAX,
    )


@app.route("/upload", methods=["POST"])
def upload():
    _ensure_dirs()

    video = request.files.get("video")
    srt_files = request.files.getlist("srt")
    if not video or not srt_files or not any(f.filename for f in srt_files):
        flash("Please upload both an .mp4 file and at least one .srt file.")
        return redirect(url_for("index"))

    if not _allowed_ext(video.filename, ALLOWED_VIDEO_EXTS):
        flash("Video must be an .mp4 file.")
        return redirect(url_for("index"))

    # Validate all srt files
    for srt in srt_files:
        if srt and srt.filename and not _allowed_ext(srt.filename, ALLOWED_SUB_EXTS):
            flash(f"Subtitle file '{srt.filename}' must be an .srt file.")
            return redirect(url_for("index"))

    job_id = uuid.uuid4().hex
    job_dir = DATA_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    video_path = job_dir / secure_filename(video.filename or "input.mp4")
    video.save(str(video_path))
    input_crf = probe_input_crf(video_path)

    # Save all .srt files and parse cues from each
    srt_paths: List[str] = []
    multi_cues: List[List[Cue]] = []
    for srt in srt_files:
        if not srt or not srt.filename:
            continue
        srt_path = job_dir / secure_filename(srt.filename or "subtitles.srt")
        srt.save(str(srt_path))
        srt_paths.append(str(srt_path))
        cues = parse_srt(srt_path)
        multi_cues.append(cues)

    if not multi_cues or not any(multi_cues):
        flash("Could not parse any subtitles from the .srt file(s).")
        return redirect(url_for("index"))

    overlay_settings = _extract_overlay_settings(
        job_dir, form=request.form, files=request.files, prior=None
    )

    duration_s, fps, _, _ = get_video_info(video_path)
    t_s = pick_time_with_subtitle_multi(multi_cues, duration_s)

    with JOBS_LOCK:
        JOBS[job_id] = {
        "job_dir": str(job_dir),
        "video_path": str(video_path),
        "input_crf": input_crf,
        "srt_paths": srt_paths,
        "overlay_settings": overlay_settings,
        "preview_time_s": t_s,
        "render": {
            "status": "idle",  # idle|running|done|error
            "processed": 0,
            "total": get_total_frames(video_path),
            "percent": 0.0,
            "message": "",
            "started_at": None,
            "finished_at": None,
        },
    }

    # Create initial preview
    _generate_preview(job_id, overlay_settings=overlay_settings, randomize_time=False)

    return redirect(url_for("job_page", job_id=job_id))


def _generate_preview(job_id: str, *, overlay_settings: Dict[str, object], randomize_time: bool) -> str:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        raise KeyError("Unknown job.")

    job_dir = Path(job["job_dir"])
    video_path = Path(job["video_path"])
    srt_paths = job.get("srt_paths") or []

    # Parse cues from all .srt files
    multi_cues: List[List[Cue]] = [parse_srt(Path(p)) for p in srt_paths]
    duration_s, _, _, _ = get_video_info(video_path)

    with JOBS_LOCK:
        if randomize_time or job.get("preview_time_s") is None:
            job["preview_time_s"] = pick_time_with_subtitle_multi(multi_cues, duration_s)

    with JOBS_LOCK:
        t_s = float(job["preview_time_s"])
    preview_path = job_dir / "preview.jpg"
    preview_tmp_dir = job_dir / "preview_tmp"

    # Prefer the same ffmpeg/libass path used by the final output so the
    # preview frame matches font type, size, wrapping, and placement.
    used_ffmpeg_preview = False
    if _check_ffmpeg_libass():
        try:
            if preview_tmp_dir.exists():
                shutil.rmtree(preview_tmp_dir, ignore_errors=True)
            _ffmpeg_generate_preview_frame(
                video_path=video_path,
                multi_cues=multi_cues,
                overlay_settings=overlay_settings,
                t_s=t_s,
                out_path=preview_path,
                tmp_dir=preview_tmp_dir,
            )
            used_ffmpeg_preview = True
        except Exception:
            used_ffmpeg_preview = False
        finally:
            if preview_tmp_dir.exists():
                shutil.rmtree(preview_tmp_dir, ignore_errors=True)

    if not used_ffmpeg_preview:
        frame = extract_frame_at_time(video_path, t_s)

        # Fallback path when libass preview generation is unavailable.
        hints = [0] * len(multi_cues)
        active_cues, _ = cues_active_at_time_multi(multi_cues, t_s, hints)
        if active_cues:
            combined_text = "\n".join(cue.text for cue in active_cues)
            frame = burn_subtitle_on_frame(frame, combined_text, overlay_settings)
        cv2.imwrite(str(preview_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    with JOBS_LOCK:
        job["overlay_settings"] = dict(overlay_settings)
        job["preview_path"] = str(preview_path)

    # Expose preview via a stable URL endpoint.
    return url_for("preview_image", job_id=job_id, _external=False)


def burn_subtitle_on_frame(frame_bgr, text: str, overlay_settings: Dict[str, object]):
    # Lazy import to keep top-level imports tidy; also avoid hard failing if numpy isn't present at import time.
    import numpy as np  # noqa: F401

    font_size = int(overlay_settings.get("font_size") or DEFAULT_FONT_SIZE)
    font_key = str(overlay_settings.get("font_key") or "auto")
    custom_font_path_s = str(overlay_settings.get("custom_font_path") or "")
    custom_font_path = Path(custom_font_path_s) if custom_font_path_s else None

    text_rgb = _parse_hex_color(str(overlay_settings.get("text_color") or ""), "#FFFFFF")
    box_rgb = _parse_hex_color(str(overlay_settings.get("box_color") or ""), "#000000")
    stroke_rgb = _parse_hex_color(str(overlay_settings.get("stroke_color") or ""), "#000000")
    box_opacity = _clamp_int(int(overlay_settings.get("box_opacity") or 140), 0, 255)
    stroke_width = _clamp_int(int(overlay_settings.get("stroke_width") or 3), 0, 16)
    bottom_margin_max = _clamp_int(
        int(overlay_settings.get("bottom_margin_max") or DEFAULT_BOTTOM_MARGIN_MAX),
        0,
        BOTTOM_MARGIN_MAX_LIMIT,
    )
    bottom_margin = _clamp_int(int(overlay_settings.get("bottom_margin") or 40), 0, bottom_margin_max)

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img, "RGBA")

    w, h = img.size
    font = load_font(font_size=font_size, font_key=font_key, custom_font_path=custom_font_path, text=text)

    max_w = int(w * 0.86)
    smart_wrap = bool(overlay_settings.get("smart_wrap", False))
    text_wrapped = wrap_text_to_width(text, font, max_w, smart=smart_wrap)

    bbox = draw.multiline_textbbox((0, 0), text_wrapped, font=font, align="center", spacing=6)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    x = (w - text_w) // 2
    y = h - bottom_margin - text_h

    pad_x = int(font_size * 0.55)
    pad_y = int(font_size * 0.35)
    box = (x - pad_x, y - pad_y, x + text_w + pad_x, y + text_h + pad_y)
    draw.rectangle(box, fill=(box_rgb[0], box_rgb[1], box_rgb[2], box_opacity))

    draw.multiline_text(
        (x, y),
        text_wrapped,
        font=font,
        fill=(text_rgb[0], text_rgb[1], text_rgb[2], 255),
        align="center",
        spacing=6,
        stroke_width=stroke_width,
        stroke_fill=(stroke_rgb[0], stroke_rgb[1], stroke_rgb[2], 220),
    )

    arr = np.array(img)
    out = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return out


@app.route("/job/<job_id>", methods=["GET"])
def job_page(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        flash("Job not found. Please upload again.")
        return redirect(url_for("index"))

    output_path = Path(job["job_dir"]) / "output.mp4"
    has_output = output_path.exists()

    overlay_settings = dict(job.get("overlay_settings") or DEFAULT_OVERLAY_SETTINGS)
    render_state = dict(job.get("render") or {})
    input_crf = job.get("input_crf", None)

    return render_template(
        "job.html",
        job_id=job_id,
        overlay_settings=overlay_settings,
        font_options=font_options_for_ui(),
        preview_url=url_for("preview_image", job_id=job_id),
        has_output=has_output,
        render_state=render_state,
        input_crf=input_crf,
    )


@app.route("/job/<job_id>/preview", methods=["POST"])
def job_preview(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        return jsonify({"error": "job not found"}), 404

    job_dir = Path(job["job_dir"])
    overlay_settings = _extract_overlay_settings(
        job_dir, form=request.form, files=request.files, prior=job.get("overlay_settings")
    )

    randomize = str(request.form.get("randomize") or "").lower() in {"1", "true", "yes", "on"}
    _generate_preview(job_id, overlay_settings=overlay_settings, randomize_time=randomize)

    # Add cache-buster param so browser always fetches new image.
    return jsonify({"preview_url": url_for("preview_image", job_id=job_id, v=str(uuid.uuid4().hex))})


@app.route("/job/<job_id>/render", methods=["POST"])
def job_render(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        flash("Job not found.")
        return redirect(url_for("index"))

    job_dir = Path(job["job_dir"])
    video_path = Path(job["video_path"])
    srt_paths = job.get("srt_paths") or []
    out_path = job_dir / "output.mp4"
    tmp_dir = job_dir / "tmp"

    overlay_settings = _extract_overlay_settings(
        job_dir, form=request.form, files=request.files, prior=job.get("overlay_settings")
    )

    multi_cues = [parse_srt(Path(p)) for p in srt_paths]
    if not any(multi_cues):
        flash("No subtitles parsed from .srt file(s).")
        return redirect(url_for("job_page", job_id=job_id))

    try:
        # Recreate tmp each run to keep things clean.
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        render_video_with_subtitles(
            job_id=job_id,
            video_path=video_path,
            multi_cues=multi_cues,
            overlay_settings=overlay_settings,
            out_path=out_path,
            tmp_dir=tmp_dir,
            ctrl=_get_control(job_id),
        )
    except Exception as e:
        flash(f"Render failed: {e}")
        return redirect(url_for("job_page", job_id=job_id))
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    flash("Render completed.")
    return redirect(url_for("job_page", job_id=job_id))


def _render_worker(job_id: str, overlay_settings: Dict[str, object]) -> None:
    """
    Background render thread.
    """
    ctrl = _get_control(job_id)
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        # Mark as running
        job["render"] = job.get("render") or {}
        job["render"].update(
            {
                "status": "running",
                "processed": 0,
                "total": int(job.get("render", {}).get("total") or 0),
                "percent": 0.0,
                "message": "Rendering...",
                "started_at": time.time(),
                "finished_at": None,
            }
        )

    job_dir = Path(job["job_dir"])
    video_path = Path(job["video_path"])
    srt_paths = job.get("srt_paths") or []
    out_path = job_dir / "output.mp4"
    tmp_dir = job_dir / "tmp"

    multi_cues = [parse_srt(Path(p)) for p in srt_paths]
    total = get_total_frames(video_path)
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job:
            job["render"]["total"] = total

    def progress_cb(processed: int, total_frames: int):
        with JOBS_LOCK:
            j = JOBS.get(job_id)
            if not j:
                return
            total_local = int(total_frames or j["render"].get("total") or 0)
            pct = (float(processed) / float(total_local) * 100.0) if total_local else 0.0
            j["render"].update(
                {
                    "processed": int(processed),
                    "total": int(total_local),
                    "percent": round(pct, 2),
                    "message": f"Rendering… {int(processed)}/{int(total_local) if total_local else '?'} frames",
                }
            )

    try:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        # If the user pauses immediately after starting, reflect it early.
        _wait_if_paused(job_id, ctrl)
        render_video_with_subtitles(
            job_id=job_id,
            video_path=video_path,
            multi_cues=multi_cues,
            overlay_settings=overlay_settings,
            out_path=out_path,
            tmp_dir=tmp_dir,
            progress_cb=progress_cb,
            ctrl=ctrl,
        )
        with JOBS_LOCK:
            j = JOBS.get(job_id)
            if j:
                j["render"].update(
                    {
                        "status": "done",
                        "percent": 100.0,
                        "message": "Done.",
                        "finished_at": time.time(),
                    }
                )
        # Clear control flags after success.
        ctrl.pause_flag.clear()
        ctrl.cancel_flag.clear()
    except Exception as e:
        if isinstance(e, RenderCancelled):
            with JOBS_LOCK:
                j = JOBS.get(job_id)
                if j:
                    j["render"].update(
                        {
                            "status": "cancelled",
                            "message": "Cancelled.",
                            "finished_at": time.time(),
                        }
                    )
            # Best-effort cleanup of partial outputs.
            try:
                if out_path.exists():
                    out_path.unlink()
            except Exception:
                pass
        else:
            with JOBS_LOCK:
                j = JOBS.get(job_id)
                if j:
                    j["render"].update(
                        {
                            "status": "error",
                            "message": f"Render failed: {e}",
                            "finished_at": time.time(),
                        }
                    )
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


@app.route("/job/<job_id>/render/start", methods=["POST"])
def job_render_start(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        return jsonify({"error": "job not found"}), 404

    job_dir = Path(job["job_dir"])
    overlay_settings = _extract_overlay_settings(
        job_dir, form=request.form, files=request.files, prior=job.get("overlay_settings")
    )

    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return jsonify({"error": "job not found"}), 404
        if (job.get("render") or {}).get("status") == "running":
            return jsonify({"ok": True, "status": "running"})
        # Persist overlay settings for this job.
        job["overlay_settings"] = dict(overlay_settings)

    # Reset control flags for a fresh run.
    ctrl = _get_control(job_id)
    ctrl.pause_flag.clear()
    ctrl.cancel_flag.clear()
    ctrl.proc_pid = None

    t = threading.Thread(target=_render_worker, args=(job_id, overlay_settings), daemon=True)
    t.start()
    return jsonify({"ok": True, "status": "running"})


@app.route("/job/<job_id>/render/status", methods=["GET"])
def job_render_status(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return jsonify({"error": "job not found"}), 404
        render_state = dict(job.get("render") or {})

    download_url = url_for("job_download", job_id=job_id) if render_state.get("status") == "done" else None
    return jsonify({"render": render_state, "download_url": download_url})


@app.route("/job/<job_id>/render/pause", methods=["POST"])
def job_render_pause(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return jsonify({"error": "job not found"}), 404
        status = (job.get("render") or {}).get("status")
        if status != "running":
            return jsonify({"ok": True, "status": status or "idle"})
    ctrl = _get_control(job_id)
    ctrl.pause_flag.set()
    _set_render_status(job_id, status="paused", message="Paused.")
    return jsonify({"ok": True, "status": "paused"})


@app.route("/job/<job_id>/render/resume", methods=["POST"])
def job_render_resume(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return jsonify({"error": "job not found"}), 404
        status = (job.get("render") or {}).get("status")
        if status != "paused":
            return jsonify({"ok": True, "status": status or "idle"})
    ctrl = _get_control(job_id)
    ctrl.pause_flag.clear()
    _set_render_status(job_id, status="running", message="Rendering...")
    return jsonify({"ok": True, "status": "running"})


@app.route("/job/<job_id>/render/cancel", methods=["POST"])
def job_render_cancel(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return jsonify({"error": "job not found"}), 404
        status = (job.get("render") or {}).get("status")
        if status not in {"running", "paused"}:
            return jsonify({"ok": True, "status": status or "idle"})
    ctrl = _get_control(job_id)
    ctrl.cancel_flag.set()
    # Best-effort: if ffmpeg is running, terminate immediately.
    if ctrl.proc_pid:
        try:
            p = psutil.Process(ctrl.proc_pid)
            p.terminate()
        except Exception:
            pass
    _set_render_status(job_id, status="cancelling", message="Cancelling...")
    return jsonify({"ok": True, "status": "cancelling"})


@app.route("/job/<job_id>/download", methods=["GET"])
def job_download(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        flash("Job not found.")
        return redirect(url_for("index"))

    out_path = Path(job["job_dir"]) / "output.mp4"
    if not out_path.exists():
        flash("Output not found. Please render first.")
        return redirect(url_for("job_page", job_id=job_id))

    return send_file(str(out_path), as_attachment=True, download_name="output_with_subtitles.mp4")


@app.route("/job/<job_id>/preview.jpg", methods=["GET"])
def preview_image(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        return "Not found", 404
    preview_path = Path(job.get("preview_path") or (Path(job["job_dir"]) / "preview.jpg"))
    if not preview_path.exists():
        return "Not found", 404
    return send_file(str(preview_path), mimetype="image/jpeg")


if __name__ == "__main__":
    _ensure_dirs()
    app.run(host="127.0.0.1", port=5000, debug=True)
