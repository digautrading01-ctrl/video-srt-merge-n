# SRT + MP4 Merger (Flask)

This is a small Flask web app that:

1. Uploads one `.mp4` and **one or more** matching `.srt` files
2. Shows a preview of a **random frame that contains subtitles** with the text burned in
3. Lets you **adjust subtitle styling** (font, size, colors, outline, background) and refresh the preview
4. Renders a new `.mp4` with the subtitles burned into the video

## Features

### Multiple SRT files

You can upload multiple `.srt` subtitle files at once. When subtitles from different `.srt` files have **overlapping timestamps**, their texts are displayed on **separate lines** in the burned-in output. This is useful for bilingual subtitles (e.g., Chinese + English) or multi-language content.

### CJK language support

The app automatically detects CJK (Chinese, Japanese, Korean) characters in subtitle text and selects an appropriate CJK font for rendering. Supported CJK fonts include:

- **Noto Sans CJK** (SC/TC/JP/KR variants)
- **WenQuanYi Micro Hei** (Chinese)
- **PingFang** (macOS Chinese)
- **Microsoft YaHei / SimSun / SimHei** (Windows Chinese)
- **Malgun Gothic** (Windows Korean)

You can also manually select a specific font from the dropdown, or upload a custom `.ttf`/`.otf` font file.

### Customizable subtitle styling

- Font selection (auto-detect, system fonts, or custom upload)
- Font size (16–160 px)
- Adjustable font size max (so you can push beyond the default slider max if needed)
- Text color, outline color, outline width
- Background color and opacity
- Bottom margin + adjustable bottom margin max
- Output quality control via CRF (x264 CRF, and NVENC CQ/QP approximation when GPU encoding is used)
- **Smart auto-wrap** — see below
- Pause / resume / cancel rendering from the UI (useful to reduce resource usage and continue later)

### Smart auto-wrap

When enabled via the **Smart auto-wrap subtitles** checkbox, the app balances subtitle line lengths instead of greedily packing each line to the right margin.

**Greedy wrapping (default, off):** each line is filled word by word until the next word no longer fits. This can leave a short orphaned word or phrase on the last line.

**Smart wrapping (on):** a binary-search algorithm finds the narrowest effective line width that still produces the same number of lines as greedy wrapping. The result is that all lines are roughly equal in width, with no disproportionately short last line.

In the **libass render path** (the primary ffmpeg path), enabling smart wrap also sets `WrapStyle: 0` in the generated ASS file and removes forced line breaks within individual subtitle cues, allowing libass to perform its own balanced line distribution.

In the **fallback renderer** (OpenCV + Pillow), the balanced wrapping algorithm is applied directly in Python before the text is drawn on each frame.

## Rendering

The app uses **ffmpeg's `subtitles` filter (libass)** for full-video rendering when available. This approach:

- **Burns subtitles natively** via libass — no Python per-frame loop, so rendering is orders of magnitude faster
- **Encodes output with H.264** (`libx264`, CRF 23, medium preset) — typically 2–3× smaller than the old MPEG-4 Part 2 codec
- **Handles audio in a single pass** — no separate mux step needed
- **Supports all styling options** (font, colors, outline, background) via ASS subtitle format
- **WYSIWYG fidelity** — when libass is available, the preview frame is generated through the same ffmpeg/libass subtitle pipeline as the final output, so font file, size, wrapping, colors, outline width, and positioning match as closely as possible. PlayRes is set to video dimensions so font sizes map 1:1 to pixels.

If libass is not available in the system's ffmpeg build, the app **automatically falls back** to the legacy Python-based renderer (OpenCV + Pillow frame-by-frame processing + ffmpeg audio mux).

### GPU acceleration (optional)

If your system has an NVIDIA GPU and your `ffmpeg` build includes **NVENC**, the app will try to use **GPU-accelerated encoding** automatically (with a CPU fallback if it’s unavailable or fails).

Important note: the **subtitle burn-in step** (libass / `subtitles` filter) is still done on **CPU**; NVENC accelerates the **encoding** stage, which can significantly reduce total render time for longer videos.

How to verify NVENC support:

- Windows (PowerShell): `ffmpeg -encoders | findstr nvenc`
- macOS/Linux: `ffmpeg -encoders | grep nvenc`

You can disable GPU attempts:

- In the UI: uncheck “Use NVIDIA GPU acceleration (NVENC) if available”
- Or via env var: set `SRT_MERGER_FORCE_CPU=1` (or `SRT_MERGER_DISABLE_GPU=1`)

### Requirements

- **ffmpeg** with **libass** support (recommended for fast rendering)
  - On Ubuntu/Debian: `sudo apt install ffmpeg libass-dev`
  - On macOS: `brew install ffmpeg`
  - Verify: `ffmpeg -filters | grep subtitles`
- **Python 3.10+**
- See `requirements.txt` for Python dependencies (includes `psutil` for pausing/resuming the ffmpeg render process)

## Notes / limitations

- Preview generation uses ffmpeg/libass when available so it matches the final rendered output more closely; if libass is unavailable or preview generation fails, it falls back to OpenCV + Pillow.
- The fallback renderer (without libass) processes frames one-by-one in Python and is significantly slower.
- Input video CRF detection is best-effort only: the app tries to read `crf=` from `ffprobe` stream tags (when present). Many files do not store CRF metadata.
- For uploaded custom fonts, the app extracts the **internal font family name** from the `.ttf/.otf` file so ffmpeg/libass reliably applies it for both the preview frame and the final burned-in output.
- If CUDA (NVDEC) is available and GPU acceleration is enabled, the app will *try* to use CUDA-accelerated decode during **preview frame generation** as a best-effort speedup. Subtitle burn-in (libass) is still CPU-only, and the app will automatically fall back to the CPU preview path if CUDA preview fails.

## Run

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open: http://127.0.0.1:5000/
