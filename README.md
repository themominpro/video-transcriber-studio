# Video Transcriber Studio

**100% offline GPU/CPU video & course transcriber with smart deduplicated slide screenshots — $0 forever, zero API keys, zero cloud uploads.**

Built on `faster-whisper` + `FFmpeg` with a clean **Warm Alabaster + Dark Mode** desktop interface.

---

## Why This Exists

Most Whisper wrappers only dump raw text. When you transcribe video courses, tutorials, calls, or walkthroughs, the gold is often **on screen** (slides, prompts, dashboards, SOPs) — not just spoken aloud.

**Video Transcriber Studio** solves both in one local app:

- **Fast Offline Transcription (`faster-whisper`)** — Runs on NVIDIA CUDA (`float16`, ~10x faster) with automatic fallback to CPU (`int8`).
- **Batch Course & Folder Support** — Drop a single video, audio file, or deeply nested course folder. Produces per-video `.srt` + `.txt`, merged per-module transcripts, and auto-resumes cached lessons.
- **Smart Visual Screenshots** — Detects spoken screen cues (*"look at my screen"*, *"here is the prompt"*, *"this slide"*) and captures PNG frames at the exact moment + `8 seconds later` so scrolling finishes.
- **Auto Visual Deduplication** — Masks out talking-head webcam corners so identical slides aren't saved twice.
- **Silent Slide Catcher** — Optional scene-change detector catches slide transitions even when the speaker says nothing.
- **Inline `VISUAL_NOTES.md`** — Interleaves every captured screenshot right next to the matching spoken transcript lines.
- **Interactive Transcript Viewer** — Search inside transcripts, switch between timestamped lines and clean paragraphs, click **Copy for AI**, or hover any line to **Grab** a frame on demand.
- **Zero Cloud, Zero Cost** — Everything runs locally on your machine. Models download once from HuggingFace (with IPv4-first DNS fix to prevent Windows IPv6 download stalls).

---

## Quick Start (Windows)

### Option 1 — Easiest (Zero Python Needed)
Download the latest Windows installer or portable `.exe` from **[GitHub Releases](https://github.com/themominpro/video-transcriber-studio/releases/latest)**:
- **`VideoTranscriberStudio-Setup.exe`** — Standard Windows installer *(Desktop shortcut + instant startup)*.
- **`VideoTranscriberStudio-Portable.exe`** — Single self-contained file *(zero install, double-click anywhere)*.

### Option 2 — NVIDIA GPU Speed (10x Faster via `install.bat`)
Requires Windows 10/11, Python 3.10+ ([python.org](https://www.python.org/downloads/) — check **"Add Python to PATH"**), and Chrome or Edge:

```bash
git clone https://github.com/themominpro/video-transcriber-studio.git
cd video-transcriber-studio
install.bat
```

`install.bat` automatically:
1. Installs `faster-whisper` and `numpy`.
2. Detects if you have an NVIDIA GPU (`nvidia-smi`) and installs CUDA 12 libraries automatically.
3. Checks for `FFmpeg` (and installs it via `winget` if missing).
4. Creates a **Video Transcriber Studio** shortcut on your Desktop.

---

## Running Manually

```bash
# Frameless desktop window (auto-closes local server when window closes)
python app.py --desktop

# Or open in your normal browser
python app.py
```

---

## Output Structure

For any file or folder you transcribe, Video Transcriber Studio creates a sibling `*_transcripts/` folder:

```text
my-course_transcripts/
├── module-01_COMBINED.txt   # Clean merged transcript per module
├── SCREEN_CUES.md           # Table of all detected visual cues + timestamps
├── VISUAL_NOTES.md          # Transcript with inline PNG screenshots
├── _per_video/              # Individual .srt subtitles & .txt files (auto-cached)
└── _frames/                 # Deduplicated PNG screenshots + FRAMES_INDEX.md
```

---

## Privacy & Security

- **100% Localhost (`127.0.0.1`)** — Never exposes your files to your network.
- **No Telemetry, No Accounts, No API Keys** — Works completely offline after your first Whisper model download.

---

## License

[MIT License](LICENSE)
