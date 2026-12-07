"""Offline GPU/CPU transcriber supporting single files, multi-folders, and nested course trees."""

from __future__ import annotations

import argparse
import ctypes
import os
import re
import shutil
import site
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel

# Force IPv4-first DNS resolution so first-time Whisper model downloads never stall on IPv6.
_ORIG_GETADDRINFO = socket.getaddrinfo


def _ipv4_first_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    if family == 0:
        try:
            res = _ORIG_GETADDRINFO(host, port, socket.AF_INET, type, proto, flags)
            if res:
                return res
        except OSError:
            pass
    return _ORIG_GETADDRINFO(host, port, family, type, proto, flags)


socket.getaddrinfo = _ipv4_first_getaddrinfo

MEDIA_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".m4v", ".avi", ".mp3", ".m4a", ".wav"}

DEFAULT_VOCAB = ""

SCREEN_CUE_REGEX = re.compile(
    r"\b(prompt|on screen|my screen|zoom in|as you can see|take a look|"
    r"slide|chart|diagram|dashboard|formula|checklist|workflow|spreadsheet|"
    r"google doc|gamma doc|gamut doc|notion|calculator|template|paste this|throw this|"
    r"copy this|click here|click on|here'?s the|framework|funnel|automation|pipeline|"
    r"settings|terminal|chat ?gpt|gpt-?[45]|claude|"
    r"show you (?:this|the|my|another)|look at (?:this|the|my|another)|"
    r"cold email script|cold dm script|outreach script|vsl script)\b",
    re.IGNORECASE,
)


def natural_key(value: str) -> list[int | str]:
    """Return a sort key that orders embedded numbers numerically."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


def slugify(text: str) -> str:
    """Create a filesystem-safe slug for combined module filenames."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", text.strip()).strip("-")
    return cleaned or "module"


def win_long_path(path: Path) -> Path:
    """Prefix extended-length Windows paths so >260 char filenames do not fail."""
    text = str(path)
    if os.name == "nt" and len(text) >= 248 and not text.startswith("\\\\?\\"):
        return Path(f"\\\\?\\{os.path.abspath(text)}")
    return path


def format_srt_ts(seconds: float) -> str:
    """Format seconds into HH:MM:SS,mmm for SRT subtitle files."""
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def format_mmss(seconds: float) -> str:
    """Format seconds into [MM:SS] or [HH:MM:SS] for readable transcripts."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"[{hours:02d}:{minutes:02d}:{secs:02d}]"
    return f"[{minutes:02d}:{secs:02d}]"


_DLL_DIR_HANDLES: list[object] = []


def register_nvidia_dll_dirs() -> None:
    """Register pip-installed or bundled NVIDIA cuBLAS/cuDNN bin folders on Windows."""
    candidates: list[Path] = []
    search_roots = [Path(sp) for sp in site.getsitepackages() + [site.getusersitepackages()]]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        search_roots.insert(0, Path(meipass))
    for root in search_roots:
        nvidia_root = root / "nvidia"
        if nvidia_root.is_dir():
            for bin_dir in nvidia_root.glob("*/bin"):
                if bin_dir.is_dir():
                    candidates.append(bin_dir)

    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    for bin_dir in candidates:
        bin_str = str(bin_dir)
        if bin_str not in path_parts:
            path_parts.insert(0, bin_str)
        if hasattr(os, "add_dll_directory"):
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(bin_str))
            except OSError:
                pass
    os.environ["PATH"] = os.pathsep.join(path_parts)


def can_load_cuda_libs() -> bool:
    """Verify CUDA device availability and required Windows cuBLAS/cuDNN DLLs."""
    try:
        register_nvidia_dll_dirs()
        import ctranslate2

        if ctranslate2.get_cuda_device_count() < 1:
            return False
        for dll in ("cublas64_12.dll", "cudnn_ops64_9.dll"):
            try:
                ctypes.CDLL(dll)
            except OSError:
                return False
        return True
    except Exception:
        return False


def choose_device_and_compute(requested_device: str, requested_compute: str) -> tuple[str, str]:
    """Select execution device and compute precision cleanly."""
    if requested_device == "auto":
        device = "cuda" if can_load_cuda_libs() else "cpu"
    else:
        device = requested_device

    if requested_compute == "auto":
        compute_type = "float16" if device == "cuda" else "int8"
    else:
        compute_type = requested_compute
    return device, compute_type


def discover_modules(root_target: Path) -> list[tuple[str, Path, list[Path]]]:
    """Group media files naturally from either a single file or a nested folder."""
    if root_target.is_file():
        if root_target.suffix.lower() not in MEDIA_EXTENSIONS:
            return []
        return [(root_target.stem, root_target.parent, [root_target])]

    modules: dict[str, list[Path]] = {}
    for root, dirs, files in os.walk(root_target):
        dirs[:] = sorted(
            [d for d in dirs if not d.startswith("_") and not d.startswith(".")],
            key=natural_key,
        )
        root_path = Path(root)
        media = sorted(
            [root_path / f for f in files if Path(f).suffix.lower() in MEDIA_EXTENSIONS],
            key=lambda p: natural_key(p.name),
        )
        if not media:
            continue
        rel = root_path.relative_to(root_target)
        module_name = rel.parts[0] if rel.parts else root_target.name
        modules.setdefault(module_name, []).extend(media)

    ordered = sorted(modules.items(), key=lambda kv: natural_key(kv[0]))
    return [
        (name, root_target, sorted(paths, key=lambda p: natural_key(str(p.relative_to(root_target)))))
        for name, paths in ordered
    ]


def parse_srt_to_lines(srt_path: Path) -> list[tuple[str, str]]:
    """Parse an existing SRT file back into ([MM:SS], text) tuples for resume/merge."""
    raw = srt_path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    blocks = re.split(r"\r?\n\r?\n", raw)
    out: list[tuple[str, str]] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 3:
            continue
        ts_match = re.match(r"(\d+):(\d+):(\d+)[,.]\d+", lines[1])
        if not ts_match:
            continue
        h, m, s = int(ts_match.group(1)), int(ts_match.group(2)), int(ts_match.group(3))
        label = format_mmss(h * 3600 + m * 60 + s)
        out.append((label, " ".join(lines[2:])))
    return out


def find_ffmpeg() -> str:
    """Locate bundled ffmpeg executable, PATH, or default local install path."""
    for base in (getattr(sys, "_MEIPASS", None), Path(sys.executable).resolve().parent):
        if base:
            bundled = Path(base) / "ffmpeg.exe"
            if bundled.is_file():
                return str(bundled)
    found = shutil.which("ffmpeg")
    if found:
        return found
    local_bin = Path.home() / ".local" / "bin" / "ffmpeg.exe"
    if local_bin.is_file():
        return str(local_bin)
    raise FileNotFoundError("ffmpeg executable not found on PATH or ~/.local/bin/ffmpeg.exe")


def load_audio_16k(media_path: Path) -> np.ndarray:
    """Decode any audio/video file to mono 16kHz float32 PCM via ffmpeg."""
    cmd = [
        find_ffmpeg(),
        "-nostdin",
        "-threads",
        "0",
        "-i",
        str(media_path),
        "-f",
        "s16le",
        "-ac",
        "1",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace")[-400:]
        raise RuntimeError(f"ffmpeg failed decoding {media_path.name}: {err}")
    return np.frombuffer(res.stdout, np.int16).astype(np.float32) / 32768.0


def is_lesson_cached(srt_path: Path, txt_path: Path) -> bool:
    """Return True if a lesson was already transcribed (including silent 0-speech clips)."""
    if not srt_path.exists():
        return False
    return srt_path.stat().st_size > 0 or (txt_path.exists() and txt_path.stat().st_size > 0)


def transcribe_lesson(
    model: WhisperModel,
    media_path: Path,
    srt_path: Path,
    txt_path: Path,
    vocab: str,
    overwrite: bool,
) -> list[tuple[str, str]]:
    """Transcribe a single media file to SRT and clean TXT, or reuse cached SRT."""
    if not overwrite and is_lesson_cached(srt_path, txt_path):
        return parse_srt_to_lines(srt_path) if srt_path.stat().st_size > 0 else []

    srt_path.parent.mkdir(parents=True, exist_ok=True)
    audio = load_audio_16k(media_path)
    segments, _ = model.transcribe(
        audio,
        beam_size=5,
        vad_filter=True,
        initial_prompt=(vocab.strip() or None),
    )

    srt_lines: list[str] = []
    clean_pairs: list[tuple[str, str]] = []
    for idx, seg in enumerate(segments, start=1):
        text = " ".join(seg.text.strip().split())
        if not text:
            continue
        srt_lines.append(f"{idx}\n{format_srt_ts(seg.start)} --> {format_srt_ts(seg.end)}\n{text}\n")
        clean_pairs.append((format_mmss(seg.start), text))

    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")
    txt_body = "\n".join(f"{ts} {txt}" for ts, txt in clean_pairs) if clean_pairs else "# [no speech detected]"
    txt_path.write_text(txt_body + "\n", encoding="utf-8")
    return clean_pairs


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser supporting 1 or more files/folders."""
    parser = argparse.ArgumentParser(
        description="Transcribe single media files, multiple folders, or nested master course folders offline."
    )
    parser.add_argument("targets", nargs="+", help="One or more video/audio files or folders to transcribe.")
    parser.add_argument("--out", default=None, help="Optional shared output folder (default: <target>\\_transcripts).")
    parser.add_argument("--model", default="small.en", help="Whisper model (default: small.en; large-v3-turbo for multilingual).")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Execution device.")
    parser.add_argument("--compute-type", default="auto", help="CTranslate2 compute precision (auto, int8, float16).")
    parser.add_argument("--vocab", default=DEFAULT_VOCAB, help="Domain vocabulary hint to improve accuracy.")
    parser.add_argument("--overwrite", action="store_true", help="Re-transcribe files even if .srt already exists.")
    return parser


def main() -> int:
    """Run batch transcription across all supplied files and folders."""
    args = build_arg_parser().parse_args()
    resolved_targets: list[Path] = []
    for raw in args.targets:
        p = Path(raw).expanduser().resolve()
        if not p.exists():
            print(f"Error: path not found: {p}", file=sys.stderr)
            return 1
        resolved_targets.append(p)

    all_batches: list[tuple[Path, Path, list[tuple[str, Path, list[Path]]]]] = []
    total_videos = 0
    for target in resolved_targets:
        mods = discover_modules(target)
        if not mods:
            print(f"Warning: no supported media files found at {target}", file=sys.stderr)
            continue
        base_out = Path(args.out).expanduser().resolve() if args.out else (
            (target.parent / "_transcripts") if target.is_file() else (target / "_transcripts")
        )
        all_batches.append((target, base_out, mods))
        total_videos += sum(len(items) for _, _, items in mods)

    if total_videos == 0:
        print("No supported media files found across provided targets.", file=sys.stderr)
        return 1

    device, compute_type = choose_device_and_compute(args.device, args.compute_type)
    print(f"Found {total_videos} media file(s) across {len(all_batches)} target(s).")
    print(f"Loading model '{args.model}' on device={device} ({compute_type})...")
    model = WhisperModel(args.model, device=device, compute_type=compute_type)

    done = 0
    skipped_errors = 0
    for target, out_dir, modules in all_batches:
        per_video_dir = out_dir / "_per_video"
        out_dir.mkdir(parents=True, exist_ok=True)
        screen_cues: list[str] = [
            "# Detected High-Signal Screen & Prompt Cues\n",
            "| Module | Video & Time | Spoken Cue |",
            "| :--- | :--- | :--- |",
        ]

        for module_name, rel_root, media_files in modules:
            print(f"\n--- Module: {module_name} ({len(media_files)} file(s)) ---")
            mod_slug = slugify(module_name)
            combined_chunks: list[str] = [f"# {module_name} - Combined Transcript\n"]

            for idx, media_path in enumerate(media_files, start=1):
                done += 1
                rel_lesson = media_path.relative_to(rel_root)
                stem = rel_lesson.with_suffix("")
                srt_path = win_long_path(per_video_dir / f"{stem}.srt")
                txt_path = win_long_path(per_video_dir / f"{stem}.txt")

                t0 = time.time()
                cached = not args.overwrite and is_lesson_cached(srt_path, txt_path)
                try:
                    pairs = transcribe_lesson(model, media_path, srt_path, txt_path, args.vocab, args.overwrite)
                except Exception as exc:
                    skipped_errors += 1
                    print(f"[{done}/{total_videos}] ERROR skipped {rel_lesson}: {exc}", file=sys.stderr)
                    continue
                elapsed = time.time() - t0
                tag = "cached" if cached else f"{elapsed:.1f}s"
                print(f"[{done}/{total_videos}] {rel_lesson} ({len(pairs)} lines, {tag})")

                combined_chunks.append(f"\n=== FILE {idx:02d}: {media_path.name} ===\n")
                last_cue_sec = -999
                for ts, line in pairs:
                    combined_chunks.append(f"{ts} {line}\n")
                    if SCREEN_CUE_REGEX.search(line):
                        parts = [int(p) for p in ts.strip("[]").split(":")]
                        sec = (parts[0] * 3600 + parts[1] * 60 + parts[2]) if len(parts) == 3 else (parts[0] * 60 + parts[1])
                        if sec - last_cue_sec >= 20:
                            clean_line = line.replace("|", "/")
                            screen_cues.append(f"| {module_name} | `{rel_lesson.as_posix()} {ts}` | {clean_line} |")
                            last_cue_sec = sec

            combined_path = win_long_path(out_dir / f"{mod_slug}_COMBINED.txt")
            combined_path.write_text("".join(combined_chunks), encoding="utf-8")
            print(f"Saved merged file: {combined_path}")

        cues_path = win_long_path(out_dir / "SCREEN_CUES.md")
        cues_path.write_text("\n".join(screen_cues) + "\n", encoding="utf-8")
        print(f"Saved screen cues: {cues_path}")

    print(f"\nAll done. Processed {done - skipped_errors}/{total_videos} (skipped {skipped_errors} errors).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
