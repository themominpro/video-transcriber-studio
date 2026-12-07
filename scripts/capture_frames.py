"""Extract keyframe screenshots from course or YouTube videos using SCREEN_CUES.md or explicit timestamps."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

MEDIA_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".m4v", ".avi"}

TABLE_CUE_RE = re.compile(
    r"^\|\s*([^|]+?)\s*\|\s*`?([^`|]+?)\s+\[(\d+:\d+(?::\d+)?)\]`?\s*\|\s*(.+?)\s*\|$"
)
BULLET_CUE_RE = re.compile(
    r"^-\s+`([^`]+)`\s*\|\s*`([^`]+)`\s*`\[(\d+:\d+(?::\d+)?)\]`\s*(?:--|—|â€”|-)\s*(.+)$"
)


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


def ts_to_seconds(ts: str) -> int:
    """Convert MM:SS or HH:MM:SS into whole seconds."""
    parts = [int(p) for p in ts.strip("[]").split(":")]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    raise ValueError(f"Invalid timestamp: {ts}")


def seconds_to_label(seconds: int) -> str:
    """Format whole seconds into MM:SS or HH:MM:SS."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def resolve_video_path(course_dir: Path, video_arg: str) -> Path | None:
    """Resolve an explicit video path directly, inside course_dir, or by basename lookup."""
    direct = Path(video_arg).expanduser()
    if direct.is_file():
        return direct.resolve()
    nested = course_dir / video_arg
    if nested.is_file():
        return nested.resolve()
    media_idx = index_media_files(course_dir)
    return media_idx.get(Path(video_arg).name.lower())


def safe_slug(text: str) -> str:
    """Create a safe filename slug."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-") or "frame"


def parse_cues_file(cues_path: Path) -> list[tuple[str, str, str, str]]:
    """Parse table or bullet SCREEN_CUES.md into (module, filename, ts, text) tuples."""
    cues: list[tuple[str, str, str, str]] = []
    for raw_line in cues_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        m_tbl = TABLE_CUE_RE.match(line)
        if m_tbl and m_tbl.group(1) not in {"Module", ":---"}:
            cues.append((m_tbl.group(1), m_tbl.group(2).strip(), m_tbl.group(3), m_tbl.group(4)))
            continue
        m_bul = BULLET_CUE_RE.match(line)
        if m_bul:
            cues.append((m_bul.group(1), m_bul.group(2).strip(), m_bul.group(3), m_bul.group(4)))
    return cues


def index_media_files(course_dir: Path) -> dict[str, Path]:
    """Map media basenames (lower) inside course_dir to full Paths (legacy helper)."""
    mapping: dict[str, Path] = {}
    for p in course_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS:
            mapping[p.name.lower()] = p
    return mapping


def build_media_lookup(course_dir: Path) -> tuple[dict[str, Path], dict[tuple[str, str], Path], dict[str, list[Path]]]:
    """Build disambiguated lookups by relative path, (module, basename), and basename list."""
    by_rel: dict[str, Path] = {}
    by_mod: dict[tuple[str, str], Path] = {}
    by_name: dict[str, list[Path]] = {}
    for p in sorted(course_dir.rglob("*")):
        if not (p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS):
            continue
        rel = p.relative_to(course_dir).as_posix().lower()
        by_rel[rel] = p
        mod = p.relative_to(course_dir).parts[0].lower() if len(p.relative_to(course_dir).parts) > 1 else course_dir.name.lower()
        by_mod[(mod, p.name.lower())] = p
        by_mod[(p.parent.name.lower(), p.name.lower())] = p
        by_name.setdefault(p.name.lower(), []).append(p)
    return by_rel, by_mod, by_name


def resolve_cue_video(
    course_dir: Path,
    mod_name: str,
    fname_or_rel: str,
    by_rel: dict[str, Path],
    by_mod: dict[tuple[str, str], Path],
    by_name: dict[str, list[Path]],
) -> Path | None:
    """Resolve a SCREEN_CUES entry without colliding when multiple modules share e.g. 01 Intro.mp4."""
    norm = fname_or_rel.replace("\\", "/").strip().lower()
    if norm in by_rel:
        return by_rel[norm]
    direct = course_dir / fname_or_rel
    if direct.is_file():
        return direct.resolve()
    base = Path(norm).name
    if (mod_name.strip().lower(), base) in by_mod:
        return by_mod[(mod_name.strip().lower(), base)]
    matches = by_name.get(base, [])
    return matches[0] if len(matches) == 1 else None


def interleave_by_module(jobs: list[tuple[Path, str, int, str]]) -> list[tuple[Path, str, int, str]]:
    """Round-robin jobs across modules so Module 1 cannot starve later modules under --max-frames."""
    buckets: dict[str, list[tuple[Path, str, int, str]]] = {}
    for job in jobs:
        buckets.setdefault(job[1], []).append(job)
    ordered: list[tuple[Path, str, int, str]] = []
    keys = list(buckets.keys())
    while any(buckets[k] for k in keys):
        for k in keys:
            if buckets[k]:
                ordered.append(buckets[k].pop(0))
    return ordered


def frame_fingerprint(ffmpeg: str, png_path: Path) -> np.ndarray:
    """Build a 32x18 grayscale fingerprint of a PNG frame, masking the bottom-right webcam corner."""
    cmd = [
        ffmpeg,
        "-v", "error",
        "-i", str(png_path),
        "-vf", "scale=32:18,format=gray",
        "-f", "rawvideo",
        "-",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if res.returncode != 0 or len(res.stdout) < 32 * 18:
        raise RuntimeError(f"Failed to fingerprint {png_path.name}")
    grid = np.frombuffer(res.stdout[: 32 * 18], dtype=np.uint8).astype(np.float32).reshape(18, 32).copy()
    # Mask bottom-right webcam bubble region so speaker hand/head motion does not look like a new slide.
    grid[12:, 22:] = 0.0
    return grid


def is_duplicate_frame(fp_a: np.ndarray, fp_b: np.ndarray, threshold: float = 0.045) -> bool:
    """Return True if two frame fingerprints are visually near-identical (>95.5% same)."""
    diff = float(np.mean(np.abs(fp_a - fp_b))) / 255.0
    return diff < threshold


def detect_scene_changes(
    ffmpeg: str,
    video_path: Path,
    min_gap_sec: int = 20,
    threshold: float = 0.35,
    max_scenes: int = 12,
) -> list[int]:
    """Detect silent slide/tab switches at 0.5 fps using FFmpeg scene-change scoring."""
    cmd = [
        ffmpeg,
        "-v", "info",
        "-i", str(video_path),
        "-vf", f"fps=0.5,select='gt(scene,{threshold})',showinfo",
        "-f", "null",
        "-",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace", check=False)
    secs: list[int] = []
    last_sec = -999
    for m in re.finditer(r"pts_time:(\d+(?:\.\d+)?)", res.stderr or ""):
        sec = int(float(m.group(1)))
        if sec - last_sec >= min_gap_sec:
            secs.append(sec)
            last_sec = sec
            if len(secs) >= max_scenes:
                break
    return secs


def grab_frame(ffmpeg: str, video_path: Path, seconds: int, out_png: Path) -> None:
    """Extract a single high-quality PNG keyframe from video_path at seconds."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-ss",
        str(seconds),
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-q:v",
        "2",
        str(out_png),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if res.returncode != 0 or not out_png.is_file() or out_png.stat().st_size == 0:
        err = res.stderr.decode("utf-8", errors="replace")[-300:]
        raise RuntimeError(f"ffmpeg frame grab failed for {video_path.name} @ {seconds}s: {err}")


def main() -> int:
    """Capture frames from SCREEN_CUES.md or explicit --video + --timestamps."""
    parser = argparse.ArgumentParser(description="Capture PNG screenshots from flagged course timestamps.")
    parser.add_argument("course_dir", nargs="?", default=".", help="Root folder containing course videos.")
    parser.add_argument("--cues", default=None, help="Path to SCREEN_CUES.md (default: <course_dir>\\_transcripts\\SCREEN_CUES.md).")
    parser.add_argument("--video", default=None, help="Explicit video file to capture (overrides --cues).")
    parser.add_argument("--timestamps", default="", help="Comma-separated MM:SS list when using --video.")
    parser.add_argument("--out", default=None, help="Output folder (default: <course_dir>\\_transcripts\\_frames).")
    parser.add_argument("--after", type=int, default=0, help="Also capture N seconds after each cue to catch scrolled prompts (e.g. 8).")
    parser.add_argument("--max-frames", type=int, default=50, help="Cap on frames captured per run (0 = unlimited).")
    parser.add_argument("--no-dedupe", action="store_true", help="Disable automatic visual duplicate frame skipping.")
    parser.add_argument("--silent-slides", action="store_true", help="Also scan videos at 0.5 fps for silent slide/screen changes.")
    args = parser.parse_args()

    ffmpeg = find_ffmpeg()
    course_dir = Path(args.course_dir).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve() if args.out else course_dir / "_transcripts" / "_frames"

    raw_jobs: list[tuple[Path, str, int, str]] = []
    if args.video:
        vpath = resolve_video_path(course_dir, args.video)
        if not vpath:
            print(f"Error: video not found: {args.video} (checked directly and inside {course_dir})", file=sys.stderr)
            return 1
        for ts in [t.strip() for t in args.timestamps.split(",") if t.strip()]:
            raw_jobs.append((vpath, vpath.parent.name, ts_to_seconds(ts), "Manual capture"))
    else:
        cues_path = Path(args.cues).expanduser().resolve() if args.cues else course_dir / "_transcripts" / "SCREEN_CUES.md"
        if not cues_path.is_file():
            print(f"Error: SCREEN_CUES.md not found: {cues_path}", file=sys.stderr)
            return 1
        by_rel, by_mod, by_name = build_media_lookup(course_dir)
        for mod, fname, ts, note in parse_cues_file(cues_path):
            vpath = resolve_cue_video(course_dir, mod, fname, by_rel, by_mod, by_name)
            if vpath:
                raw_jobs.append((vpath, mod, ts_to_seconds(ts), note))
        if args.silent_slides:
            seen_by_v: dict[Path, list[int]] = {}
            for vp, _, s, _ in raw_jobs:
                seen_by_v.setdefault(vp, []).append(s)
            for vp in sorted(set(by_rel.values())):
                mod_lbl = vp.relative_to(course_dir).parts[0] if len(vp.relative_to(course_dir).parts) > 1 else course_dir.name
                for sc_sec in detect_scene_changes(ffmpeg, vp):
                    if all(abs(sc_sec - ex) >= 18 for ex in seen_by_v.get(vp, [])):
                        raw_jobs.append((vp, mod_lbl, sc_sec, "Silent slide / screen change"))
                        seen_by_v.setdefault(vp, []).append(sc_sec)

    raw_jobs = interleave_by_module(raw_jobs)
    jobs: list[tuple[Path, str, int, str]] = []
    for vpath, mod, sec, note in raw_jobs:
        jobs.append((vpath, mod, sec, note))
        if args.after > 0:
            jobs.append((vpath, mod, sec + args.after, f"{note} (+{args.after}s scroll check)"))

    if not jobs:
        print("No matching cues or timestamps found.")
        return 0

    index_lines = ["# Captured Keyframes\n", "| Video & Time | File | Spoken Cue |", "| :--- | :--- | :--- |"]
    kept_fps: dict[str, list[np.ndarray]] = {}
    saved_count = 0
    skipped_dupes = 0

    for i, (vpath, mod, sec, note) in enumerate(jobs, 1):
        if args.max_frames > 0 and saved_count >= args.max_frames:
            break
        ts = seconds_to_label(sec)
        ts_slug = ts.replace(":", "-")
        png_name = f"{saved_count + 1:02d}_{safe_slug(vpath.stem)}_{ts_slug}.png"
        png_path = out_dir / png_name
        try:
            grab_frame(ffmpeg, vpath, sec, png_path)
        except Exception:
            continue
        if not args.no_dedupe:
            try:
                fp = frame_fingerprint(ffmpeg, png_path)
                prev_list = kept_fps.setdefault(str(vpath), [])
                if any(is_duplicate_frame(fp, prev_fp) for prev_fp in prev_list):
                    png_path.unlink(missing_ok=True)
                    skipped_dupes += 1
                    continue
                prev_list.append(fp)
            except Exception:
                pass
        saved_count += 1
        print(f"[{saved_count}] Saved {png_name} ({png_path.stat().st_size // 1024} KB)")
        index_lines.append(f"| {vpath.name} [{ts}] | `{png_name}` | {note} |")

    index_path = out_dir / "FRAMES-INDEX.md"
    index_path.write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    print(f"Done. Saved {saved_count} frame(s), skipped {skipped_dupes} duplicate(s). Index: {index_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
