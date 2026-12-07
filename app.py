"""Local SaaS-style desktop server for Video Transcriber Studio (RTX GPU + FFmpeg)."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Force IPv4-first DNS resolution so HuggingFace model downloads never stall on broken IPv6 routes.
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

MODEL_SIZE_MB = {
    "small.en": 485,
    "medium.en": 1530,
    "large-v3-turbo": 1620,
}


def model_cache_dir(model_name: str) -> Path | None:
    """Return local HuggingFace cache folder for a faster-whisper model if present."""
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    if not hub.is_dir():
        return None
    suffix = model_name.lower()
    for d in hub.glob("models--*"):
        if d.is_dir() and d.name.lower().endswith(suffix):
            return d
    return None


def is_model_cached(model_name: str) -> bool:
    """Return True if the model's weights (model.bin) are already downloaded locally."""
    d = model_cache_dir(model_name)
    if not d:
        return False
    return any(p.name == "model.bin" and p.stat().st_size > 10_000_000 for p in d.rglob("model.bin"))


def folder_size_mb(path: Path | None) -> float:
    """Return total size in MB of all files (including .incomplete blobs) inside path."""
    if not path or not path.is_dir():
        return 0.0
    total = 0
    for f in path.rglob("*"):
        try:
            if f.is_file():
                total += f.stat().st_size
        except OSError:
            pass
    return total / 1_048_576.0

APP_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
UI_INDEX = APP_DIR / "ui" / "index.html"
LOCAL_SCRIPTS = APP_DIR / "scripts"
if str(LOCAL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(LOCAL_SCRIPTS))

import capture_frames as cf  # noqa: E402
import transcribe_media as tm  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

STATE_LOCK = threading.Lock()
MODEL_LOCK = threading.Lock()
PICKER_LOCK = threading.Lock()

MODEL_CACHE: dict[tuple[str, str, str], WhisperModel] = {}
ALLOWED_OUTPUT_ROOTS: set[Path] = set()

JOB_STATE: dict = {
    "running": False,
    "stop_requested": False,
    "state": "idle",
    "message": "Ready",
    "done": 0,
    "total": 0,
    "started_at": 0.0,
    "elapsed_sec": 0.0,
    "items": [],
    "error": None,
    "results": {"out_dirs": [], "frames_dirs": [], "combined_files": [], "cues": [], "frames": [], "videos": []},
}


def detect_gpu_name() -> str:
    """Return NVIDIA GPU display name if nvidia-smi is available."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=3,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().splitlines()[0].strip()
    except Exception:
        pass
    return "CUDA GPU"


def run_pick_dialog_worker(mode: str, out_file: str) -> int:
    """Run native Windows folder or multi-file picker and write JSON result to out_file."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    if mode == "folder":
        picked = filedialog.askdirectory(title="Select Folder or Master Course Folder")
        result = [picked] if picked else []
    else:
        exts = " ".join(f"*{e}" for e in sorted(tm.MEDIA_EXTENSIONS))
        picked = filedialog.askopenfilenames(
            title="Select Video or Audio Files",
            filetypes=[("Media Files", exts), ("All Files", "*.*")],
        )
        result = list(picked)
    root.destroy()
    Path(out_file).write_text(json.dumps(result), encoding="utf-8")
    return 0


def pick_native_dialog(mode: str) -> list[str]:
    """Launch a topmost native Windows folder or multi-file picker safely in a child process."""
    import tempfile

    with PICKER_LOCK:
        fd, tmp_path = tempfile.mkstemp(prefix="vts_pick_", suffix=".json")
        os.close(fd)
        try:
            cmd = (
                [sys.executable, "--pick-dialog", mode, "--pick-out", tmp_path]
                if getattr(sys, "frozen", False)
                else [sys.executable, str(Path(__file__).resolve()), "--pick-dialog", mode, "--pick-out", tmp_path]
            )
            kwargs: dict = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "check": False}
            if os.name == "nt":
                kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            res = subprocess.run(cmd, **kwargs)
            if res.returncode != 0:
                return []
            raw = Path(tmp_path).read_text(encoding="utf-8").strip()
            return json.loads(raw) if raw else []
        except Exception:
            return []
        finally:
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except OSError:
                pass


def scan_target(raw_path: str) -> dict:
    """Inspect a file or folder and count media files and already-cached SRTs."""
    target = Path(raw_path).expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"Path not found: {target}")
    mods = tm.discover_modules(target)
    out_dir = (target.parent / "_transcripts") if target.is_file() else (target / "_transcripts")
    per_video_dir = out_dir / "_per_video"

    total = 0
    cached = 0
    mod_names: list[str] = []
    for mod_name, rel_root, files in mods:
        mod_names.append(mod_name)
        for f in files:
            total += 1
            rel = f.relative_to(rel_root).with_suffix("")
            srt_p = tm.win_long_path(per_video_dir / f"{rel}.srt")
            txt_p = tm.win_long_path(per_video_dir / f"{rel}.txt")
            if tm.is_lesson_cached(srt_p, txt_p):
                cached += 1

    return {
        "path": str(target),
        "name": target.name,
        "kind": "file" if target.is_file() else "folder",
        "modules": mod_names,
        "total_files": total,
        "cached_files": cached,
    }


def get_model(model_name: str, device: str, compute_type: str) -> WhisperModel:
    """Load and cache WhisperModel so back-to-back runs start instantly."""
    key = (model_name, device, compute_type)
    with MODEL_LOCK:
        if key not in MODEL_CACHE:
            MODEL_CACHE[key] = WhisperModel(model_name, device=device, compute_type=compute_type)
        return MODEL_CACHE[key]


def is_allowed_path(candidate: Path) -> bool:
    """Ensure local file reads stay strictly inside generated output folders."""
    raw = str(candidate)
    if raw.startswith("\\\\?\\"):
        candidate = Path(raw[4:])
    resolved = candidate.resolve()
    for root in ALLOWED_OUTPUT_ROOTS:
        try:
            resolved.relative_to(root.resolve())
            return True
        except ValueError:
            continue
    return False


def run_job_worker(payload: dict) -> None:
    """Background worker running GPU transcription, SCREEN_CUES, and optional frame capture."""
    started = time.time()
    try:
        targets = [Path(p).expanduser().resolve() for p in payload.get("targets", [])]
        model_name = payload.get("model") or "small.en"
        req_device = payload.get("device") or "auto"
        overwrite = bool(payload.get("overwrite", False))
        capture_on = bool(payload.get("capture_frames", True))
        dedupe_on = bool(payload.get("dedupe_frames", True))
        silent_slides_on = bool(payload.get("silent_slides", True))
        after_sec = max(0, int(payload.get("after_sec", 8)))
        max_frames = max(0, int(payload.get("max_frames", 50)))
        vocab = (payload.get("vocab") or "").strip()
        custom_out = payload.get("out_dir")

        batches: list[tuple[Path, Path, list[tuple[str, Path, list[Path]]]]] = []
        total_files = 0
        for target in targets:
            mods = tm.discover_modules(target)
            if not mods:
                continue
            out_dir = Path(custom_out).expanduser().resolve() if custom_out else (
                (target.parent / "_transcripts") if target.is_file() else (target / "_transcripts")
            )
            batches.append((target, out_dir, mods))
            total_files += sum(len(fs) for _, _, fs in mods)

        if total_files == 0:
            with STATE_LOCK:
                JOB_STATE["running"] = False
                JOB_STATE["state"] = "error"
                JOB_STATE["error"] = "No supported video or audio files found in selected targets."
                JOB_STATE["message"] = JOB_STATE["error"]
                JOB_STATE["elapsed_sec"] = time.time() - started
            return

        cached_before = is_model_cached(model_name)
        est_mb = MODEL_SIZE_MB.get(model_name, 1000)
        with STATE_LOCK:
            JOB_STATE["total"] = total_files
            JOB_STATE["message"] = (
                f"Loading {model_name}..." if cached_before
                else f"Downloading {model_name} (first time, ~{est_mb} MB)..."
            )
            JOB_STATE["elapsed_sec"] = time.time() - started

        device, compute_type = tm.choose_device_and_compute(req_device, "auto")
        stop_watch = threading.Event()

        def _watch_download() -> None:
            while not stop_watch.wait(1.0):
                d = model_cache_dir(model_name)
                mb = folder_size_mb(d)
                with STATE_LOCK:
                    if not JOB_STATE["running"]:
                        return
                    JOB_STATE["elapsed_sec"] = time.time() - started
                    if not cached_before:
                        JOB_STATE["message"] = f"Downloading {model_name} (one-time)... {mb:.0f} / ~{est_mb} MB"

        if not cached_before:
            threading.Thread(target=_watch_download, daemon=True).start()
        try:
            model = get_model(model_name, device, compute_type)
        finally:
            stop_watch.set()
        ffmpeg = cf.find_ffmpeg() if capture_on else None

        done = 0
        out_dirs: list[str] = []
        frames_dirs: list[str] = []
        combined_files: list[dict] = []
        all_cues: list[dict] = []
        all_frames: list[dict] = []
        all_videos: list[dict] = []
        skipped_dupes = 0
        skipped_errors = 0

        for target, out_dir, modules in batches:
            out_dir.mkdir(parents=True, exist_ok=True)
            ALLOWED_OUTPUT_ROOTS.add(out_dir.resolve())
            if str(out_dir) not in out_dirs:
                out_dirs.append(str(out_dir))
            per_video_dir = out_dir / "_per_video"

            screen_cues_lines = [
                "# Detected High-Signal Screen & Prompt Cues\n",
                "| Module | Video & Time | Spoken Cue |",
                "| :--- | :--- | :--- |",
            ]
            cue_jobs: list[tuple[Path, str, int, str]] = []
            batch_records: list[tuple[str, Path, list[tuple[str, str]]]] = []

            for mod_name, rel_root, media_files in modules:
                mod_slug = tm.slugify(mod_name)
                combined_chunks = [f"# {mod_name} - Combined Transcript\n"]

                for idx, media_path in enumerate(media_files, start=1):
                    with STATE_LOCK:
                        if JOB_STATE["stop_requested"]:
                            JOB_STATE["message"] = "Stopped cleanly by user"
                            JOB_STATE["state"] = "stopped"
                            JOB_STATE["running"] = False
                            JOB_STATE["elapsed_sec"] = time.time() - started
                            return
                        JOB_STATE["message"] = f"Transcribing {media_path.name} on {device.upper()}..."
                        JOB_STATE["elapsed_sec"] = time.time() - started

                    rel_lesson = media_path.relative_to(rel_root)
                    stem = rel_lesson.with_suffix("")
                    srt_path = tm.win_long_path(per_video_dir / f"{stem}.srt")
                    txt_path = tm.win_long_path(per_video_dir / f"{stem}.txt")

                    t0 = time.time()
                    was_cached = not overwrite and tm.is_lesson_cached(srt_path, txt_path)
                    try:
                        pairs = tm.transcribe_lesson(model, media_path, srt_path, txt_path, vocab, overwrite)
                    except Exception as file_exc:
                        done += 1
                        skipped_errors += 1
                        with STATE_LOCK:
                            JOB_STATE["done"] = done
                            JOB_STATE["elapsed_sec"] = time.time() - started
                            JOB_STATE["items"].append({
                                "label": str(rel_lesson),
                                "status": "error",
                                "detail": f"Skipped · {str(file_exc)[:60]}",
                            })
                        continue
                    dt = time.time() - t0
                    done += 1
                    batch_records.append((mod_name, media_path, pairs))
                    if media_path.suffix.lower() in cf.MEDIA_EXTENSIONS:
                        all_videos.append({"name": media_path.name, "path": str(media_path), "out_dir": str(out_dir)})

                    combined_chunks.append(f"\n=== FILE {idx:02d}: {media_path.name} ===\n")
                    last_cue_sec = -999
                    video_cue_secs: list[int] = []
                    for ts, line in pairs:
                        combined_chunks.append(f"{ts} {line}\n")
                        if tm.SCREEN_CUE_REGEX.search(line):
                            parts = [int(x) for x in ts.strip("[]").split(":")]
                            sec = (parts[0] * 3600 + parts[1] * 60 + parts[2]) if len(parts) == 3 else (parts[0] * 60 + parts[1])
                            if sec - last_cue_sec >= 20:
                                clean_line = line.replace("|", "/")
                                screen_cues_lines.append(f"| {mod_name} | `{rel_lesson.as_posix()} {ts}` | {clean_line} |")
                                all_cues.append({"module": mod_name, "video": media_path.name, "ts": ts.strip("[]"), "cue": clean_line})
                                if media_path.suffix.lower() in cf.MEDIA_EXTENSIONS:
                                    cue_jobs.append((media_path, mod_name, sec, clean_line))
                                    video_cue_secs.append(sec)
                                    if after_sec > 0:
                                        cue_jobs.append((media_path, mod_name, sec + after_sec, f"{clean_line} (+{after_sec}s scroll)"))
                                        video_cue_secs.append(sec + after_sec)
                                last_cue_sec = sec

                    if capture_on and silent_slides_on and ffmpeg and media_path.suffix.lower() in cf.MEDIA_EXTENSIONS:
                        with STATE_LOCK:
                            JOB_STATE["message"] = f"Scanning silent slide changes in {media_path.name}..."
                            JOB_STATE["elapsed_sec"] = time.time() - started
                        try:
                            for sc_sec in cf.detect_scene_changes(ffmpeg, media_path):
                                if all(abs(sc_sec - existing) >= 18 for existing in video_cue_secs):
                                    ts_lbl = cf.seconds_to_label(sc_sec)
                                    cue_jobs.append((media_path, mod_name, sc_sec, "Silent slide / screen change"))
                                    video_cue_secs.append(sc_sec)
                                    screen_cues_lines.append(f"| {mod_name} | `{rel_lesson.as_posix()} [{ts_lbl}]` | Silent slide / screen change |")
                                    all_cues.append({"module": mod_name, "video": media_path.name, "ts": ts_lbl, "cue": "Silent slide / screen change"})
                        except Exception:
                            pass

                    with STATE_LOCK:
                        JOB_STATE["done"] = done
                        JOB_STATE["elapsed_sec"] = time.time() - started
                        JOB_STATE["items"].append({
                            "label": str(rel_lesson),
                            "status": "cached" if was_cached else "done",
                            "detail": "Cached" if was_cached else f"Done · {dt:.1f}s ({len(pairs)} lines)",
                        })

                combined_raw = out_dir / f"{mod_slug}_COMBINED.txt"
                tm.win_long_path(combined_raw).write_text("".join(combined_chunks), encoding="utf-8")
                combined_files.append({"name": f"{mod_name} ({combined_raw.name})", "path": str(combined_raw)})

            cues_path = tm.win_long_path(out_dir / "SCREEN_CUES.md")
            cues_path.write_text("\n".join(screen_cues_lines) + "\n", encoding="utf-8")

            saved_by_video: dict[str, list[tuple[int, str, str]]] = {}
            if capture_on and cue_jobs and ffmpeg:
                frames_dir = out_dir / "_frames"
                frames_dir.mkdir(parents=True, exist_ok=True)
                ALLOWED_OUTPUT_ROOTS.add(frames_dir.resolve())
                if str(frames_dir) not in frames_dirs:
                    frames_dirs.append(str(frames_dir))
                ordered_jobs = cf.interleave_by_module(cue_jobs)
                idx_lines = ["# Captured Keyframes\n", "| Video & Time | File | Spoken Cue |", "| :--- | :--- | :--- |"]
                kept_fps: dict[str, list] = {}
                saved_idx = 0
                for i, (vpath, mod_name, sec, note) in enumerate(ordered_jobs, 1):
                    if max_frames > 0 and saved_idx >= max_frames:
                        break
                    with STATE_LOCK:
                        if JOB_STATE["stop_requested"]:
                            break
                        JOB_STATE["message"] = f"Capturing screenshot {saved_idx + 1} ({vpath.name})..."
                        JOB_STATE["elapsed_sec"] = time.time() - started
                    ts_lbl = cf.seconds_to_label(sec)
                    png_name = f"{saved_idx + 1:02d}_{cf.safe_slug(vpath.stem)}_{ts_lbl.replace(':', '-')}.png"
                    png_path = frames_dir / png_name
                    try:
                        cf.grab_frame(ffmpeg, vpath, sec, png_path)
                    except Exception:
                        continue  # skip e.g. +8s past end of short clip without aborting job

                    if dedupe_on:
                        try:
                            fp = cf.frame_fingerprint(ffmpeg, png_path)
                            prev_list = kept_fps.setdefault(str(vpath), [])
                            if any(cf.is_duplicate_frame(fp, prev_fp) for prev_fp in prev_list):
                                png_path.unlink(missing_ok=True)
                                skipped_dupes += 1
                                continue
                            prev_list.append(fp)
                        except Exception:
                            pass

                    saved_idx += 1
                    idx_lines.append(f"| {vpath.name} [{ts_lbl}] | `{png_name}` | {note} |")
                    all_frames.append({"name": png_name, "video": vpath.name, "ts": ts_lbl, "cue": note, "path": str(png_path)})
                    saved_by_video.setdefault(str(vpath), []).append((sec, png_name, note))
                (frames_dir / "FRAMES-INDEX.md").write_text("\n".join(idx_lines) + "\n", encoding="utf-8")

            # Build inline VISUAL_NOTES.md (transcript + screenshots embedded at exact timestamps)
            vn_lines = ["# Visual Notes & Transcripts\n"]
            last_mod = None
            for mod_name, mpath, pairs in batch_records:
                if mod_name != last_mod:
                    vn_lines.append(f"\n## {mod_name}\n")
                    last_mod = mod_name
                vn_lines.append(f"\n### {mpath.name}\n")
                v_frames = sorted(saved_by_video.get(str(mpath), []), key=lambda x: x[0])
                f_idx = 0
                for ts, line in pairs:
                    parts = [int(x) for x in ts.strip("[]").split(":")]
                    cur_sec = (parts[0] * 3600 + parts[1] * 60 + parts[2]) if len(parts) == 3 else (parts[0] * 60 + parts[1])
                    while f_idx < len(v_frames) and v_frames[f_idx][0] <= cur_sec:
                        f_sec, f_name, f_note = v_frames[f_idx]
                        vn_lines.append(f"\n![{f_name}](_frames/{f_name})\n> **[{cf.seconds_to_label(f_sec)}]** *{f_note}*\n")
                        f_idx += 1
                    vn_lines.append(f"- `{ts}` {line}")
                while f_idx < len(v_frames):
                    f_sec, f_name, f_note = v_frames[f_idx]
                    vn_lines.append(f"\n![{f_name}](_frames/{f_name})\n> **[{cf.seconds_to_label(f_sec)}]** *{f_note}*\n")
                    f_idx += 1
            vn_path = out_dir / "VISUAL_NOTES.md"
            tm.win_long_path(vn_path).write_text("\n".join(vn_lines) + "\n", encoding="utf-8")
            combined_files.append({"name": f"Visual Notes — Inline Screenshots ({vn_path.name})", "path": str(vn_path)})

        with STATE_LOCK:
            JOB_STATE["running"] = False
            JOB_STATE["state"] = "done"
            skip_note = f" ({skipped_errors} skipped)" if skipped_errors else ""
            JOB_STATE["message"] = f"Completed {done} file(s) on {device.upper()}{skip_note}"
            JOB_STATE["elapsed_sec"] = time.time() - started
            JOB_STATE["results"] = {
                "out_dirs": out_dirs,
                "frames_dirs": frames_dirs,
                "combined_files": combined_files,
                "cues": all_cues,
                "frames": all_frames,
                "videos": all_videos,
                "skipped_dupes": skipped_dupes,
                "skipped_errors": skipped_errors,
            }
    except Exception as exc:
        with STATE_LOCK:
            JOB_STATE["running"] = False
            JOB_STATE["state"] = "error"
            JOB_STATE["error"] = str(exc)
            JOB_STATE["message"] = f"Error: {exc}"
            JOB_STATE["elapsed_sec"] = time.time() - started


class StudioHandler(BaseHTTPRequestHandler):
    """HTTP API + static UI handler for Video Transcriber Studio."""

    def log_message(self, format: str, *args: object) -> None:
        return  # keep console clean

    def _send_json(self, data: dict, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            raw = UI_INDEX.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if parsed.path == "/api/health":
            cuda_ok = tm.can_load_cuda_libs()
            self._send_json({
                "ok": True,
                "cuda": cuda_ok,
                "gpu_name": detect_gpu_name() if cuda_ok else None,
                "ffmpeg": cf.find_ffmpeg(),
                "cached_models": [m for m in MODEL_SIZE_MB if is_model_cached(m)],
            })
            return

        if parsed.path == "/api/status":
            with STATE_LOCK:
                snap = dict(JOB_STATE)
                if snap["running"] and snap["started_at"]:
                    snap["elapsed_sec"] = time.time() - snap["started_at"]
            self._send_json(snap)
            return

        if parsed.path == "/api/read-text":
            qs = urllib.parse.parse_qs(parsed.query)
            raw_p = (qs.get("path") or [""])[0]
            p = Path(raw_p)
            lp = tm.win_long_path(p)
            if not raw_p or not lp.is_file() or not is_allowed_path(p):
                self._send_json({"error": "File not accessible"}, HTTPStatus.FORBIDDEN)
                return
            self._send_json({"text": lp.read_text(encoding="utf-8", errors="replace")})
            return

        if parsed.path == "/api/file":
            qs = urllib.parse.parse_qs(parsed.query)
            raw_p = (qs.get("path") or [""])[0]
            p = Path(raw_p)
            lp = tm.win_long_path(p)
            if not raw_p or not lp.is_file() or not is_allowed_path(p):
                self._send_json({"error": "File not accessible"}, HTTPStatus.FORBIDDEN)
                return
            ctype, _ = mimetypes.guess_type(str(p))
            raw = lp.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        try:
            if parsed.path == "/api/pick-folder":
                chosen = pick_native_dialog("folder")
                self._send_json({"path": chosen[0] if chosen else ""})
                return

            if parsed.path == "/api/pick-files":
                chosen = pick_native_dialog("files")
                self._send_json({"paths": chosen})
                return

            if parsed.path == "/api/scan":
                body = self._read_json()
                info = scan_target(body.get("path", ""))
                self._send_json(info)
                return

            if parsed.path == "/api/start":
                body = self._read_json()
                raw_targets = body.get("targets") or []
                if not raw_targets:
                    self._send_json({"error": "Select at least one video or folder first"}, HTTPStatus.BAD_REQUEST)
                    return
                with STATE_LOCK:
                    if JOB_STATE["running"]:
                        self._send_json({"error": "A job is already running"}, HTTPStatus.CONFLICT)
                        return
                    JOB_STATE.update({
                        "running": True,
                        "stop_requested": False,
                        "state": "running",
                        "message": "Starting job...",
                        "done": 0,
                        "total": 0,
                        "started_at": time.time(),
                        "elapsed_sec": 0.0,
                        "items": [],
                        "error": None,
                        "results": {"out_dirs": [], "frames_dirs": [], "combined_files": [], "cues": [], "frames": [], "videos": []},
                    })
                threading.Thread(target=run_job_worker, args=(body,), daemon=True).start()
                self._send_json({"ok": True})
                return

            if parsed.path == "/api/stop":
                with STATE_LOCK:
                    JOB_STATE["stop_requested"] = True
                self._send_json({"ok": True})
                return

            if parsed.path == "/api/grab-frame":
                body = self._read_json()
                video_str = (body.get("video") or "").strip()
                raw_ts = (body.get("timestamps") or "").strip()
                after_sec = max(0, int(body.get("after_sec", 0)))
                with STATE_LOCK:
                    vids = list((JOB_STATE.get("results") or {}).get("videos") or [])
                match = next((v for v in vids if v["path"] == video_str), None)
                if not match:
                    self._send_json({"error": "Video not found in current session"}, HTTPStatus.FORBIDDEN)
                    return
                ts_list = [t.strip() for t in raw_ts.split(",") if t.strip()]
                if not ts_list:
                    self._send_json({"error": "Enter at least one timestamp like 04:15"}, HTTPStatus.BAD_REQUEST)
                    return
                ffmpeg = cf.find_ffmpeg()
                vpath = Path(match["path"])
                frames_dir = Path(match["out_dir"]) / "_frames"
                frames_dir.mkdir(parents=True, exist_ok=True)
                ALLOWED_OUTPUT_ROOTS.add(frames_dir.resolve())
                added: list[dict] = []
                for ts in ts_list:
                    base_sec = cf.ts_to_seconds(ts)
                    targets_sec = [(base_sec, "Manual grab")]
                    if after_sec > 0:
                        targets_sec.append((base_sec + after_sec, f"Manual grab (+{after_sec}s)"))
                    for sec, note in targets_sec:
                        ts_lbl = cf.seconds_to_label(sec)
                        png_name = f"manual_{cf.safe_slug(vpath.stem)}_{ts_lbl.replace(':', '-')}.png"
                        png_path = frames_dir / png_name
                        try:
                            cf.grab_frame(ffmpeg, vpath, sec, png_path)
                        except Exception:
                            continue
                        item = {"name": png_name, "video": vpath.name, "ts": ts_lbl, "cue": note, "path": str(png_path)}
                        added.append(item)
                if not added:
                    self._send_json({"error": "Could not capture frame at that timestamp"}, HTTPStatus.BAD_REQUEST)
                    return
                with STATE_LOCK:
                    res_obj = JOB_STATE["results"]
                    res_obj.setdefault("frames", []).extend(added)
                    if str(frames_dir) not in res_obj.setdefault("frames_dirs", []):
                        res_obj["frames_dirs"].append(str(frames_dir))
                    updated_res = dict(res_obj)
                self._send_json({"ok": True, "added": added, "results": updated_res})
                return

            if parsed.path == "/api/open-folder":
                body = self._read_json()
                p = Path(body.get("path", ""))
                if not p.is_dir() or not is_allowed_path(p):
                    self._send_json({"error": "Folder not accessible"}, HTTPStatus.FORBIDDEN)
                    return
                if os.name == "nt":
                    os.startfile(str(p))
                self._send_json({"ok": True})
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)


def find_desktop_browser() -> str | None:
    """Locate Edge or Chrome for clean frameless --app desktop window mode."""
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    for path in candidates:
        if path.is_file():
            return str(path)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Video Transcriber Studio local app.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Port number (default: 8765).")
    parser.add_argument("--desktop", action="store_true", help="Open in a clean standalone desktop window (no tabs/URL bar).")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser window.")
    parser.add_argument("--pick-dialog", choices=["folder", "files"], help=argparse.SUPPRESS)
    parser.add_argument("--pick-out", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.pick_dialog and args.pick_out:
        return run_pick_dialog_worker(args.pick_dialog, args.pick_out)

    try:
        server = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    except OSError:
        server = ThreadingHTTPServer((args.host, 0), StudioHandler)

    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}/"

    use_desktop = args.desktop or getattr(sys, "frozen", False)
    if use_desktop and not args.no_browser:
        browser_exe = find_desktop_browser()
        if browser_exe:
            srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
            srv_thread.start()
            profile_dir = (
                Path.home() / ".video_transcriber_studio" / "profile"
                if getattr(sys, "frozen", False)
                else APP_DIR / ".desktop_profile"
            )
            profile_dir.mkdir(parents=True, exist_ok=True)
            proc = subprocess.Popen(
                [
                    browser_exe,
                    f"--app={url}",
                    "--window-size=1180,840",
                    f"--user-data-dir={profile_dir}",
                    "--no-first-run",
                    "--no-default-browser-check",
                ]
            )
            try:
                proc.wait()
            finally:
                server.shutdown()
                server.server_close()
            return 0

    print(f"Video Transcriber Studio running at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
