#!/usr/bin/env python3
"""Location-Agnostic Pure 1:1 Frame Conform Plate Preparer (CFR 24fps, All-Intra).

Enforces locked engineering invariants:
  - vidstab = OFF (zero motion stabilization warps)
  - minterpolate = OFF (zero optical-flow synthesis / ghosting)
  - Pure 1:1 Frame Conform CFR (`-vsync cfr`, `-g 1 -bf 0 -crf <crf>`)
  - Hard budget assertions per shot:
      * tail_handle_sec >= --tail-handle-sec (default 4.0s)
      * plate_frames >= frame_count + offset_frames (ZERO ping-pong / wrap-around)
  - Zero hardcoded project or location paths.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

LOGGER = logging.getLogger("prepare_plates")


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def require_binary(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise RuntimeError(f"Required binary '{name}' not found on PATH.")
    return path


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str == "0/0":
        return 0.0
    return float(Fraction(rate_str))


def probe_video_stream(ffprobe_bin: str, video_path: Path) -> dict[str, Any]:
    """Probe resolution, fps, pix_fmt, and exact frame count via ffprobe."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cmd = [
        ffprobe_bin,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,pix_fmt,duration",
        "-of", "json",
        str(video_path),
    ]
    data = json.loads(subprocess.check_output(cmd, text=True))
    streams = data.get("streams", [])
    if not streams:
        raise RuntimeError(f"No video stream found in {video_path}")
    st = streams[0]

    nb_frames_raw = st.get("nb_frames")
    if nb_frames_raw is not None and str(nb_frames_raw).isdigit():
        nb_frames = int(nb_frames_raw)
    else:
        cnt_cmd = [
            ffprobe_bin,
            "-v", "error",
            "-select_streams", "v:0",
            "-count_packets",
            "-show_entries", "stream=nb_read_packets",
            "-of", "json",
            str(video_path),
        ]
        cnt_st = json.loads(subprocess.check_output(cnt_cmd, text=True))["streams"][0]
        nb_frames = int(cnt_st["nb_read_packets"])

    return {
        "width": int(st["width"]),
        "height": int(st["height"]),
        "r_frame_rate": st.get("r_frame_rate"),
        "avg_frame_rate": st.get("avg_frame_rate"),
        "fps": _parse_fps(st.get("r_frame_rate")),
        "pix_fmt": st.get("pix_fmt"),
        "nb_frames": nb_frames,
        "duration_s": float(st.get("duration") or 0.0),
    }


def _resolve_shot_offset_frames(shot: dict[str, Any], fps: int) -> int:
    geom = shot.get("geometry") or {}
    if not bool(shot.get("upper_enabled", False)):
        return 0
    if "upper_temporal_offset_frames" in geom:
        offset_f = int(geom["upper_temporal_offset_frames"])
    elif "temporal_offset_sec" in shot:
        offset_f = int(round(float(shot["temporal_offset_sec"]) * fps))
    elif "temporal_offset_sec" in geom:
        offset_f = int(round(float(geom["temporal_offset_sec"]) * fps))
    else:
        offset_f = 0

    if offset_f < 0:
        raise ValueError(
            f"[{shot.get('id')}] Negative temporal offset ({offset_f}f) is forbidden (no ping-pong)."
        )
    if offset_f > fps:
        raise ValueError(
            f"[{shot.get('id')}] Temporal offset {offset_f}f exceeds 1.0s ({fps}f) invariant."
        )
    return offset_f


def _resolve_shot_frame_count(shot: dict[str, Any]) -> int:
    if "frame_count" in shot:
        return int(shot["frame_count"])
    if "frame_start" in shot and "frame_end" in shot:
        return int(shot["frame_end"]) - int(shot["frame_start"]) + 1
    raise KeyError(f"[{shot.get('id')}] Missing 'frame_count' (or 'frame_start'/'frame_end').")


def _build_conform_filter(src_fps: float, target_fps: int) -> str:
    """Build Pure 1:1 Frame Conform filter chain (ZERO vidstab, ZERO minterpolate)."""
    if src_fps >= 55.0 and target_fps <= 30:
        # 60fps -> every 2nd frame -> 1:1 CFR at target_fps
        return f"select='not(mod(n\\,2))',setpts=N/({target_fps}*TB)"
    # Standard 1:1 frame conform (e.g., 30fps -> 24fps 0.80x natural, or 24fps -> 24fps)
    return f"setpts=N/({target_fps}*TB)"


def conform_plate(
    ffmpeg_bin: str,
    src_path: Path,
    dst_path: Path,
    src_info: dict[str, Any],
    target_fps: int,
    crf: int,
    preset: str = "medium",
    dry_run: bool = False,
) -> list[str]:
    """Build and optionally execute All-Intra CFR conform command."""
    vf = _build_conform_filter(src_info["fps"], target_fps)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel", "warning",
        "-i", str(src_path),
        "-an",
        "-vf", vf,
        "-vsync", "cfr",
        "-r", str(target_fps),
        "-c:v", "libx264",
        "-preset", preset,
        "-crf", str(crf),
        "-g", "1",
        "-bf", "0",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(dst_path),
    ]
    if dry_run:
        LOGGER.info("[DRY-RUN] %s", " ".join(cmd))
        return cmd

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True)
    return cmd


def _find_input_plate(input_dir: Path, shot: dict[str, Any]) -> Path:
    """Resolve input source clip matching shot['source_plate'] or shot['plate'] or shot['id']."""
    candidates: list[Path] = []
    for key in ("source_plate", "plate"):
        val = shot.get(key)
        if val:
            p = Path(str(val))
            candidates.append(p if p.is_absolute() else (input_dir / p.name))
    sid = str(shot.get("id", ""))
    if sid:
        for ext in (".mp4", ".mov", ".mkv", ".avi", ".webm"):
            candidates.append(input_dir / f"{sid}{ext}")

    for cand in candidates:
        if cand.is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates[:4])
    raise FileNotFoundError(f"[{sid}] Source plate not found. Searched: {searched}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pure 1:1 Frame Conform CFR Plate Preparer (vidstab=OFF, minterpolate=OFF)"
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to project config JSON")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory containing raw source clips")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for conformed All-Intra CFR plates")
    parser.add_argument("--fps", type=int, default=24, help="Target CFR frame rate (default: 24)")
    parser.add_argument(
        "--tail-handle-sec",
        type=float,
        default=4.0,
        help="Minimum required tail handle in seconds per shot (default: 4.0)",
    )
    parser.add_argument("--crf", type=int, default=10, help="libx264 All-Intra CRF quality (default: 10)")
    parser.add_argument("--preset", type=str, default="medium", help="libx264 encoding preset (default: medium)")
    parser.add_argument("--dry-run", action="store_true", help="Validate config/budgets and print commands without encoding")
    args = parser.parse_args()

    setup_logging()
    if args.tail_handle_sec < 4.0:
        LOGGER.error("--tail-handle-sec must be >= 4.0s (got %.2fs).", args.tail_handle_sec)
        return 1

    if not args.config.is_file():
        LOGGER.error("Config file not found: %s", args.config)
        return 1
    if not args.input_dir.is_dir():
        LOGGER.error("Input directory not found: %s", args.input_dir)
        return 1

    ffmpeg_bin = require_binary("ffmpeg")
    ffprobe_bin = require_binary("ffprobe")

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    shots = cfg.get("shots", [])
    if not shots:
        LOGGER.error("No shots found in config: %s", args.config)
        return 1

    target_fps = int(args.fps)
    min_tail_frames = int(round(args.tail_handle_sec * target_fps))
    manifest_entries: list[dict[str, Any]] = []
    errors: list[str] = []

    for shot in shots:
        sid = str(shot.get("id", "unknown"))
        n_frames = _resolve_shot_frame_count(shot)
        offset_frames = _resolve_shot_offset_frames(shot, target_fps)
        cfg_tail_sec = float(shot.get("tail_handle_sec", args.tail_handle_sec))
        if cfg_tail_sec < args.tail_handle_sec:
            errors.append(
                f"[{sid}] config tail_handle_sec={cfg_tail_sec:.2f}s < required {args.tail_handle_sec:.2f}s"
            )
            continue

        out_name = Path(str(shot.get("plate", f"{sid}_clean_{target_fps}fps.mp4"))).name
        dst_path = args.output_dir / out_name

        try:
            src_path = _find_input_plate(args.input_dir, shot)
            src_info = probe_video_stream(ffprobe_bin, src_path)
        except Exception as exc:
            errors.append(f"[{sid}] Source probe failed: {exc}")
            continue

        req_with_offset = n_frames + offset_frames
        req_with_tail = n_frames + max(offset_frames, min_tail_frames)

        effective_src_frames = (
            src_info["nb_frames"] // 2
            if (src_info["fps"] >= 55.0 and target_fps <= 30)
            else src_info["nb_frames"]
        )
        if effective_src_frames < req_with_offset:
            errors.append(
                f"[{sid}] Frame budget FAIL: available={effective_src_frames}f "
                f"< required={req_with_offset}f (n_frames={n_frames} + offset={offset_frames})"
            )
            continue
        if effective_src_frames < req_with_tail:
            LOGGER.warning(
                "[%s] Tail handle below %.1fs target: available=%df, recommended=%df",
                sid,
                args.tail_handle_sec,
                effective_src_frames,
                req_with_tail,
            )

        conform_plate(
            ffmpeg_bin=ffmpeg_bin,
            src_path=src_path,
            dst_path=dst_path,
            src_info=src_info,
            target_fps=target_fps,
            crf=args.crf,
            preset=args.preset,
            dry_run=args.dry_run,
        )

        entry: dict[str, Any] = {
            "shot_id": sid,
            "source_plate": str(src_path),
            "output_plate": str(dst_path),
            "source_fps": round(src_info["fps"], 3),
            "source_frames": src_info["nb_frames"],
            "effective_frames": effective_src_frames,
            "required_frames_no_tail": req_with_offset,
            "required_frames_with_tail": req_with_tail,
            "offset_frames": offset_frames,
            "tail_handle_sec": cfg_tail_sec,
            "dry_run": args.dry_run,
            "status": "DRY_RUN" if args.dry_run else "OK",
        }

        if not args.dry_run:
            out_info = probe_video_stream(ffprobe_bin, dst_path)
            expected_rate = f"{target_fps}/1"
            cfr_ok = (
                out_info["r_frame_rate"] == expected_rate
                and out_info["avg_frame_rate"] == expected_rate
                and out_info["nb_frames"] >= req_with_offset
            )
            entry["output_info"] = out_info
            entry["status"] = "PASS" if cfr_ok else "FAIL"
            if not cfr_ok:
                errors.append(
                    f"[{sid}] Output CFR/budget verification failed: {out_info}"
                )

        manifest_entries.append(entry)

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": str(args.config),
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "target_fps": target_fps,
        "tail_handle_sec": args.tail_handle_sec,
        "vidstab": "OFF",
        "minterpolate": "OFF",
        "crf": args.crf,
        "dry_run": args.dry_run,
        "shots": manifest_entries,
        "errors": errors,
    }

    if not args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = args.output_dir / "plates_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        LOGGER.info("Manifest written -> %s", manifest_path)
    else:
        print(json.dumps(manifest, indent=2))

    if errors:
        for err in errors:
            LOGGER.error("%s", err)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
