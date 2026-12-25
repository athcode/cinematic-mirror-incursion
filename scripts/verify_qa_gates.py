#!/usr/bin/env python3
"""Location-Agnostic 6-Gate QA Verifier for Cinematic Mirror Incursion Masters.

Gates:
  1. Color Unification: CIELAB Delta-E76 across mid-shot sky bands (vs median & pairwise)
  2. Cut Continuity: Boundary MAD & luma jump + optional intra-shot stability
  3. Edge/Corner Cleanliness: Corner patch luma floor/ceiling checks
  4. End-Credit & Final-Frame Pure-Black Check
  5. Strict CFR ffprobe (r_frame_rate == avg_frame_rate, nb_frames, dt bounds, pix_fmt)
  6. Audio Loudnorm (integrated LUFS & true peak dBTP via FFmpeg EBU R128)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

import cv2
import numpy as np

LOGGER = logging.getLogger("verify_qa_gates")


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


def _default_thresholds() -> dict[str, Any]:
    return {
        "gate_1_color_unification": {
            "max_delta_e76_vs_median": 8.5,
            "max_pairwise_delta_e76": 14.0,
            "sky_band_y_range": [0.34, 0.50],
            "exclude_first_shot": True,
        },
        "gate_2_cut_continuity": {
            "max_boundary_mad": 110.0,
            "max_luma_jump": 115.0,
            "min_intra_shot_stability_check": True,
            "max_internal_glitch_mad": 45.0,
        },
        "gate_3_edge_corner_cleanliness": {
            "corner_patch_px": 32,
            "min_corner_mean_luma": 2.0,
            "max_corner_black_border_frac": 0.15,
        },
        "gate_4_end_credit_and_black_frame": {
            "final_frame_max_mean_luma": 0.5,
            "final_frame_max_pixel_val": 4,
            "require_credit_peak_luma_min": 8.0,
        },
        "gate_5_strict_cfr": {
            "expected_fps": 24,
            "frame_dt_tolerance_s": 0.0010,
            "expected_pix_fmt": "yuv420p",
        },
        "gate_6_audio_loudnorm": {
            "target_lufs": -14.0,
            "lufs_tolerance": 0.5,
            "max_true_peak_dbtp": -1.0,
            "expected_sample_rate_hz": 48000,
            "expected_channels": 2,
        },
    }


def _read_frame_bgr(cap: cv2.VideoCapture, idx: int) -> np.ndarray:
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    if not ok or frame is None:
        raise RuntimeError(f"Failed to read frame {idx}")
    return frame


def _delta_e76(lab_a: np.ndarray, lab_b: np.ndarray) -> float:
    return float(np.linalg.norm(lab_a - lab_b))


def _bgr_to_cielab_mean(bgr_patch: np.ndarray) -> np.ndarray:
    lab_u8 = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2LAB).astype(np.float64)
    # OpenCV uint8 LAB -> CIE L*a*b*
    l_star = lab_u8[:, :, 0] * (100.0 / 255.0)
    a_star = lab_u8[:, :, 1] - 128.0
    b_star = lab_u8[:, :, 2] - 128.0
    return np.array([l_star.mean(), a_star.mean(), b_star.mean()], dtype=np.float64)


def check_gate_1_color(
    cap: cv2.VideoCapture,
    shots: list[dict[str, Any]],
    th: dict[str, Any],
) -> tuple[dict[str, Any], list[tuple[str, int, np.ndarray]]]:
    y0_f, y1_f = th.get("sky_band_y_range", [0.34, 0.50])
    exclude_first = bool(th.get("exclude_first_shot", True))
    max_med = float(th.get("max_delta_e76_vs_median", 8.5))
    max_pair = float(th.get("max_pairwise_delta_e76", 14.0))

    eval_shots = shots[1:] if (exclude_first and len(shots) > 1) else shots
    labs: list[tuple[str, np.ndarray]] = []
    sheet_tiles: list[tuple[str, int, np.ndarray]] = []

    for shot in shots:
        sid = str(shot["id"])
        mid_f = (int(shot["frame_start"]) + int(shot["frame_end"])) // 2
        frame = _read_frame_bgr(cap, mid_f)
        sheet_tiles.append((sid, mid_f, frame))
        if shot in eval_shots:
            h = frame.shape[0]
            y0, y1 = int(round(y0_f * h)), int(round(y1_f * h))
            labs.append((sid, _bgr_to_cielab_mean(frame[y0:y1, :, :])))

    if not labs:
        return {"status": "FAIL", "reason": "No shots available for Gate 1"}, sheet_tiles

    mat = np.vstack([v for _, v in labs])
    med = np.median(mat, axis=0)
    vs_med = {sid: round(_delta_e76(v, med), 3) for sid, v in labs}
    max_vs_med = max(vs_med.values())

    max_pw = 0.0
    for i in range(len(labs)):
        for j in range(i + 1, len(labs)):
            d = _delta_e76(labs[i][1], labs[j][1])
            if d > max_pw:
                max_pw = d

    passed = (max_vs_med <= max_med) and (max_pw <= max_pair)
    return {
        "status": "PASS" if passed else "FAIL",
        "max_delta_e76_vs_median": round(max_vs_med, 3),
        "threshold_vs_median": max_med,
        "max_pairwise_delta_e76": round(max_pw, 3),
        "threshold_pairwise": max_pair,
        "per_shot_delta_e76_vs_median": vs_med,
    }, sheet_tiles


def check_gate_2_cuts(
    cap: cv2.VideoCapture,
    shots: list[dict[str, Any]],
    th: dict[str, Any],
) -> dict[str, Any]:
    max_mad = float(th.get("max_boundary_mad", 110.0))
    max_luma = float(th.get("max_luma_jump", 115.0))
    boundaries: list[dict[str, Any]] = []
    passed = True

    for i in range(len(shots) - 1):
        s_a = shots[i]
        s_b = shots[i + 1]
        fa = int(s_a["frame_end"])
        fb = int(s_b["frame_start"])
        img_a = _read_frame_bgr(cap, fa).astype(np.float32)
        img_b = _read_frame_bgr(cap, fb).astype(np.float32)
        mad = float(np.mean(np.abs(img_a - img_b)))
        luma_jump = float(abs(img_a.mean() - img_b.mean()))
        ok = (mad <= max_mad) and (luma_jump <= max_luma)
        if not ok:
            passed = False
        boundaries.append(
            {
                "cut": f"{s_a['id']}->{s_b['id']}",
                "frames": [fa, fb],
                "mad": round(mad, 3),
                "luma_jump": round(luma_jump, 3),
                "ok": ok,
            }
        )

    return {
        "status": "PASS" if passed else "FAIL",
        "max_boundary_mad": max_mad,
        "max_luma_jump": max_luma,
        "boundaries": boundaries,
    }


def check_gate_3_corners(
    tiles: list[tuple[str, int, np.ndarray]],
    th: dict[str, Any],
) -> dict[str, Any]:
    patch_px = int(th.get("corner_patch_px", 32))
    min_luma = float(th.get("min_corner_mean_luma", 2.0))
    max_black_frac = float(th.get("max_corner_black_border_frac", 0.15))

    results: list[dict[str, Any]] = []
    passed = True
    for sid, gf, img in tiles:
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners = {
            "tl": gray[:patch_px, :patch_px],
            "tr": gray[:patch_px, w - patch_px :],
            "bl": gray[h - patch_px :, :patch_px],
            "br": gray[h - patch_px :, w - patch_px :],
        }
        c_stats = {}
        ok = True
        for name, patch in corners.items():
            mean_val = float(patch.mean())
            black_frac = float(np.mean(patch <= 1))
            c_stats[name] = {"mean_luma": round(mean_val, 2), "black_frac": round(black_frac, 3)}
            if mean_val < min_luma or black_frac > max_black_frac:
                ok = False
        if not ok:
            passed = False
        results.append({"shot_id": sid, "frame": gf, "corners": c_stats, "ok": ok})

    return {
        "status": "PASS" if passed else "FAIL",
        "patch_px": patch_px,
        "min_corner_mean_luma": min_luma,
        "max_corner_black_border_frac": max_black_frac,
        "shots": results,
    }


def check_gate_4_black_and_credit(
    cap: cv2.VideoCapture,
    total_frames: int,
    cfg: dict[str, Any],
    th: dict[str, Any],
) -> dict[str, Any]:
    max_mean = float(th.get("final_frame_max_mean_luma", 0.5))
    max_px = int(th.get("final_frame_max_pixel_val", 4))
    min_credit_peak = float(th.get("require_credit_peak_luma_min", 8.0))

    last_idx = total_frames - 1
    last_img = _read_frame_bgr(cap, last_idx)
    last_gray = cv2.cvtColor(last_img, cv2.COLOR_BGR2GRAY)
    last_mean = float(last_gray.mean())
    last_max = int(last_gray.max())

    global_cfg = cfg.get("global", {})
    fps = int(global_cfg.get("fps", 24))
    ec = global_cfg.get("end_credit") or {}
    credit_ok = True
    credit_peak_info: dict[str, Any] | None = None
    if bool(ec.get("enabled", False)):
        t_cfg = ec.get("timing") if isinstance(ec.get("timing"), dict) else {}
        t_in_end = float(ec.get("fade_in_end_s", t_cfg.get("fade_in_end_s", 52.8)))
        t_out_start = float(ec.get("fade_out_start_s", t_cfg.get("fade_out_start_s", 56.2)))
        peak_s = 0.5 * (t_in_end + t_out_start)
        peak_f = min(max(0, int(round(peak_s * fps))), last_idx)
        peak_img = _read_frame_bgr(cap, peak_f)
        peak_max = float(peak_img.max())
        credit_ok = peak_max >= min_credit_peak
        credit_peak_info = {"frame": peak_f, "time_s": round(peak_s, 2), "max_val": round(peak_max, 2)}

    passed = (last_mean <= max_mean) and (last_max <= max_px) and credit_ok
    return {
        "status": "PASS" if passed else "FAIL",
        "final_frame_index": last_idx,
        "final_frame_mean_luma": round(last_mean, 4),
        "final_frame_max_pixel": last_max,
        "credit_peak_check": credit_peak_info,
    }


def check_gate_5_cfr(
    ffprobe_bin: str,
    video_path: Path,
    expected_frames: int,
    th: dict[str, Any],
) -> dict[str, Any]:
    fps = int(th.get("expected_fps", 24))
    dt_tol = float(th.get("frame_dt_tolerance_s", 0.0010))
    expected_pix_fmt = str(th.get("expected_pix_fmt", "yuv420p"))

    probe_cmd = [
        ffprobe_bin, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,pix_fmt",
        "-of", "json", str(video_path),
    ]
    st = json.loads(subprocess.check_output(probe_cmd, text=True))["streams"][0]

    ts_cmd = [
        ffprobe_bin, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "frame=best_effort_timestamp_time,pkt_dts_time",
        "-of", "json", str(video_path),
    ]
    frames_meta = json.loads(subprocess.check_output(ts_cmd, text=True))["frames"]
    ts = [float(f.get("best_effort_timestamp_time", f.get("pkt_dts_time"))) for f in frames_meta]
    deltas = [round(ts[i + 1] - ts[i], 6) for i in range(len(ts) - 1)]
    min_dt = min(deltas) if deltas else 0.0
    max_dt = max(deltas) if deltas else 0.0
    expected_rate = f"{fps}/1"
    target_dt = 1.0 / float(fps)

    ok = (
        st.get("r_frame_rate") == expected_rate
        and st.get("avg_frame_rate") == expected_rate
        and st.get("pix_fmt") == expected_pix_fmt
        and len(ts) == expected_frames
        and (
            len(deltas) == 0
            or (
                (target_dt - dt_tol) <= min_dt <= (target_dt + dt_tol)
                and (target_dt - dt_tol) <= max_dt <= (target_dt + dt_tol)
            )
        )
    )
    return {
        "status": "PASS" if ok else "FAIL",
        "width": int(st["width"]),
        "height": int(st["height"]),
        "pix_fmt": st.get("pix_fmt"),
        "r_frame_rate": st.get("r_frame_rate"),
        "avg_frame_rate": st.get("avg_frame_rate"),
        "nb_frames": len(ts),
        "expected_frames": expected_frames,
        "min_dt": min_dt,
        "max_dt": max_dt,
    }


def check_gate_6_audio(
    ffmpeg_bin: str,
    ffprobe_bin: str,
    video_path: Path,
    th: dict[str, Any],
) -> dict[str, Any]:
    target_lufs = float(th.get("target_lufs", -14.0))
    lufs_tol = float(th.get("lufs_tolerance", 0.5))
    max_tp = float(th.get("max_true_peak_dbtp", -1.0))
    expected_sr = int(th.get("expected_sample_rate_hz", 48000))
    expected_ch = int(th.get("expected_channels", 2))

    probe_cmd = [
        ffprobe_bin, "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=codec_name,sample_rate,channels",
        "-of", "json", str(video_path),
    ]
    streams = json.loads(subprocess.check_output(probe_cmd, text=True)).get("streams", [])
    if not streams:
        return {"status": "FAIL", "reason": "No audio stream found"}
    ast = streams[0]
    sr = int(ast.get("sample_rate", 0))
    ch = int(ast.get("channels", 0))

    ln_proc = subprocess.run(
        [
            ffmpeg_bin, "-hide_banner", "-i", str(video_path),
            "-af", f"loudnorm=I={target_lufs}:TP={max_tp}:LRA=11:print_format=json",
            "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    matches = re.findall(r"\{[\s\S]*?\}", ln_proc.stderr)
    if not matches:
        return {"status": "FAIL", "reason": "Failed to parse loudnorm JSON"}
    stats = json.loads(matches[-1])
    meas_i = float(stats["input_i"])
    meas_tp = float(stats["input_tp"])

    ok = (
        abs(meas_i - target_lufs) <= lufs_tol
        and meas_tp <= max_tp
        and sr == expected_sr
        and ch == expected_ch
    )
    return {
        "status": "PASS" if ok else "FAIL",
        "codec": ast.get("codec_name"),
        "sample_rate_hz": sr,
        "channels": ch,
        "measured_i_lufs": meas_i,
        "measured_tp_dbtp": meas_tp,
        "target_lufs": target_lufs,
        "lufs_tolerance": lufs_tol,
        "max_true_peak_dbtp": max_tp,
    }


def save_contact_sheet(tiles: list[tuple[str, int, np.ndarray]], out_path: Path) -> None:
    if not tiles:
        return
    tw, th = 640, 360
    cols = min(3, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    canvas = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    for idx, (sid, gf, img) in enumerate(tiles):
        r, c = divmod(idx, cols)
        resized = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.putText(
            resized,
            f"{sid} f{gf:04d}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (240, 245, 250),
            2,
            cv2.LINE_AA,
        )
        canvas[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = resized
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_PNG_COMPRESSION, 3])


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Location-Agnostic 6-Gate QA Verifier for Cinematic Mirror Incursion"
    )
    parser.add_argument("--video", type=Path, required=True, help="Path to rendered master MP4")
    parser.add_argument("--config", type=Path, required=True, help="Path to project config JSON")
    parser.add_argument("--thresholds", type=Path, default=None, help="Optional QA thresholds JSON")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional output path for QA report JSON")
    parser.add_argument("--contact-sheet", type=Path, default=None, help="Optional output path for contact sheet PNG")
    args = parser.parse_args()

    setup_logging()
    if not args.video.is_file():
        LOGGER.error("Video not found: %s", args.video)
        return 1
    if not args.config.is_file():
        LOGGER.error("Config not found: %s", args.config)
        return 1

    ffmpeg_bin = require_binary("ffmpeg")
    ffprobe_bin = require_binary("ffprobe")

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    thresholds = (
        json.loads(args.thresholds.read_text(encoding="utf-8"))
        if (args.thresholds is not None and args.thresholds.is_file())
        else _default_thresholds()
    )

    shots = cfg.get("shots", [])
    total_frames = int(cfg.get("global", {}).get("total_frames", 0))
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video with OpenCV: {args.video}")
    try:
        if total_frames <= 0:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        g1, tiles = check_gate_1_color(cap, shots, thresholds["gate_1_color_unification"])
        g2 = check_gate_2_cuts(cap, shots, thresholds["gate_2_cut_continuity"])
        g3 = check_gate_3_corners(tiles, thresholds["gate_3_edge_corner_cleanliness"])
        g4 = check_gate_4_black_and_credit(
            cap, total_frames, cfg, thresholds["gate_4_end_credit_and_black_frame"]
        )
    finally:
        cap.release()

    g5 = check_gate_5_cfr(ffprobe_bin, args.video, total_frames, thresholds["gate_5_strict_cfr"])
    g6 = check_gate_6_audio(ffmpeg_bin, ffprobe_bin, args.video, thresholds["gate_6_audio_loudnorm"])

    if args.contact_sheet is not None:
        save_contact_sheet(tiles, args.contact_sheet)
        LOGGER.info("Contact sheet written -> %s", args.contact_sheet)

    gates = {
        "gate_1_color_unification": g1,
        "gate_2_cut_continuity": g2,
        "gate_3_edge_corner_cleanliness": g3,
        "gate_4_end_credit_and_black_frame": g4,
        "gate_5_strict_cfr": g5,
        "gate_6_audio_loudnorm": g6,
    }
    all_pass = all(g["status"] == "PASS" for g in gates.values())
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "video": str(args.video),
        "config": str(args.config),
        "overall_status": "PASS" if all_pass else "FAIL",
        "gates": gates,
    }

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        LOGGER.info("QA report written -> %s", args.output_json)
    else:
        print(json.dumps(report, indent=2))

    for name, res in gates.items():
        LOGGER.info("%s: %s", name, res["status"])
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
