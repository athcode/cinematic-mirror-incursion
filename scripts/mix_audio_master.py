#!/usr/bin/env python3
"""Location-Agnostic Audio Mastering Script (Two-Pass EBU R128 Loudnorm).

Features:
  - Backbone audio track with smooth cosine fade-in / fade-out
  - Configurable SFX layers read from --config (audio.sfx_layers)
  - Optional Butterworth HPF/LPF filtering, exponential decay, and relative-to-backbone dB gain
  - Final 0.15s cosine-to-zero taper (zero click / tail)
  - Two-pass FFmpeg EBU R128 loudnorm (-14.0 LUFS, <= -1.0 dBTP by default)
  - Output: 48 kHz stereo pcm_s24le WAV + optional JSON report
  - Zero hardcoded project or location paths.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfiltfilt

LOGGER = logging.getLogger("mix_audio_master")

SR = 48000
CHANNELS = 2
FINAL_TAPER_S = 0.15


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


def db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def rms_db(x: np.ndarray) -> float:
    val = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return float(20.0 * math.log10(max(val, 1e-12)))


def peak_db(x: np.ndarray) -> float:
    val = float(np.max(np.abs(x))) if x.size else 0.0
    return float(20.0 * math.log10(max(val, 1e-12)))


def load_stereo_f64(path: Path, target_sr: int = SR) -> np.ndarray:
    """Load WAV as (N, 2) float64 in [-1, 1], resampling to target_sr if needed."""
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    sr, data = wavfile.read(str(path))
    if data.dtype == np.int16:
        arr = data.astype(np.float64) / 32768.0
    elif data.dtype == np.int32:
        arr = data.astype(np.float64) / 2147483648.0
    elif data.dtype == np.uint8:
        arr = (data.astype(np.float64) - 128.0) / 128.0
    else:
        arr = data.astype(np.float64)

    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    elif arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif arr.shape[1] > 2:
        arr = arr[:, :2]

    if sr != target_sr:
        g = math.gcd(int(sr), int(target_sr))
        up = target_sr // g
        down = int(sr) // g
        arr = np.column_stack(
            [
                resample_poly(arr[:, 0], up, down),
                resample_poly(arr[:, 1], up, down),
            ]
        )
    return arr.astype(np.float64, copy=False)


def write_pcm24_wav(path: Path, audio: np.ndarray, sr: int = SR) -> None:
    """Write (N, 2) float64 audio to 24-bit PCM WAV using FFmpeg for guaranteed pcm_s24le."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0).astype(np.float32)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_f32 = Path(tf.name)
    try:
        wavfile.write(str(tmp_f32), sr, clipped)
        ffmpeg_bin = require_binary("ffmpeg")
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel", "error",
                "-i", str(tmp_f32),
                "-c:a", "pcm_s24le",
                "-ar", str(sr),
                "-ac", str(CHANNELS),
                str(path),
            ],
            check=True,
        )
    finally:
        if tmp_f32.exists():
            tmp_f32.unlink()


def apply_cosine_fade(seg: np.ndarray, fade_in_s: float, fade_out_s: float, sr: int = SR) -> np.ndarray:
    out = seg.copy()
    n = len(out)
    fi = min(int(round(fade_in_s * sr)), n)
    fo = min(int(round(fade_out_s * sr)), n)
    if fi > 1:
        env_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fi)))
        out[:fi] *= env_in[:, None]
    if fo > 1:
        env_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fo)))
        out[n - fo :] *= env_out[:, None]
    return out


def apply_filter(seg: np.ndarray, hpf_hz: float | None, lpf_hz: float | None, sr: int = SR) -> np.ndarray:
    nyq = 0.5 * sr
    out = seg.copy()
    if hpf_hz and 0.0 < hpf_hz < nyq:
        sos = butter(4, hpf_hz / nyq, btype="highpass", output="sos")
        out = sosfiltfilt(sos, out, axis=0)
    if lpf_hz and 0.0 < lpf_hz < nyq:
        sos = butter(4, lpf_hz / nyq, btype="lowpass", output="sos")
        out = sosfiltfilt(sos, out, axis=0)
    return out


def _extract_loudnorm_json(stderr_text: str) -> dict[str, Any]:
    matches = re.findall(r"\{[\s\S]*?\}", stderr_text)
    if not matches:
        raise RuntimeError(f"Failed to parse FFmpeg loudnorm JSON from stderr:\n{stderr_text[-800:]}")
    return json.loads(matches[-1])


def loudnorm_two_pass(
    src_wav: Path,
    dst_wav: Path,
    target_lufs: float,
    target_tp: float,
    lra: float = 11.0,
    sr: int = SR,
) -> dict[str, Any]:
    """Run two-pass EBU R128 loudnorm via FFmpeg."""
    ffmpeg_bin = require_binary("ffmpeg")
    pass1 = subprocess.run(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-i", str(src_wav),
            "-af", f"loudnorm=I={target_lufs}:TP={target_tp}:LRA={lra}:print_format=json",
            "-f", "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    stats = _extract_loudnorm_json(pass1.stderr)

    af_pass2 = (
        f"loudnorm=I={target_lufs}:TP={target_tp}:LRA={lra}"
        f":measured_I={stats['input_i']}"
        f":measured_TP={stats['input_tp']}"
        f":measured_LRA={stats['input_lra']}"
        f":measured_thresh={stats['input_thresh']}"
        f":offset={stats['target_offset']}"
        f":linear=true:print_format=json"
    )
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    pass2 = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-i", str(src_wav),
            "-af", af_pass2,
            "-c:a", "pcm_s24le",
            "-ar", str(sr),
            "-ac", str(CHANNELS),
            str(dst_wav),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    p2_stats = _extract_loudnorm_json(pass2.stderr)
    return {"pass1": stats, "pass2": p2_stats}


def _resolve_sfx_file(layer: dict[str, Any], sfx_dir: Path | None) -> Path:
    raw = layer.get("file") or layer.get("path")
    if not raw:
        raise KeyError(f"SFX layer missing 'file' key: {layer}")
    p = Path(str(raw))
    if p.is_absolute() or p.is_file():
        return p
    if sfx_dir is not None:
        cand = sfx_dir / p
        if cand.is_file():
            return cand
        cand2 = sfx_dir / p.name
        if cand2.is_file():
            return cand2
    return p


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Location-Agnostic Two-Pass EBU R128 Audio Master Mixer"
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional project config JSON (reads audio section)")
    parser.add_argument("--backbone", type=Path, required=True, help="Path to backbone audio WAV")
    parser.add_argument("--sfx-dir", type=Path, default=None, help="Directory containing SFX stem files")
    parser.add_argument("--output", type=Path, required=True, help="Output mastered WAV path (48kHz stereo pcm_s24le)")
    parser.add_argument("--report-json", type=Path, default=None, help="Optional output path for mix report JSON")
    parser.add_argument("--target-lufs", type=float, default=-14.0, help="Target integrated loudness LUFS (default: -14.0)")
    parser.add_argument("--true-peak", type=float, default=-1.0, help="Target true peak dBTP (default: -1.0)")
    parser.add_argument("--duration", type=float, default=None, help="Target duration in seconds (default: from config or backbone)")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print planned mix without writing files")
    args = parser.parse_args()

    setup_logging()
    cfg: dict[str, Any] = {}
    if args.config is not None:
        if not args.config.is_file():
            LOGGER.error("Config file not found: %s", args.config)
            return 1
        cfg = json.loads(args.config.read_text(encoding="utf-8"))

    global_cfg = cfg.get("global", {})
    audio_cfg = cfg.get("audio") or global_cfg.get("audio") or {}

    target_lufs = float(args.target_lufs)
    target_tp = float(args.true_peak)
    if args.duration is not None:
        duration_s = float(args.duration)
    elif "duration_s" in global_cfg:
        duration_s = float(global_cfg["duration_s"])
    else:
        duration_s = None

    sfx_layers = audio_cfg.get("sfx_layers") or []
    backbone_fade_in_s = float(audio_cfg.get("backbone_fade_in_s", 0.4))
    backbone_fade_out_s = float(audio_cfg.get("backbone_fade_out_s", 2.5))
    final_taper_s = float(audio_cfg.get("final_taper_s", FINAL_TAPER_S))

    if args.dry_run:
        plan = {
            "dry_run": True,
            "backbone": str(args.backbone),
            "sfx_dir": str(args.sfx_dir) if args.sfx_dir else None,
            "output": str(args.output),
            "target_lufs": target_lufs,
            "true_peak_dbtp": target_tp,
            "duration_s": duration_s,
            "backbone_fade_in_s": backbone_fade_in_s,
            "backbone_fade_out_s": backbone_fade_out_s,
            "final_taper_s": final_taper_s,
            "sfx_layers": sfx_layers,
        }
        print(json.dumps(plan, indent=2))
        return 0

    backbone = load_stereo_f64(args.backbone, target_sr=SR)
    if duration_s is None:
        total_samples = len(backbone)
        duration_s = total_samples / float(SR)
    else:
        total_samples = int(round(duration_s * SR))

    if len(backbone) >= total_samples:
        song = backbone[:total_samples].copy()
    else:
        song = np.zeros((total_samples, CHANNELS), dtype=np.float64)
        song[: len(backbone)] = backbone

    song = apply_cosine_fade(song, backbone_fade_in_s, backbone_fade_out_s, sr=SR)
    backbone_rms = rms_db(song)
    master = song * float(audio_cfg.get("backbone_gain", 0.96))

    applied_layers: list[dict[str, Any]] = []
    for idx, layer in enumerate(sfx_layers):
        if not bool(layer.get("enabled", True)):
            continue
        sfx_path = _resolve_sfx_file(layer, args.sfx_dir)
        seg_raw = load_stereo_f64(sfx_path, target_sr=SR)

        start_s = float(layer.get("start_s", 0.0))
        end_s = float(layer.get("end_s", min(duration_s, start_s + len(seg_raw) / float(SR))))
        start_idx = max(0, int(round(start_s * SR)))
        end_idx = min(total_samples, int(round(end_s * SR)))
        win_len = end_idx - start_idx
        if win_len <= 0:
            continue

        if len(seg_raw) >= win_len:
            seg = seg_raw[:win_len].copy()
        else:
            seg = np.zeros((win_len, CHANNELS), dtype=np.float64)
            seg[: len(seg_raw)] = seg_raw

        seg = apply_filter(seg, layer.get("hpf_hz"), layer.get("lpf_hz"), sr=SR)
        seg = apply_cosine_fade(
            seg,
            float(layer.get("fade_in_s", 0.05)),
            float(layer.get("fade_out_s", 0.05)),
            sr=SR,
        )

        exp_decay_s = layer.get("exp_decay_s")
        if exp_decay_s and float(exp_decay_s) > 0.0:
            t_arr = np.arange(win_len, dtype=np.float64) / float(SR)
            seg *= np.exp(-t_arr / float(exp_decay_s))[:, None]

        gain_rel_db = float(layer.get("gain_db_rel_backbone", layer.get("gain_db", -18.0)))
        target_rms = backbone_rms + gain_rel_db
        gain_lin = db_to_lin(target_rms - rms_db(seg))
        seg *= gain_lin

        master[start_idx:end_idx] += seg
        applied_layers.append(
            {
                "name": layer.get("name", f"layer_{idx}"),
                "file": str(sfx_path),
                "start_s": start_s,
                "end_s": end_s,
                "gain_db_rel_backbone": gain_rel_db,
            }
        )

    # Pre-loudnorm headroom trim so two-pass stays linear
    pre_peak = float(np.max(np.abs(master)))
    if pre_peak > 0.70:
        master *= 0.70 / pre_peak

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_pre = Path(tf.name)
    try:
        write_pcm24_wav(tmp_pre, master, sr=SR)
        ln_stats = loudnorm_two_pass(
            src_wav=tmp_pre,
            dst_wav=args.output,
            target_lufs=target_lufs,
            target_tp=target_tp,
            sr=SR,
        )
    finally:
        if tmp_pre.exists():
            tmp_pre.unlink()

    # Final 0.15s cosine-to-zero taper on mastered output (guaranteed click-free tail)
    final_audio = load_stereo_f64(args.output, target_sr=SR)
    if final_taper_s > 0.0:
        taper_n = min(int(round(final_taper_s * SR)), len(final_audio))
        if taper_n > 1:
            taper_env = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, taper_n)))
            taper_env[-1] = 0.0
            final_audio[-taper_n:] *= taper_env[:, None]
            write_pcm24_wav(args.output, final_audio, sr=SR)

    final_sample_abs = float(np.max(np.abs(final_audio[-1]))) if len(final_audio) > 0 else 0.0
    p2 = ln_stats["pass2"]
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "output": str(args.output),
        "sample_rate_hz": SR,
        "channels": CHANNELS,
        "duration_s": round(len(final_audio) / float(SR), 4),
        "samples": int(len(final_audio)),
        "target_lufs": target_lufs,
        "target_true_peak_dbtp": target_tp,
        "measured_output_i_lufs": float(p2["output_i"]),
        "measured_output_tp_dbtp": float(p2["output_tp"]),
        "measured_output_lra": float(p2["output_lra"]),
        "final_taper_s": final_taper_s,
        "final_sample_abs": final_sample_abs,
        "output_rms_dbfs": round(rms_db(final_audio), 2),
        "output_peak_dbfs": round(peak_db(final_audio), 2),
        "sfx_layers_applied": applied_layers,
    }

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        LOGGER.info("Mix report written -> %s", args.report_json)

    LOGGER.info(
        "Audio master complete: %s (I=%.2f LUFS, TP=%.2f dBTP, final_sample=%.6f)",
        args.output,
        report["measured_output_i_lufs"],
        report["measured_output_tp_dbtp"],
        final_sample_abs,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
