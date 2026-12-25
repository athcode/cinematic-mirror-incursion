#!/usr/bin/env python3
"""GPU-Accelerated Cinematic Mirror Incursion Master Renderer (PyTorch CUDA float32 + NVDEC/NVENC).

Location-agnostic compositing pipeline on CUDA:
  - Strict zero ping-pong / zero modulo / zero overrun fail-fast plate verification
  - Single sequential NVDEC FFmpeg pipe per plate with collections.deque ring buffer
    for temporal-offset Upper World pairing (zero seeking, zero duplicate decoding)
  - 100% PyTorch CUDA float32 compositing (sRGB->linear LUT, bicubic affine warps,
    linear color science, unified sky corridor tint & glow, Flip-V + Optical Distance AA)
  - 2-Stage Soft Atmospheric Dissolution:
      Stage 1: Local Lower-World sky sampling + wide horizontal GPU Gaussian blur +
               aerial pre-lift (desaturation, shadow-floor lift, sky scatter mix)
      Stage 2: Multi-octave organic-modulated smooth cosine alpha feather
  - Unified Overscan Camera Rig (single GPU bicubic grid_sample warp after merge)
  - Shared GPU finishing: quarter-res optical halation, optical vignette, cosine
    fade-to-black, filmic tonemap + linear->sRGB, optional end-credit, deterministic
    35mm film grain
  - FFmpeg h264_nvenc VBR encoding + locked 48kHz stereo AAC audio muxing
  - Fail-fast CUDA + h264_nvenc pre-flight check (--check-gpu) & strict CFR verification
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn.functional as F

LOGGER = logging.getLogger("render_master_incursion_gpu")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TELEMETRY_OUT = REPO_ROOT / "reports" / "gpu_render_telemetry.json"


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


def resolve_repo_path(path_str: str | Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (REPO_ROOT / p)


def check_gpu_and_nvenc(ffmpeg_bin: str | None = None) -> tuple[bool, dict[str, Any]]:
    """Fail-fast pre-flight check for PyTorch CUDA and FFmpeg h264_nvenc availability."""
    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "gpu_name": None,
        "nvenc_available": False,
        "errors": [],
    }
    if not info["cuda_available"]:
        info["errors"].append("torch.cuda.is_available() returned False")
    else:
        try:
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["vram_total_mb"] = round(
                torch.cuda.get_device_properties(0).total_memory / (1024.0 * 1024.0), 1
            )
            _ = torch.zeros(1, device="cuda")
        except Exception as exc:
            info["cuda_available"] = False
            info["errors"].append(f"CUDA tensor probe failed: {exc}")

    try:
        ff = ffmpeg_bin or require_binary("ffmpeg")
        enc_out = subprocess.check_output(
            [ff, "-hide_banner", "-encoders"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        if "h264_nvenc" not in enc_out:
            info["errors"].append("FFmpeg does not list 'h264_nvenc' encoder")
        else:
            # Quick 2-frame synthetic encode probe to verify NVENC driver/session works
            probe = subprocess.run(
                [
                    ff, "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=256x256:r=24:d=0.084",
                    "-c:v", "h264_nvenc", "-preset", "p1", "-f", "null", "-",
                ],
                capture_output=True,
                text=True,
            )
            if probe.returncode == 0:
                info["nvenc_available"] = True
            else:
                info["errors"].append(f"h264_nvenc probe failed: {probe.stderr.strip()[-400:]}")
    except Exception as exc:
        info["errors"].append(f"FFmpeg/NVENC check failed: {exc}")

    ok = bool(info["cuda_available"] and info["nvenc_available"])
    return ok, info


def resolve_plate_path(shot: dict[str, Any], global_cfg: dict[str, Any]) -> Path:
    """Resolve plate path: if shot['plate'] is absolute or contains path separator, use directly; else plates_dir / plate."""
    plate_str = str(shot["plate"])
    p = Path(plate_str)
    if p.is_absolute():
        return p
    if "/" in plate_str or "\\" in plate_str:
        return REPO_ROOT / plate_str
    plates_dir = str(global_cfg.get("plates_dir", "assets/plates_cfr24"))
    pdir = Path(plates_dir)
    return (pdir if pdir.is_absolute() else (REPO_ROOT / pdir)) / plate_str


def rel_str(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


# ---------------------------------------------------------------------------
# Fail-Fast Plate Probing & Single-Pipe Sequential NVDEC Reader
# ---------------------------------------------------------------------------


def probe_plate_info(ffprobe_bin: str, plate_path: Path) -> dict[str, int]:
    """Probe plate width, height, and exact frame count via ffprobe (fail-fast)."""
    if not plate_path.is_file():
        raise FileNotFoundError(f"Plate file not found: {plate_path}")

    cmd = [
        ffprobe_bin,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,nb_frames",
        "-of", "json",
        str(plate_path),
    ]
    out = subprocess.check_output(cmd, text=True)
    streams = json.loads(out).get("streams", [])
    if not streams:
        raise RuntimeError(f"No video stream found in plate: {plate_path}")
    st = streams[0]
    width = int(st["width"])
    height = int(st["height"])
    nb_frames_raw = st.get("nb_frames")

    if nb_frames_raw is not None and str(nb_frames_raw).isdigit():
        plate_total = int(nb_frames_raw)
    else:
        cnt_cmd = [
            ffprobe_bin,
            "-v", "error",
            "-select_streams", "v:0",
            "-count_packets",
            "-show_entries", "stream=nb_read_packets",
            "-of", "json",
            str(plate_path),
        ]
        cnt_out = subprocess.check_output(cnt_cmd, text=True)
        cnt_st = json.loads(cnt_out)["streams"][0]
        plate_total = int(cnt_st["nb_read_packets"])

    if width <= 0 or height <= 0 or plate_total <= 0:
        raise RuntimeError(
            f"Invalid plate metadata for {plate_path}: {width}x{height}, frames={plate_total}"
        )
    return {"width": width, "height": height, "plate_total": plate_total}


def verify_shot_plate_budget(
    ffprobe_bin: str,
    shot: dict[str, Any],
    plate_path: Path,
) -> dict[str, int]:
    """Enforce zero-overrun & non-negative offset contract before decoding a shot."""
    sid = str(shot["id"])
    frame_count = int(shot["frame_count"])
    upper_enabled = bool(shot.get("upper_enabled", False))
    upper_offset = int(shot.get("geometry", {}).get("upper_temporal_offset_frames", 0))

    info = probe_plate_info(ffprobe_bin, plate_path)
    plate_total = info["plate_total"]

    if upper_enabled:
        assert upper_offset >= 0, (
            f"[{sid}] upper_temporal_offset_frames must be >= 0 (no negative/ping-pong wrap), "
            f"got {upper_offset}"
        )
        required_frames = frame_count + upper_offset
    else:
        required_frames = frame_count

    assert required_frames <= plate_total, (
        f"[{sid}] Plate overrun detected! Required {required_frames} frames "
        f"(frame_count={frame_count} + upper_offset={upper_offset if upper_enabled else 0}) "
        f"> plate_total={plate_total} in {plate_path}"
    )
    info["upper_offset"] = upper_offset if upper_enabled else 0
    info["required_frames"] = required_frames
    return info


def _read_exact(stream: Any, nbytes: int) -> bytes:
    """Read exactly nbytes from a binary pipe; return shorter bytes only on true EOF."""
    chunks: list[bytes] = []
    remaining = nbytes
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def iter_plate_frames_sequential(
    ffmpeg_bin: str,
    plate_path: Path,
    shot_id: str,
    width: int,
    height: int,
    local_start: int,
    local_end: int,
    upper_offset: int,
    use_hwaccel_cuda: bool = True,
) -> Iterator[tuple[int, bytes, bytes | None]]:
    """Yield (local_idx, lower_rgb24_bytes, upper_rgb24_bytes_or_None) from ONE sequential
    NVDEC FFmpeg pipe using a collections.deque(maxlen=upper_offset + 1) ring buffer.

    Zero seeking, zero duplicate decoding, zero modulo/clamping, fail-fast on early EOF.
    """
    assert local_start >= 0 and local_end >= local_start
    assert upper_offset >= 0

    frame_nbytes = width * height * 3
    total_to_read = local_end + 1 + upper_offset

    cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error"]
    if use_hwaccel_cuda:
        cmd.extend(["-hwaccel", "cuda"])
    cmd.extend(
        [
            "-i", str(plate_path),
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-",
        ]
    )

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=frame_nbytes * 2,
    )
    assert proc.stdout is not None

    try:
        if upper_offset == 0:
            for idx in range(local_end + 1):
                raw = _read_exact(proc.stdout, frame_nbytes)
                if len(raw) != frame_nbytes:
                    err = (proc.stderr.read() if proc.stderr else b"").decode("utf-8", errors="replace")
                    raise RuntimeError(
                        f"[{shot_id}] Decoder EOF at frame {idx}/{total_to_read} "
                        f"(got {len(raw)}/{frame_nbytes} bytes) in {plate_path}. stderr: {err[-400:]}"
                    )
                if idx >= local_start:
                    yield idx, raw, None
        else:
            ring: deque[bytes] = deque(maxlen=upper_offset + 1)
            # Pre-fill frames 0 .. upper_offset - 1
            for pre_idx in range(upper_offset):
                raw = _read_exact(proc.stdout, frame_nbytes)
                if len(raw) != frame_nbytes:
                    err = (proc.stderr.read() if proc.stderr else b"").decode("utf-8", errors="replace")
                    raise RuntimeError(
                        f"[{shot_id}] Decoder EOF during prefill at frame {pre_idx}/{total_to_read} "
                        f"in {plate_path}. stderr: {err[-400:]}"
                    )
                ring.append(raw)

            # Stream frames upper_offset .. local_end + upper_offset
            for local_idx in range(local_end + 1):
                raw_upper = _read_exact(proc.stdout, frame_nbytes)
                if len(raw_upper) != frame_nbytes:
                    err = (proc.stderr.read() if proc.stderr else b"").decode("utf-8", errors="replace")
                    raise RuntimeError(
                        f"[{shot_id}] Decoder EOF at frame {local_idx + upper_offset}/{total_to_read} "
                        f"(local_idx={local_idx}, offset={upper_offset}) in {plate_path}. stderr: {err[-400:]}"
                    )
                ring.append(raw_upper)
                if local_idx >= local_start:
                    yield local_idx, ring[0], ring[-1]
    finally:
        if proc.stdout:
            proc.stdout.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if proc.stderr:
            proc.stderr.close()


# ---------------------------------------------------------------------------
# PyTorch CUDA Float32 Math & Compositor
# ---------------------------------------------------------------------------


def _cv2_affine_to_torch_theta(
    m_2x3: np.ndarray,
    in_w: int,
    in_h: int,
    out_w: int,
    out_h: int,
    device: torch.device,
) -> torch.Tensor:
    """Convert an OpenCV forward warpAffine 2x3 matrix M into a PyTorch (1, 2, 3) theta
    for F.affine_grid(..., align_corners=False) + F.grid_sample(..., align_corners=False).
    """
    m3 = np.eye(3, dtype=np.float64)
    m3[:2, :] = m_2x3.astype(np.float64)
    m_inv = np.linalg.inv(m3)

    s_out = np.array(
        [
            [out_w * 0.5, 0.0, (out_w - 1.0) * 0.5],
            [0.0, out_h * 0.5, (out_h - 1.0) * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    n_in = np.array(
        [
            [2.0 / in_w, 0.0, (1.0 / in_w) - 1.0],
            [0.0, 2.0 / in_h, (1.0 / in_h) - 1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    theta_3x3 = n_in @ m_inv @ s_out
    return torch.from_numpy(theta_3x3[:2, :].astype(np.float32)).unsqueeze(0).to(device)


class MasterIncursionGPUCompositor:
    """100% PyTorch CUDA float32 compositor for Cinematic Mirror Incursion."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for MasterIncursionGPUCompositor (torch.cuda.is_available() == False).")
        self.device = torch.device("cuda")
        self.gpu_name = torch.cuda.get_device_name(0)
        self.vram_total_mb = round(
            torch.cuda.get_device_properties(0).total_memory / (1024.0 * 1024.0), 1
        )
        LOGGER.info(
            "CUDA initialized: %s (%.1f MiB VRAM) | PyTorch %s | CUDA %s",
            self.gpu_name,
            self.vram_total_mb,
            torch.__version__,
            torch.version.cuda,
        )

        self.cfg = cfg
        self.global_cfg = cfg["global"]
        self.w = int(self.global_cfg.get("width", 1920))
        self.h = int(self.global_cfg.get("height", 1080))
        self.fps = int(self.global_cfg.get("fps", 24))
        self.fin = self.global_cfg.get("finishing", {})

        ov_cfg = self.global_cfg.get("overscan") or {}
        self.overscan_enabled = bool(ov_cfg.get("enabled", False))
        self.w_ov = int(ov_cfg.get("width", 2304)) if self.overscan_enabled else self.w
        self.h_ov = int(ov_cfg.get("height", 1296)) if self.overscan_enabled else self.h

        # 256-entry GPU sRGB -> Linear float32 LUT
        u8 = torch.arange(256, dtype=torch.float32, device=self.device) / 255.0
        self.srgb_to_lin_lut = torch.where(
            u8 <= 0.04045,
            u8 / 12.92,
            ((u8 + 0.055) / 1.055).pow(2.4),
        ).contiguous()

        # Precomputed coordinate tensors on GPU
        self.x_px_ov = torch.arange(self.w_ov, dtype=torch.float32, device=self.device).view(1, 1, 1, self.w_ov)
        self.y_px_ov = torch.arange(self.h_ov, dtype=torch.float32, device=self.device).view(1, 1, self.h_ov, 1)
        self.y_norm_ov = self.y_px_ov / float(self.h_ov)
        self.x_norm_ov = self.x_px_ov / float(self.w_ov)

        # Precomputed optical vignette multiplier on GPU: (1, 1, H, W)
        vig_strength = float(self.fin.get("vignette_strength", 0.08))
        vig_inner_r2 = float(self.fin.get("vignette_inner_r2", 0.25))
        x_px = torch.arange(self.w, dtype=torch.float32, device=self.device).view(1, 1, 1, self.w)
        y_px = torch.arange(self.h, dtype=torch.float32, device=self.device).view(1, 1, self.h, 1)
        xn = (x_px - (self.w * 0.5)) / (self.w * 0.5)
        yn = (y_px - (self.h * 0.5)) / (self.h * 0.5)
        r2 = xn * xn + yn * yn
        self.vignette_mult = (1.0 - vig_strength * (r2 - vig_inner_r2).clamp(0.0, 1.75)).contiguous()

        # Halation & 35mm grain parameters
        self.hal_thresh = float(self.fin.get("halation_threshold", 0.72))
        self.hal_strength = float(self.fin.get("halation_strength", 0.055))
        self.hal_sigma_q = float(self.fin.get("halation_sigma_px", 10.0)) / 4.0
        self.hal_tint = torch.tensor(
            self.fin.get("halation_tint_lin", [1.0, 0.45, 0.25]),
            dtype=torch.float32,
            device=self.device,
        ).view(1, 3, 1, 1)

        self.grain_sigma = float(self.fin.get("grain_35mm_sigma", 0.0038))
        self.grain_seed_base = int(self.fin.get("grain_seed_base", 10007))
        self.grain_seed_step = int(self.fin.get("grain_seed_step", 97))

        self.total_frames = int(self.global_cfg.get("total_frames", 1368))

        # Caches for 1D Gaussian kernels & pinned CPU staging buffers
        self._gauss_kernel_cache: dict[tuple[float, int], torch.Tensor] = {}
        self._pinned_cache: dict[tuple[int, int, str], torch.Tensor] = {}

        # Optional GPU float32 End-Credit compositor (2x supersampled Pillow -> CUDA)
        self.end_credit: dict[str, Any] | None = None
        self._init_end_credit()

    @staticmethod
    def _hex_to_rgb01(hex_str: str) -> tuple[float, float, float]:
        s = str(hex_str).strip().lstrip("#")
        if len(s) != 6:
            raise ValueError(f"Expected 6-digit hex color, got '{hex_str}'")
        return (
            int(s[0:2], 16) / 255.0,
            int(s[2:4], 16) / 255.0,
            int(s[4:6], 16) / 255.0,
        )

    def _init_end_credit(self) -> None:
        ec_cfg = self.global_cfg.get("end_credit")
        if not ec_cfg or not bool(ec_cfg.get("enabled", False)):
            return

        from PIL import Image, ImageDraw, ImageFont

        ss = 2
        w2, h2 = self.w * ss, self.h * ss

        l1_cfg = ec_cfg.get("line1") if isinstance(ec_cfg.get("line1"), dict) else {}
        l2_cfg = ec_cfg.get("line2") if isinstance(ec_cfg.get("line2"), dict) else {}
        t_cfg = ec_cfg.get("timing") if isinstance(ec_cfg.get("timing"), dict) else {}
        hal_cfg = ec_cfg.get("halation") if isinstance(ec_cfg.get("halation"), dict) else {}
        font_cfg = ec_cfg.get("font") if isinstance(ec_cfg.get("font"), dict) else {}

        l1_text = str(ec_cfg.get("line1_text", l1_cfg.get("text", "")))
        l1_font_raw = ec_cfg.get("line1_font", l1_cfg.get("font", font_cfg.get("regular", "")))
        l1_font_path = resolve_repo_path(l1_font_raw) if l1_font_raw else None
        l1_size = float(ec_cfg.get("line1_size_px", l1_cfg.get("size_px", 21)))
        l1_track_em = float(ec_cfg.get("line1_tracking_em", l1_cfg.get("tracking_em", 0.40)))
        l1_color = self._hex_to_rgb01(ec_cfg.get("line1_color_hex", l1_cfg.get("color_hex", "#B9C8CE")))
        l1_opacity = float(ec_cfg.get("line1_opacity", l1_cfg.get("opacity", 0.85)))

        l2_text = str(ec_cfg.get("line2_text", l2_cfg.get("text", "")))
        l2_font_raw = ec_cfg.get("line2_font", l2_cfg.get("font", font_cfg.get("bold", "")))
        l2_font_path = resolve_repo_path(l2_font_raw) if l2_font_raw else None
        l2_size = float(ec_cfg.get("line2_size_px", l2_cfg.get("size_px", 56)))
        l2_track_em = float(ec_cfg.get("line2_tracking_em", l2_cfg.get("tracking_em", 0.24)))
        l2_color = self._hex_to_rgb01(ec_cfg.get("line2_color_hex", l2_cfg.get("color_hex", "#EEF4F6")))
        l2_opacity = float(ec_cfg.get("line2_opacity", l2_cfg.get("opacity", 1.0)))

        if not l1_text and not l2_text:
            LOGGER.info("End-credit enabled but both line1 and line2 text are empty; skipping.")
            return

        gap_px = float(ec_cfg.get("line_gap_px", 14))
        cx_frac = float(ec_cfg.get("center_x_frac", 0.50))
        cy_frac = float(ec_cfg.get("center_y_frac", 0.49))

        shadow_sigma = float(ec_cfg.get("backing_shadow_sigma_px", 52.0))
        shadow_opacity = float(ec_cfg.get("backing_shadow_opacity", 0.38))

        hal_sigma = float(ec_cfg.get("halation_sigma_px", hal_cfg.get("sigma_px", 12.0)))
        hal_intensity = float(ec_cfg.get("halation_intensity", hal_cfg.get("intensity", 0.18)))
        hal_color = self._hex_to_rgb01(ec_cfg.get("halation_color_hex", hal_cfg.get("color_hex", "#CFEAF2")))

        def _load_font(path: Path | None, size_px: int) -> Any:
            if path is not None and path.is_file():
                return ImageFont.truetype(str(path), size_px)
            return ImageFont.load_default()

        font1 = _load_font(l1_font_path, max(1, int(round(l1_size * ss))))
        font2 = _load_font(l2_font_path, max(1, int(round(l2_size * ss))))

        def _measure_tracked(
            draw_ctx: Any, text: str, font: Any, tracking_px: float
        ) -> tuple[list[float], float, float, float, float]:
            xs: list[float] = []
            cur_x = 0.0
            min_x, min_y = float("inf"), float("inf")
            max_x, max_y = float("-inf"), float("-inf")
            for idx, ch in enumerate(text):
                xs.append(cur_x)
                bbox = draw_ctx.textbbox((cur_x, 0.0), ch, font=font)
                if bbox[2] > bbox[0] and bbox[3] > bbox[1]:
                    min_x = min(min_x, float(bbox[0]))
                    min_y = min(min_y, float(bbox[1]))
                    max_x = max(max_x, float(bbox[2]))
                    max_y = max(max_y, float(bbox[3]))
                cur_x += float(font.getlength(ch))
                if idx < len(text) - 1:
                    cur_x += tracking_px
            if not math.isfinite(min_x):
                min_x, min_y, max_x, max_y = 0.0, 0.0, cur_x, 1.0
            return xs, min_x, min_y, max_x, max_y

        img1 = Image.new("L", (w2, h2), 0)
        img2 = Image.new("L", (w2, h2), 0)
        draw1 = ImageDraw.Draw(img1)
        draw2 = ImageDraw.Draw(img2)

        track1_px = l1_track_em * l1_size * ss
        track2_px = l2_track_em * l2_size * ss

        xs1, min_x1, min_y1, max_x1, max_y1 = _measure_tracked(draw1, l1_text, font1, track1_px)
        xs2, min_x2, min_y2, max_x2, max_y2 = _measure_tracked(draw2, l2_text, font2, track2_px)

        w_l1, h_l1 = max_x1 - min_x1, max_y1 - min_y1
        w_l2, h_l2 = max_x2 - min_x2, max_y2 - min_y2
        gap2 = gap_px * ss
        total_h = h_l1 + gap2 + h_l2

        cx2 = cx_frac * w2
        cy2 = cy_frac * h2
        top1 = cy2 - 0.5 * total_h
        top2 = top1 + h_l1 + gap2

        ox1 = (cx2 - 0.5 * w_l1) - min_x1
        oy1 = top1 - min_y1
        for ch, cx_ch in zip(l1_text, xs1):
            draw1.text((ox1 + cx_ch, oy1), ch, font=font1, fill=255)

        ox2 = (cx2 - 0.5 * w_l2) - min_x2
        oy2 = top2 - min_y2
        for ch, cx_ch in zip(l2_text, xs2):
            draw2.text((ox2 + cx_ch, oy2), ch, font=font2, fill=255)

        m1_2x = (
            torch.from_numpy(np.asarray(img1, dtype=np.float32) / 255.0)
            .unsqueeze(0)
            .unsqueeze(0)
            .to(self.device)
        )
        m2_2x = (
            torch.from_numpy(np.asarray(img2, dtype=np.float32) / 255.0)
            .unsqueeze(0)
            .unsqueeze(0)
            .to(self.device)
        )

        mask1 = F.interpolate(m1_2x, size=(self.h, self.w), mode="area").clamp_(0.0, 1.0).contiguous()
        mask2 = F.interpolate(m2_2x, size=(self.h, self.w), mode="area").clamp_(0.0, 1.0).contiguous()

        combined = torch.maximum(mask1, mask2)
        if shadow_sigma > 1e-4:
            shadow_raw = self._gaussian_blur_2d(combined, shadow_sigma)
            s_max = float(shadow_raw.max().item())
            shadow_mask = (shadow_raw / max(s_max, 1e-6)).clamp_(0.0, 1.0).contiguous()
        else:
            shadow_mask = combined.contiguous()

        self.end_credit = {
            "mask1": mask1,
            "mask2": mask2,
            "shadow_mask": shadow_mask,
            "color1": torch.tensor(l1_color, dtype=torch.float32, device=self.device).view(1, 3, 1, 1),
            "color2": torch.tensor(l2_color, dtype=torch.float32, device=self.device).view(1, 3, 1, 1),
            "halation_color": torch.tensor(hal_color, dtype=torch.float32, device=self.device).view(1, 3, 1, 1),
            "line1_opacity": l1_opacity,
            "line2_opacity": l2_opacity,
            "backing_shadow_opacity": shadow_opacity,
            "halation_sigma_px": hal_sigma,
            "halation_intensity": hal_intensity,
            "center_x_frac": cx_frac,
            "center_y_frac": cy_frac,
            "fade_in_start_s": float(ec_cfg.get("fade_in_start_s", t_cfg.get("fade_in_start_s", 51.2))),
            "fade_in_end_s": float(ec_cfg.get("fade_in_end_s", t_cfg.get("fade_in_end_s", 52.8))),
            "blur_start_px": float(ec_cfg.get("blur_start_px", t_cfg.get("blur_start_px", 5.0))),
            "scale_start": float(ec_cfg.get("scale_start", t_cfg.get("scale_start", 0.975))),
            "fade_out_start_s": float(ec_cfg.get("fade_out_start_s", t_cfg.get("fade_out_start_s", 56.2))),
            "fade_out_end_s": float(ec_cfg.get("fade_out_end_s", t_cfg.get("fade_out_end_s", 57.0))),
        }
        LOGGER.info(
            "End-credit GPU compositor initialized (2x SS -> %dx%d): '%s' / '%s' [%.2fs..%.2fs -> %.2fs..%.2fs]",
            self.w,
            self.h,
            l1_text,
            l2_text,
            self.end_credit["fade_in_start_s"],
            self.end_credit["fade_in_end_s"],
            self.end_credit["fade_out_start_s"],
            self.end_credit["fade_out_end_s"],
        )

    def _get_pinned_buffer(self, h: int, w: int, slot: str) -> torch.Tensor:
        key = (h, w, slot)
        buf = self._pinned_cache.get(key)
        if buf is None:
            buf = torch.empty((h, w, 3), dtype=torch.uint8, pin_memory=True)
            self._pinned_cache[key] = buf
        return buf

    def _upload_rgb24_to_lin_nchw(
        self,
        raw_rgb24: bytes | np.ndarray,
        h: int,
        w: int,
        slot: str,
    ) -> torch.Tensor:
        """Transfer rgb24 uint8 via pinned CPU memory (non_blocking=True) to CUDA float32 linear (1, 3, H, W)."""
        if isinstance(raw_rgb24, (bytes, bytearray, memoryview)):
            arr = np.frombuffer(raw_rgb24, dtype=np.uint8).reshape(h, w, 3)
        else:
            arr = raw_rgb24
        pinned = self._get_pinned_buffer(h, w, slot)
        np.copyto(pinned.numpy(), arr)
        gpu_u8 = pinned.to(self.device, non_blocking=True)
        lin_hwc = self.srgb_to_lin_lut[gpu_u8.long()]
        return lin_hwc.permute(2, 0, 1).unsqueeze(0).contiguous()

    def _get_1d_gaussian_kernel(self, sigma: float, channels: int = 3) -> tuple[torch.Tensor, int]:
        key = (round(float(sigma), 4), channels)
        radius = max(1, int(math.ceil(3.0 * float(sigma))))
        k = self._gauss_kernel_cache.get(key)
        if k is None:
            coords = torch.arange(-radius, radius + 1, dtype=torch.float32, device=self.device)
            k1d = torch.exp(-0.5 * (coords / float(sigma)).pow(2))
            k1d = k1d / k1d.sum()
            k = k1d.view(1, 1, -1).repeat(channels, 1, 1).contiguous()
            self._gauss_kernel_cache[key] = k
        return k, radius

    def _gaussian_blur_1d_x(self, x: torch.Tensor, sigma_x: float) -> torch.Tensor:
        if sigma_x <= 1e-4:
            return x
        c = x.shape[1]
        k1d, r = self._get_1d_gaussian_kernel(sigma_x, channels=c)
        kx = k1d.unsqueeze(2)  # (C, 1, 1, 2r+1)
        padded = F.pad(x, (r, r, 0, 0), mode="replicate")
        return F.conv2d(padded, kx, groups=c)

    def _gaussian_blur_2d(self, x: torch.Tensor, sigma: float) -> torch.Tensor:
        if sigma <= 1e-4:
            return x
        c = x.shape[1]
        k1d, r = self._get_1d_gaussian_kernel(sigma, channels=c)
        kx = k1d.unsqueeze(2)  # (C, 1, 1, 2r+1)
        ky = k1d.unsqueeze(3)  # (C, 1, 2r+1, 1)
        out = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), kx, groups=c)
        out = F.conv2d(F.pad(out, (0, 0, r, r), mode="replicate"), ky, groups=c)
        return out

    def _affine_warp_gpu(
        self,
        src_nchw: torch.Tensor,
        m_2x3: np.ndarray,
        out_w: int,
        out_h: int,
    ) -> torch.Tensor:
        in_h, in_w = int(src_nchw.shape[2]), int(src_nchw.shape[3])
        theta = _cv2_affine_to_torch_theta(m_2x3, in_w, in_h, out_w, out_h, self.device)
        grid = F.affine_grid(theta, size=(1, src_nchw.shape[1], out_h, out_w), align_corners=False)
        warped = F.grid_sample(
            src_nchw,
            grid,
            mode="bicubic",
            padding_mode="border",
            align_corners=False,
        )
        return warped.clamp_(min=0.0)

    def _grade_linear_gpu(
        self,
        rgb: torch.Tensor,
        ev: float,
        sat: float,
        contrast: float,
        tint_lin: tuple[float, float, float] | list[float],
        green_suppress: float,
        shadow_floor_lin: tuple[float, float, float] | list[float],
        red_orange_suppress: float = 0.0,
    ) -> torch.Tensor:
        """GPU linear color grade (exposure, 0.18-pivot contrast, sat, tint, green & red/orange suppress, shadow floor)."""
        c1 = rgb * float(2.0 ** float(ev))
        if abs(float(contrast) - 1.0) > 1e-6:
            c2 = 0.18 * (c1.clamp(min=1e-6) / 0.18).pow(float(contrast))
        else:
            c2 = c1.clamp(min=0.0)

        if abs(float(sat) - 1.0) > 1e-6:
            y = 0.2126 * c2[:, 0:1] + 0.7152 * c2[:, 1:2] + 0.0722 * c2[:, 2:3]
            c3 = y + float(sat) * (c2 - y)
        else:
            c3 = c2

        tint = torch.tensor(tint_lin, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        c3 = (c3 * tint).clamp(min=0.0)

        beta_g = float(green_suppress)
        if beta_g > 1e-6:
            r3 = c3[:, 0:1]
            g3 = c3[:, 1:2]
            b3 = c3[:, 2:3]
            g_ex = (g3 - torch.maximum(r3, b3)).clamp(min=0.0)
            m_g = (g_ex / (g3 + 1e-4)).clamp(0.0, 1.0)
            g4 = g3 * (1.0 - beta_g * m_g)
            b4 = b3 + (0.18 * beta_g) * m_g * g_ex
            c4 = torch.cat((r3, g4, b4), dim=1)
        else:
            c4 = c3

        beta_ro = float(red_orange_suppress)
        if beta_ro > 1e-6:
            r_w = c4[:, 0:1]
            g_w = c4[:, 1:2]
            b_w = c4[:, 2:3]
            r_ex = (r_w - torch.maximum(g_w, b_w)).clamp(min=0.0)
            yo_raw = (torch.minimum(r_w, g_w) - b_w).clamp(min=0.0)
            r_dom = ((r_w - 0.70 * g_w) / (r_w + 1e-4)).clamp(0.0, 1.0)
            warm_ex = r_ex + 0.65 * yo_raw * r_dom
            m_warm = (warm_ex / (r_w + 1e-4)).clamp(0.0, 1.0)
            m_warm = m_warm * m_warm * (3.0 - 2.0 * m_warm)
            y_w = 0.2126 * r_w + 0.7152 * g_w + 0.0722 * b_w
            cool_neutral = torch.cat((y_w * 0.96, y_w * 1.01, y_w * 1.04), dim=1)
            blend_w = (beta_ro * m_warm).clamp(0.0, 1.0)
            c4 = c4 * (1.0 - blend_w) + cool_neutral * blend_w

        floor_vals = [float(v) for v in shadow_floor_lin]
        if any(v > 0.0 for v in floor_vals):
            floor = torch.tensor(floor_vals, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
            c4 = c4 + floor * torch.exp(-c4.clamp(min=0.0) / 0.015)

        return c4.clamp_(min=0.0)

    def _compute_fade_multiplier(self, shot: dict[str, Any], global_frame_idx: int) -> float:
        fade_cfg = shot.get("fade_out")
        if not fade_cfg:
            return 1.0
        f_start = int(fade_cfg["start_frame"])
        f_end = int(fade_cfg["end_frame"])
        if global_frame_idx < f_start:
            return 1.0
        t = float(min(max((global_frame_idx - f_start) / max(f_end - f_start, 1), 0.0), 1.0))
        if str(fade_cfg.get("curve", "cosine")).lower() == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * t))
        return 1.0 - t

    def _apply_camera_rig_gpu(
        self,
        comp_work: torch.Tensor,
        cam_cfg: dict[str, Any] | None,
        p: float,
        global_frame_idx: int,
        shot_local_idx: int = 0,
    ) -> torch.Tensor:
        """Unified Camera Rig on GPU: zoom/roll (or multi-keyframe roll)/pan/tilt/drift (with fade) + zero-black-corner safety guard."""
        w, h = self.w, self.h
        h_ov, w_ov = int(comp_work.shape[2]), int(comp_work.shape[3])

        if cam_cfg:
            easing_name = str(cam_cfg.get("easing", "linear")).lower()
            if easing_name == "cosine":
                e = 0.5 * (1.0 - math.cos(math.pi * p))
            elif easing_name == "cubic":
                e = (4.0 * p * p * p) if p < 0.5 else (1.0 - ((-2.0 * p + 2.0) ** 3) * 0.5)
            else:
                e = p

            z_start = float(cam_cfg.get("zoom_start", 1.0))
            z_end = float(cam_cfg.get("zoom_end", z_start))
            z = z_start + e * (z_end - z_start)

            roll_kfs = cam_cfg.get("roll_keyframes")
            if roll_kfs and isinstance(roll_kfs, list) and len(roll_kfs) >= 1:
                kfs = sorted(roll_kfs, key=lambda k: float(k["t_local_s"]))
                t_local_s = float(shot_local_idx) / float(self.fps)
                if t_local_s <= float(kfs[0]["t_local_s"]):
                    roll_deg = float(kfs[0]["deg"])
                elif t_local_s >= float(kfs[-1]["t_local_s"]):
                    roll_deg = float(kfs[-1]["deg"])
                else:
                    roll_deg = float(kfs[-1]["deg"])
                    for idx_kf in range(len(kfs) - 1):
                        t0 = float(kfs[idx_kf]["t_local_s"])
                        t1 = float(kfs[idx_kf + 1]["t_local_s"])
                        if t0 <= t_local_s <= t1:
                            u = (t_local_s - t0) / max(t1 - t0, 1e-6)
                            w_cos = 0.5 * (1.0 - math.cos(math.pi * u))
                            roll_deg = float(kfs[idx_kf]["deg"]) + w_cos * (
                                float(kfs[idx_kf + 1]["deg"]) - float(kfs[idx_kf]["deg"])
                            )
                            break
            else:
                roll_start = float(cam_cfg.get("roll_start_deg", 0.0))
                roll_end = float(cam_cfg.get("roll_end_deg", roll_start))
                roll_deg = roll_start + e * (roll_end - roll_start)

            pan_start = float(cam_cfg.get("pan_x_start_px", 0.0))
            pan_end = float(cam_cfg.get("pan_x_end_px", pan_start))
            pan_x = pan_start + e * (pan_end - pan_start)

            tilt_start = float(cam_cfg.get("tilt_y_start_px", 0.0))
            tilt_end = float(cam_cfg.get("tilt_y_end_px", tilt_start))
            tilt_y = tilt_start + e * (tilt_end - tilt_start)

            drift_amp = float(cam_cfg.get("drift_amp_px", 0.0))
            drift_hz = float(cam_cfg.get("drift_hz", 0.0))
            if drift_amp > 0.0 and drift_hz > 0.0:
                t_sec = float(global_frame_idx) / float(self.fps)
                df_start = cam_cfg.get("drift_fade_start_s")
                df_end = cam_cfg.get("drift_fade_end_s")
                if df_start is not None and df_end is not None:
                    df_s = float(df_start)
                    df_e = float(df_end)
                    if t_sec >= df_e:
                        drift_amp = 0.0
                    elif t_sec > df_s:
                        u_df = (t_sec - df_s) / max(df_e - df_s, 1e-6)
                        drift_amp *= 0.5 * (1.0 + math.cos(math.pi * u_df))
                dx_drift = drift_amp * math.sin(2.0 * math.pi * drift_hz * t_sec)
                dy_drift = 0.65 * drift_amp * math.cos(2.0 * math.pi * (0.79 * drift_hz) * t_sec)
            else:
                dx_drift = 0.0
                dy_drift = 0.0
        else:
            z = 1.0
            roll_deg = 0.0
            pan_x = 0.0
            tilt_y = 0.0
            dx_drift = 0.0
            dy_drift = 0.0

        dx_tot = pan_x + dx_drift
        dy_tot = tilt_y + dy_drift
        theta = math.radians(roll_deg)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        abs_cos = abs(cos_t)
        abs_sin = abs(sin_t)

        t_x = abs(dx_tot)
        t_y = abs(dy_tot)
        z_req_w = (w * abs_cos + h * abs_sin) / max(float(w_ov) - 2.0 * t_x - 8.0, 1.0)
        z_req_h = (w * abs_sin + h * abs_cos) / max(float(h_ov) - 2.0 * t_y - 8.0, 1.0)
        z_safe = max(z, z_req_w, z_req_h)

        m_cam = np.array(
            [
                [
                    z_safe * cos_t,
                    -z_safe * sin_t,
                    w * 0.5 + dx_tot - z_safe * (w_ov * 0.5 * cos_t - h_ov * 0.5 * sin_t),
                ],
                [
                    z_safe * sin_t,
                    z_safe * cos_t,
                    h * 0.5 + dy_tot - z_safe * (w_ov * 0.5 * sin_t + h_ov * 0.5 * cos_t),
                ],
            ],
            dtype=np.float32,
        )
        return self._affine_warp_gpu(comp_work, m_cam, w, h)

    @torch.inference_mode()
    def compose_frame_rgb24(
        self,
        lower_rgb24: bytes | np.ndarray,
        src_h: int,
        src_w: int,
        shot: dict[str, Any],
        shot_local_idx: int,
        global_frame_idx: int,
        upper_rgb24: bytes | np.ndarray | None = None,
    ) -> np.ndarray:
        """Render a single 1080p RGB24 uint8 numpy array on CUDA float32."""
        w, h = self.w, self.h
        w_work, h_work = self.w_ov, self.h_ov
        y_px_work = self.y_px_ov
        y_norm_work = self.y_norm_ov
        x_norm_work = self.x_norm_ov

        geom = shot["geometry"]
        seam = shot["seam"]
        grade = shot["grade"]

        frame_count = int(shot["frame_count"])
        p = float(shot_local_idx) / float(max(frame_count - 1, 1))
        upper_enabled = bool(shot.get("upper_enabled", False))

        # 1. Pinned CPU -> CUDA + sRGB->Linear float32 LUT
        rgb_lin = self._upload_rgb24_to_lin_nchw(lower_rgb24, src_h, src_w, slot="lower")
        sx_ov = float(w_work) / float(src_w)
        sy_ov = float(h_work) / float(src_h)

        # 2. Lower & Upper Scale Coupling (1:1 Scale Parity)
        y_hor_orig = float(geom["y_horizon_orig"])
        y_lower_target = float(geom["y_lower_target"])
        lower_y_bias_frac = float(geom.get("lower_y_bias_frac", 0.0))
        y_lower_eff = y_lower_target + lower_y_bias_frac

        y_upper_target = float(geom["y_upper_start"]) + p * (
            float(geom["y_upper_end"]) - float(geom["y_upper_start"])
        )
        y_t = y_upper_target * h_work
        y_hor_inv_work = (1.0 - y_hor_orig) * h_work
        y_bias_px = float(geom.get("upper_y_bias_frac", 0.0)) * h_work

        s_low_req = max(1.0, (1.0 - y_lower_eff) / max(1.0 - y_hor_orig, 1e-6))
        s_up_min = (y_t - y_bias_px) / max(y_hor_inv_work, 1e-6)

        if bool(geom.get("scale_parity_mode", False)) and upper_enabled:
            s_base = max(s_low_req, s_up_min, float(geom.get("common_scale_min", 1.0)))
            s_low = s_base
            s_up = s_base * float(geom.get("upper_scale_ratio", 1.0))
        else:
            s_low = s_low_req
            s_up = max(float(geom.get("upper_scale", 1.06)), s_up_min, 1.0)

        # 3. Lower World Affine Warp (bicubic + border + clamp >= 0)
        dx_low_cfg_work = float(geom.get("lower_shift_x_px", 0.0)) * (float(w_work) / float(w))
        max_dx_low = max(0.0, 0.5 * (s_low - 1.0) * w_work)
        dx_low = float(min(max(dx_low_cfg_work, -max_dx_low), max_dx_low))
        tx_low = (1.0 - s_low) * w_work * 0.5 + dx_low
        ty_low = (y_lower_eff - s_low * y_hor_orig) * h_work

        if (
            abs(s_low * sx_ov - 1.0) > 1e-6
            or abs(s_low * sy_ov - 1.0) > 1e-6
            or abs(tx_low) > 0.05
            or abs(ty_low) > 0.05
        ):
            m_low = np.array(
                [[s_low * sx_ov, 0.0, tx_low], [0.0, s_low * sy_ov, ty_low]],
                dtype=np.float32,
            )
            lower_lin = self._affine_warp_gpu(rgb_lin, m_low, w_work, h_work)
        else:
            lower_lin = rgb_lin.clone()

        # 4. Lower World Linear Color Grade (with optional intro micro-exposure ramp & warm facade suppression)
        shadow_floor = grade.get("shadow_floor_lin", [0.0, 0.0, 0.0])
        lower_floor = grade.get("lower_shadow_floor_lin", shadow_floor)
        upper_floor = grade.get("upper_shadow_floor_lin", shadow_floor)
        red_orange_suppress = float(grade.get("red_orange_suppress", 0.0))

        intro_ev_offset = float(grade.get("intro_ev_offset", 0.0))
        intro_ev_dur = int(grade.get("intro_ev_duration_frames", 0))
        if abs(intro_ev_offset) > 1e-6 and intro_ev_dur > 0 and shot_local_idx < intro_ev_dur:
            t_intro = float(shot_local_idx) / float(max(intro_ev_dur, 1))
            ev_ramp = intro_ev_offset * 0.5 * (1.0 + math.cos(math.pi * t_intro))
        else:
            ev_ramp = 0.0

        lower_lin = self._grade_linear_gpu(
            lower_lin,
            ev=float(grade["lower_ev"]) + ev_ramp,
            sat=float(grade["lower_sat"]),
            contrast=float(grade["lower_contrast"]),
            tint_lin=grade["lower_tint_lin"],
            green_suppress=float(grade.get("green_suppress", 0.0)),
            shadow_floor_lin=lower_floor,
            red_orange_suppress=red_orange_suppress,
        )

        # 5. Unified Sky Corridor Tint & Climax Glow
        sky_corr_mix = float(grade.get("sky_corridor_mix", grade.get("sky_corridor_tint_strength", 0.0)))
        climax_strength = float(grade.get("climax_glow_strength", 0.0))
        if sky_corr_mix > 1e-6 or climax_strength > 1e-6:
            y_c = 0.5 * (y_upper_target + y_lower_target)
            w_corr = torch.exp(-(((y_norm_work - y_c) / 0.068) ** 2))
            if sky_corr_mix > 1e-6:
                c_corr = torch.tensor(
                    grade["sky_corridor_tint_lin"], dtype=torch.float32, device=self.device
                ).view(1, 3, 1, 1)
                m_c = sky_corr_mix * w_corr
                lower_lin = (1.0 - m_c) * lower_lin + m_c * c_corr
            if climax_strength > 1e-6:
                c_climax = torch.tensor(
                    grade["climax_glow_lin"], dtype=torch.float32, device=self.device
                ).view(1, 3, 1, 1)
                lower_lin = lower_lin + (climax_strength * w_corr) * c_climax

        # Preserve clean Lower World open-sky reference (zero shadow-cloud darkening band)
        lower_pre_eclipse = lower_lin

        # 6. Upper World + 2-Stage Soft Atmospheric Dissolution
        if upper_enabled:
            if upper_rgb24 is not None:
                upper_rgb_lin = self._upload_rgb24_to_lin_nchw(upper_rgb24, src_h, src_w, slot="upper")
            else:
                upper_rgb_lin = rgb_lin

            flip_mode = str(geom.get("upper_flip_mode", "flip_v")).lower()
            if flip_mode == "flip_v":
                u_rot = torch.flip(upper_rgb_lin, dims=[2])
            else:
                u_rot = torch.flip(upper_rgb_lin, dims=[2, 3])

            # Separable GPU Gaussian Optical Distance AA before warp
            aa_sigma = float(geom.get("upper_aa_sigma", 0.60))
            if aa_sigma > 1e-4:
                u_rot = self._gaussian_blur_2d(u_rot, aa_sigma)

            # Planar uniform affine warp
            dx_cfg_work = float(geom.get("upper_shift_x_px", 0.0)) * (float(w_work) / float(w))
            max_dx = max(0.0, 0.5 * (s_up - 1.0) * w_work)
            dx = float(min(max(dx_cfg_work, -max_dx), max_dx))
            tx_up = (1.0 - s_up) * w_work * 0.5 + dx
            ty_up = y_t - s_up * y_hor_inv_work - y_bias_px
            m_up = np.array(
                [[s_up * sx_ov, 0.0, tx_up], [0.0, s_up * sy_ov, ty_up]],
                dtype=np.float32,
            )

            # Stage 2 feather & organic contour bounds determine y_cut
            feather_px = max(float(seam.get("feather_frac", 0.065)) * h_work, 1.0)
            feather_above_ratio = float(seam.get("feather_above_ratio", 0.35))
            feather_below_ratio = float(seam.get("feather_below_ratio", 0.65))
            contour_amp_px = float(seam.get("contour_amp_px", 10.0)) * (float(h_work) / float(h))

            y_cut = min(
                h_work,
                max(
                    8,
                    int(math.ceil(y_t + abs(contour_amp_px) + feather_below_ratio * feather_px + 4.0)),
                ),
            )

            upper_lin = self._affine_warp_gpu(u_rot, m_up, w_work, y_cut)
            upper_graded = self._grade_linear_gpu(
                upper_lin,
                ev=float(grade["upper_ev"]) + ev_ramp,
                sat=float(grade["upper_sat"]),
                contrast=float(grade["upper_contrast"]),
                tint_lin=grade["upper_tint_lin"],
                green_suppress=float(grade.get("green_suppress", 0.0)),
                shadow_floor_lin=upper_floor,
                red_orange_suppress=red_orange_suppress,
            )

            # Sample actual local Lower World sky row RGB(x) from clean sky corridor
            r0 = int(min(max(round(y_t + 0.010 * h_work), 0), h_work - 4))
            r1 = int(min(max(round(y_lower_target * h_work - 0.015 * h_work), r0 + 2), h_work))
            sky_band = lower_pre_eclipse[:, :, r0:r1, :]  # (1, 3, band_h, W_work)
            sky_q = float(seam.get("sky_sample_quantile", 0.70))
            if 0.0 < sky_q < 1.0:
                sky_strip = torch.quantile(sky_band, sky_q, dim=2, keepdim=True)
            else:
                sky_strip = sky_band.mean(dim=2, keepdim=True)

            sky_sigma_x = float(seam.get("sky_sample_sigma_x", 96.0)) * (float(w_work) / float(w))
            c_sky = self._gaussian_blur_1d_x(sky_strip, sky_sigma_x)  # (1, 3, 1, W_work)

            # Luminance floor so melt target is never dark brown/black
            y_min = float(seam.get("scatter_sky_y_min", 0.16))
            if y_min > 0.0:
                y_sky = 0.2126 * c_sky[:, 0:1] + 0.7152 * c_sky[:, 1:2] + 0.0722 * c_sky[:, 2:3]
                scale_floor = torch.clamp(y_min / y_sky.clamp(min=1e-4), min=1.0)
                sampled_sky = c_sky * scale_floor
            else:
                sampled_sky = c_sky

            # Stage 1: Aerial Pre-Lift (contrast dissolution + shadow floor lift + aerial scatter)
            y_px_cut = y_px_work[:, :, :y_cut, :]
            if "prelift_start_frac" in seam and seam["prelift_start_frac"] is not None:
                y_pre0 = float(seam["prelift_start_frac"]) * h_work
            else:
                y_pre0 = y_t - float(seam.get("prelift_above_frac", 0.065)) * h_work

            if "prelift_end_frac" in seam and seam["prelift_end_frac"] is not None:
                y_pre1 = float(seam["prelift_end_frac"]) * h_work
            else:
                y_pre1 = y_t + float(seam.get("prelift_below_frac", 0.035)) * h_work

            v_pre = ((y_px_cut - y_pre0) / max(y_pre1 - y_pre0, 1.0)).clamp(0.0, 1.0)
            prelift_gamma = float(seam.get("prelift_gamma", 1.6))
            w_pre = v_pre.pow(prelift_gamma)

            k_desat = float(seam.get("scatter_desat", 0.65))
            y_up = (
                0.2126 * upper_graded[:, 0:1]
                + 0.7152 * upper_graded[:, 1:2]
                + 0.0722 * upper_graded[:, 2:3]
            )
            u_desat = y_up + (1.0 - k_desat * w_pre) * (upper_graded - y_up)

            sky_floor_ratio = float(seam.get("prelift_sky_floor_ratio", 0.78))
            u_lifted = torch.maximum(u_desat, (w_pre * sky_floor_ratio) * sampled_sky)

            mix_max = float(seam.get("prelift_mix_max", 0.72))
            lum_boost = float(seam.get("scatter_lum_boost", 1.04))
            mix_w = (w_pre * mix_max).clamp(0.0, 0.95)
            upper_dissolved = (1.0 - mix_w) * u_lifted + mix_w * (lum_boost * sampled_sky)

            # Stage 2: Smooth Multi-Octave Organic-Modulated Cosine Alpha
            if abs(contour_amp_px) > 1e-4:
                phases = seam.get("contour_phases_rad", [0.4, 1.9, 3.7])
                p0 = float(phases[0]) if len(phases) > 0 else 0.4
                p1 = float(phases[1]) if len(phases) > 1 else 1.9
                p2 = float(phases[2]) if len(phases) > 2 else 3.7
                drift_rad_s = float(seam.get("contour_drift_rad_s", 0.0))
                t_drift = drift_rad_s * (float(global_frame_idx) / float(self.fps))

                two_pi = 2.0 * math.pi
                wave = (
                    0.55 * torch.sin(two_pi * 1.0 * x_norm_work + p0 + t_drift)
                    + 0.30 * torch.sin(two_pi * 2.3 * x_norm_work + p1 - 0.6 * t_drift)
                    + 0.15 * torch.sin(two_pi * 4.7 * x_norm_work + p2 + 0.4 * t_drift)
                )
                dy_contour = contour_amp_px * wave  # (1, 1, 1, W_work)
            else:
                dy_contour = 0.0

            y_eff = y_t + dy_contour
            y_a0 = y_eff - feather_above_ratio * feather_px
            u_alpha = ((y_px_cut - y_a0) / feather_px).clamp(0.0, 1.0)
            alpha = 0.5 * (1.0 + torch.cos(math.pi * u_alpha))  # (1, 1, y_cut, W_work)

            comp_work = lower_lin.clone()
            comp_work[:, :, :y_cut, :] = (
                alpha * upper_dissolved + (1.0 - alpha) * lower_lin[:, :, :y_cut, :]
            )
        else:
            comp_work = lower_lin

        # 7. Unified Camera Rig (overscan 2304x1296 -> 1920x1080)
        cam_cfg = shot.get("camera_rig")
        if self.overscan_enabled or cam_cfg:
            comp_lin = self._apply_camera_rig_gpu(
                comp_work, cam_cfg, p, global_frame_idx, shot_local_idx=shot_local_idx
            )
        else:
            comp_lin = comp_work

        # 8. Shared GPU Finishing
        # 8.1 Quarter-res optical halation
        if self.hal_strength > 1e-6:
            h_m = (comp_lin - self.hal_thresh).clamp(min=0.0)
            qw, qh = max(w // 4, 1), max(h // 4, 1)
            h_q = F.interpolate(h_m, size=(qh, qw), mode="area")
            h_blur_q = self._gaussian_blur_2d(h_q, self.hal_sigma_q)
            h_blur = F.interpolate(h_blur_q, size=(h, w), mode="bilinear", align_corners=False)
            comp_lin = comp_lin + self.hal_strength * self.hal_tint * h_blur

        # 8.2 Optical vignette
        comp_lin = comp_lin * self.vignette_mult

        # 8.3 shot_05 cosine fade-to-black
        fade = self._compute_fade_multiplier(shot, global_frame_idx)
        if fade < 1.0:
            comp_lin = comp_lin * fade

        # 8.4 Filmic tonemap + Linear -> sRGB
        x = comp_lin.clamp(min=0.0)
        mapped = (x * (1.0 + 0.14 * x)) / (1.0 + 1.14 * x)
        srgb_01 = torch.where(
            mapped <= 0.0031308,
            mapped * 12.92,
            1.055 * mapped.clamp(min=1e-12).pow(1.0 / 2.4) - 0.055,
        ).clamp(0.0, 1.0)

        # 8.4b High-Resolution GPU float32 End-Credit Compositor (after tonemap/sRGB, before 35mm grain)
        credit_opacity = 0.0
        if self.end_credit is not None:
            ec = self.end_credit
            t_sec = float(global_frame_idx) / float(self.fps)
            if t_sec >= ec["fade_in_start_s"] and global_frame_idx <= self.total_frames - 1:
                if t_sec < ec["fade_in_end_s"]:
                    u_in = (t_sec - ec["fade_in_start_s"]) / max(
                        ec["fade_in_end_s"] - ec["fade_in_start_s"], 1e-6
                    )
                    u_in = min(max(u_in, 0.0), 1.0)
                    e_in = 1.0 - (1.0 - u_in) ** 3
                    op_in = e_in
                    blur_sigma = ec["blur_start_px"] * (1.0 - e_in)
                    scale = ec["scale_start"] + (1.0 - ec["scale_start"]) * e_in
                else:
                    op_in = 1.0
                    blur_sigma = 0.0
                    scale = 1.0

                f_out_start = int(round(ec["fade_out_start_s"] * self.fps))
                f_out_end = min(int(round(ec["fade_out_end_s"] * self.fps)), self.total_frames - 1)
                if global_frame_idx >= f_out_end:
                    op_out = 0.0
                elif global_frame_idx > f_out_start:
                    t_end_norm = float(global_frame_idx - f_out_start) / float(
                        max(f_out_end - f_out_start, 1)
                    )
                    t_end_norm = min(max(t_end_norm, 0.0), 1.0)
                    op_out = 0.5 * (1.0 + math.cos(math.pi * t_end_norm))
                else:
                    op_out = 1.0

                credit_opacity = op_in * op_out
                if credit_opacity > 1e-6:
                    m1_curr = ec["mask1"]
                    m2_curr = ec["mask2"]
                    sh_curr = ec["shadow_mask"]

                    if abs(scale - 1.0) > 1e-4:
                        inv_s = 1.0 / scale
                        cx_n = 2.0 * ec["center_x_frac"] - 1.0
                        cy_n = 2.0 * ec["center_y_frac"] - 1.0
                        theta_ec = torch.tensor(
                            [[[inv_s, 0.0, cx_n * (1.0 - inv_s)], [0.0, inv_s, cy_n * (1.0 - inv_s)]]],
                            dtype=torch.float32,
                            device=self.device,
                        )
                        stacked = torch.cat((m1_curr, m2_curr, sh_curr), dim=1)
                        grid_ec = F.affine_grid(theta_ec, size=stacked.shape, align_corners=False)
                        warped_ec = F.grid_sample(
                            stacked,
                            grid_ec,
                            mode="bicubic",
                            padding_mode="zeros",
                            align_corners=False,
                        ).clamp_(0.0, 1.0)
                        m1_curr = warped_ec[:, 0:1]
                        m2_curr = warped_ec[:, 1:2]
                        sh_curr = warped_ec[:, 2:3]

                    if blur_sigma > 0.05:
                        m1_curr = self._gaussian_blur_2d(m1_curr, blur_sigma)
                        m2_curr = self._gaussian_blur_2d(m2_curr, blur_sigma)

                    # 1. Soft dark atmospheric backing shadow (attenuates backdrop behind text)
                    srgb_01 = srgb_01 * (1.0 - ec["backing_shadow_opacity"] * credit_opacity * sh_curr)

                    # 2. Subtle cool cyan-white optical halation/bloom around Line 2
                    if ec["halation_intensity"] > 1e-6 and ec["halation_sigma_px"] > 1e-4:
                        hal_m2 = self._gaussian_blur_2d(m2_curr, ec["halation_sigma_px"])
                        srgb_01 = (
                            srgb_01
                            + (ec["halation_intensity"] * credit_opacity) * ec["halation_color"] * hal_m2
                        )

                    # 3. Alpha-composite Line 1 & Line 2 over srgb_01
                    a1 = (ec["line1_opacity"] * credit_opacity) * m1_curr
                    srgb_01 = srgb_01 * (1.0 - a1) + ec["color1"] * a1
                    a2 = (ec["line2_opacity"] * credit_opacity) * m2_curr
                    srgb_01 = srgb_01 * (1.0 - a2) + ec["color2"] * a2
                    srgb_01 = srgb_01.clamp(0.0, 1.0)

        srgb_f = srgb_01 * 255.0

        # 8.5 Deterministic 35mm fine organic film grain (half-res + bilinear upsample)
        grain_env = max(fade, credit_opacity)
        grain_sigma_eff = self.grain_sigma * grain_env
        if grain_sigma_eff > 1e-6:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(self.grain_seed_base + global_frame_idx * self.grain_seed_step)
            g_small = torch.empty(
                (1, 1, max(h // 2, 1), max(w // 2, 1)), dtype=torch.float32, device=self.device
            ).normal_(0.0, grain_sigma_eff * 255.0, generator=gen)
            grain = F.interpolate(g_small, size=(h, w), mode="bilinear", align_corners=False)
            y_srgb = (
                0.2126 * srgb_f[:, 0:1] + 0.7152 * srgb_f[:, 1:2] + 0.0722 * srgb_f[:, 2:3]
            ) / 255.0
            w_y = 0.4 + 2.4 * y_srgb * (1.0 - y_srgb)
            srgb_f = (srgb_f + grain * w_y).clamp(0.0, 255.0)

        out_u8 = srgb_f.squeeze(0).permute(1, 2, 0).round().to(torch.uint8).cpu().numpy()
        return out_u8


# ---------------------------------------------------------------------------
# CFR Verification & Streaming NVENC Render
# ---------------------------------------------------------------------------


def verify_cfr(
    ffprobe_bin: str,
    video_path: Path,
    expected_frames: int,
    expected_width: int = 1920,
    expected_height: int = 1080,
    fps: int = 24,
) -> dict[str, Any]:
    """Verify strict CFR fps, resolution, yuv420p, exact frame count, and frame delta bounds."""
    probe_cmd = [
        ffprobe_bin, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration,pix_fmt",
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
    dt_tol = 0.0010
    cfr_ok = (
        int(st["width"]) == expected_width
        and int(st["height"]) == expected_height
        and st.get("pix_fmt") == "yuv420p"
        and st.get("r_frame_rate") == expected_rate
        and st.get("avg_frame_rate") == expected_rate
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
        "status": "PASS" if cfr_ok else "FAIL",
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


def render_master_gpu(
    compositor: MasterIncursionGPUCompositor,
    cfg: dict[str, Any],
    ffmpeg_bin: str,
    ffprobe_bin: str,
    start_frame: int,
    end_frame: int,
    out_path: Path,
    audio_wav: Path | None,
    use_hwaccel_cuda: bool = True,
) -> dict[str, Any]:
    """Stream GPU-composed RGB24 frames directly to FFmpeg h264_nvenc CQ 15 and verify CFR."""
    global_cfg = cfg["global"]
    width = int(global_cfg.get("width", 1920))
    height = int(global_cfg.get("height", 1080))
    fps = int(global_cfg.get("fps", 24))
    enc = global_cfg.get("encoder", {})
    acfg = global_cfg.get("audio", {})

    total_out_frames = end_frame - start_frame + 1
    audio_start_s = start_frame / float(fps)
    audio_dur_s = total_out_frames / float(fps)

    # 1. Fail-fast plate verification for ALL overlapping shots BEFORE launching encoder
    active_shots: list[dict[str, Any]] = []
    for shot in cfg["shots"]:
        sf, ef = int(shot["frame_start"]), int(shot["frame_end"])
        ov_s = max(sf, start_frame)
        ov_e = min(ef, end_frame)
        if ov_s <= ov_e:
            plate_path = resolve_plate_path(shot, global_cfg)
            plate_info = verify_shot_plate_budget(ffprobe_bin, shot, plate_path)
            LOGGER.info(
                "[%s] Plate verified: %s (%dx%d, total=%df, req=%df, offset=%df)",
                shot["id"],
                rel_str(plate_path),
                plate_info["width"],
                plate_info["height"],
                plate_info["plate_total"],
                plate_info["required_frames"],
                plate_info["upper_offset"],
            )
            active_shots.append(
                {
                    "shot": shot,
                    "render_start": ov_s,
                    "render_end": ov_e,
                    "plate_path": plate_path,
                    "plate_info": plate_info,
                }
            )

    if not active_shots:
        raise ValueError(f"No shots overlap frame range f={start_frame}..{end_frame}")

    # 2. Build FFmpeg NVENC command
    vcodec = str(enc.get("vcodec", enc.get("nvenc_vcodec", "h264_nvenc")))
    nv_preset = str(enc.get("preset", enc.get("nvenc_preset", "p6")))
    nv_tune = str(enc.get("tune", enc.get("nvenc_tune", "hq")))
    nv_cq = str(enc.get("cq", enc.get("nvenc_cq", 15)))
    nv_maxrate = str(enc.get("maxrate", enc.get("nvenc_maxrate", "35M")))
    nv_bufsize = str(enc.get("bufsize", enc.get("nvenc_bufsize", "70M")))
    nv_lookahead = str(enc.get("rc_lookahead", enc.get("nvenc_rc_lookahead", 32)))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ff_cmd = [
        ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "warning",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "pipe:0",
    ]
    if audio_wav is not None:
        if not audio_wav.is_file():
            raise FileNotFoundError(f"Audio WAV not found: {audio_wav}")
        ff_cmd.extend(
            [
                "-ss", f"{audio_start_s:.6f}",
                "-t", f"{audio_dur_s:.6f}",
                "-i", str(audio_wav),
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-c:a", "aac",
                "-b:a", str(acfg.get("bitrate", "256k")),
                "-ar", str(int(acfg.get("sample_rate_hz", 48000))),
                "-ac", "2",
                "-shortest",
            ]
        )
    else:
        ff_cmd.extend(["-map", "0:v:0"])

    ff_cmd.extend(
        [
            "-c:v", vcodec,
            "-preset", nv_preset,
            "-tune", nv_tune,
            "-rc", "vbr",
            "-cq", nv_cq,
            "-b:v", "0",
            "-maxrate", nv_maxrate,
            "-bufsize", nv_bufsize,
            "-spatial-aq", "1",
            "-temporal-aq", "1",
            "-rc-lookahead", nv_lookahead,
            "-pix_fmt", "yuv420p",
            "-fps_mode", "cfr",
            "-r", str(fps),
            "-movflags", "+faststart",
            str(out_path),
        ]
    )

    LOGGER.info(
        "GPU NVENC render f=%d..%d (%df / %.2fs, %s preset=%s cq=%s, audio=%s) -> %s",
        start_frame,
        end_frame,
        total_out_frames,
        audio_dur_s,
        vcodec,
        nv_preset,
        nv_cq,
        rel_str(audio_wav) if audio_wav else "NONE",
        rel_str(out_path),
    )

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    emitted = 0

    try:
        for seg in active_shots:
            shot = seg["shot"]
            sid = str(shot["id"])
            sf = int(shot["frame_start"])
            pinfo = seg["plate_info"]
            local_start = seg["render_start"] - sf
            local_end = seg["render_end"] - sf

            for local_idx, lower_bytes, upper_bytes in iter_plate_frames_sequential(
                ffmpeg_bin=ffmpeg_bin,
                plate_path=seg["plate_path"],
                shot_id=sid,
                width=pinfo["width"],
                height=pinfo["height"],
                local_start=local_start,
                local_end=local_end,
                upper_offset=pinfo["upper_offset"],
                use_hwaccel_cuda=use_hwaccel_cuda,
            ):
                gf = sf + local_idx
                out_rgb = compositor.compose_frame_rgb24(
                    lower_rgb24=lower_bytes,
                    src_h=pinfo["height"],
                    src_w=pinfo["width"],
                    shot=shot,
                    shot_local_idx=local_idx,
                    global_frame_idx=gf,
                    upper_rgb24=upper_bytes,
                )
                proc.stdin.write(out_rgb.tobytes())
                emitted += 1
                if emitted % 120 == 0 or emitted == total_out_frames:
                    dt = max(time.perf_counter() - t0, 1e-6)
                    LOGGER.info(
                        "  encoded %d / %d frames (%.1f%% | %.2f fps)",
                        emitted,
                        total_out_frames,
                        100.0 * emitted / total_out_frames,
                        emitted / dt,
                    )
    finally:
        proc.stdin.close()

    ff_stderr = (proc.stderr.read() if proc.stderr else b"").decode("utf-8", errors="replace")
    rc = proc.wait()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    if rc != 0 or not out_path.is_file():
        raise RuntimeError(f"FFmpeg NVENC encode failed (rc={rc}): {ff_stderr[-1000:]}")

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
    peak_reserved_mb = round(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0), 2)
    avg_fps = round(emitted / max(elapsed, 1e-6), 2)
    cfr_check = verify_cfr(
        ffprobe_bin,
        out_path,
        expected_frames=total_out_frames,
        expected_width=width,
        expected_height=height,
        fps=fps,
    )

    telemetry = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cuda_device_name": compositor.gpu_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "encoder": vcodec,
        "nvenc_preset": nv_preset,
        "nvenc_cq": int(nv_cq),
        "output": rel_str(out_path),
        "frame_range": [start_frame, end_frame],
        "total_frames": emitted,
        "render_seconds": round(elapsed, 2),
        "avg_fps": avg_fps,
        "peak_vram_mb": peak_vram_mb,
        "peak_vram_reserved_mb": peak_reserved_mb,
        "size_mb": round(out_path.stat().st_size / 1e6, 2),
        "cfr_check": cfr_check,
    }
    LOGGER.info(
        "GPU Telemetry: %s | %s | %df in %.2fs (%.2f fps) | peak VRAM %.1f MiB | CFR=%s",
        compositor.gpu_name,
        vcodec,
        emitted,
        elapsed,
        avg_fps,
        peak_vram_mb,
        cfr_check["status"],
    )
    return telemetry


def _parse_frame_range(spec: str) -> tuple[int, int]:
    parts = spec.strip().split("-")
    if len(parts) != 2:
        raise ValueError(f"Invalid --frames spec '{spec}'; expected START-END (e.g. 0-23)")
    s, e = int(parts[0]), int(parts[1])
    if s < 0 or e < s:
        raise ValueError(f"Invalid --frames range {s}..{e}")
    return s, e


def _apply_cli_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    """Apply location-agnostic CLI overrides into the loaded config dict in place."""
    global_cfg = cfg.setdefault("global", {})
    if args.assets_dir is not None:
        global_cfg["plates_dir"] = str(args.assets_dir)
    if args.audio is not None:
        global_cfg["locked_master_audio_wav"] = str(args.audio)
        audio_cfg = global_cfg.setdefault("audio", {})
        audio_cfg["locked_wav"] = str(args.audio)
    if args.output is not None:
        global_cfg["output_master"] = str(args.output)
    if args.telemetry_json is not None:
        global_cfg["gpu_telemetry_json"] = str(args.telemetry_json)

    ec_cfg = global_cfg.get("end_credit")
    if args.credit_line1 is not None or args.credit_line2 is not None:
        if not isinstance(ec_cfg, dict):
            ec_cfg = {"enabled": True}
            global_cfg["end_credit"] = ec_cfg
        ec_cfg["enabled"] = True
        if args.credit_line1 is not None:
            ec_cfg["line1_text"] = args.credit_line1
            if isinstance(ec_cfg.get("line1"), dict):
                ec_cfg["line1"]["text"] = args.credit_line1
        if args.credit_line2 is not None:
            ec_cfg["line2_text"] = args.credit_line2
            if isinstance(ec_cfg.get("line2"), dict):
                ec_cfg["line2"]["text"] = args.credit_line2


def main() -> int:
    parser = argparse.ArgumentParser(
        description="GPU-Accelerated Cinematic Mirror Incursion Renderer (PyTorch CUDA + NVDEC/NVENC)"
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to project config JSON")
    parser.add_argument("--assets-dir", type=Path, default=None, help="Override global.plates_dir")
    parser.add_argument("--audio", type=Path, default=None, help="Override global.locked_master_audio_wav")
    parser.add_argument("--credit-line1", type=str, default=None, help="Override end_credit line 1 text")
    parser.add_argument("--credit-line2", type=str, default=None, help="Override end_credit line 2 text")
    parser.add_argument("--output", type=Path, default=None, help="Override global.output_master")
    parser.add_argument("--telemetry-json", type=Path, default=None, help="Override global.gpu_telemetry_json")
    parser.add_argument("--frames", type=str, default=None, help="Optional frame range START-END (e.g. 0-23)")
    parser.add_argument("--dry-smoke", action="store_true", help="Run 24-frame (0-23) CUDA+NVENC smoke test")
    parser.add_argument("--no-nvdec", action="store_true", help="Disable -hwaccel cuda on decode")
    parser.add_argument(
        "--check-gpu",
        action="store_true",
        help="Run PyTorch CUDA + FFmpeg h264_nvenc pre-flight check and exit 0/1",
    )
    args = parser.parse_args()

    setup_logging()

    if args.check_gpu:
        ok, info = check_gpu_and_nvenc()
        print(json.dumps(info, indent=2))
        return 0 if ok else 1

    if args.config is None:
        parser.error("--config is required unless --check-gpu is specified.")

    ffmpeg_bin = require_binary("ffmpeg")
    ffprobe_bin = require_binary("ffprobe")

    # Fail-fast GPU & NVENC pre-flight
    ok, gpu_info = check_gpu_and_nvenc(ffmpeg_bin)
    if not ok:
        LOGGER.error("GPU/NVENC pre-flight failed: %s", json.dumps(gpu_info))
        return 1

    cfg_path = resolve_repo_path(args.config)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    _apply_cli_overrides(cfg, args)
    global_cfg = cfg["global"]

    compositor = MasterIncursionGPUCompositor(cfg)
    use_hwaccel_cuda = not args.no_nvdec

    total_frames = int(global_cfg.get("total_frames", 1368))
    if args.frames:
        start_f, end_f = _parse_frame_range(args.frames)
    elif args.dry_smoke:
        start_f, end_f = 0, min(23, total_frames - 1)
    else:
        start_f, end_f = 0, total_frames - 1

    if args.output is not None:
        out_path = resolve_repo_path(args.output)
    elif args.dry_smoke:
        out_path = REPO_ROOT / "renders" / "smoke_test_gpu.mp4"
    elif global_cfg.get("output_master"):
        out_path = resolve_repo_path(global_cfg["output_master"])
    else:
        raise ValueError("No output path provided (--output or global.output_master).")

    audio_wav: Path | None = None
    if not args.dry_smoke:
        if args.audio is not None:
            audio_wav = resolve_repo_path(args.audio)
        elif global_cfg.get("audio", {}).get("locked_wav"):
            audio_wav = resolve_repo_path(global_cfg["audio"]["locked_wav"])
        elif global_cfg.get("locked_master_audio_wav"):
            audio_wav = resolve_repo_path(global_cfg["locked_master_audio_wav"])

    telemetry = render_master_gpu(
        compositor=compositor,
        cfg=cfg,
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
        start_frame=start_f,
        end_frame=end_f,
        out_path=out_path,
        audio_wav=audio_wav,
        use_hwaccel_cuda=use_hwaccel_cuda,
    )

    telemetry_target = (
        args.telemetry_json
        if args.telemetry_json is not None
        else global_cfg.get("gpu_telemetry_json", DEFAULT_TELEMETRY_OUT)
    )
    telemetry_path = resolve_repo_path(telemetry_target)
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    telemetry_path.write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
    LOGGER.info("Telemetry written -> %s", rel_str(telemetry_path))

    if telemetry.get("cfr_check") and telemetry["cfr_check"].get("status") != "PASS":
        LOGGER.error("CFR verification FAILED: %s", telemetry["cfr_check"])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
