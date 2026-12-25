<p align="center">
  <img src=".github/media/banner.svg" alt="Cinematic Mirror Incursion — GPU-Accelerated Aerial VFX Pipeline" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-CUDA%20float32-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch CUDA float32">
  <img src="https://img.shields.io/badge/FFmpeg-NVDEC%20%2F%20h264__nvenc-007808?style=flat-square&logo=ffmpeg&logoColor=white" alt="FFmpeg NVENC">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-4BA3B5?style=flat-square" alt="MIT License"></a>
</p>

# Cinematic Mirror Incursion

Location-agnostic, GPU-accelerated AI Agent Skill and production pipeline for turning aerial drone or helicopter footage of any city, coastline, or urban corridor into a seamless **Mirror Incursion** film—an upright Lower World meeting a 180-degree inverted Upper World across a luminous atmospheric collision corridor—built on **PyTorch CUDA `float32`** linear-light compositing, **FFmpeg `h264_nvenc`**, broadcast **EBU R128** audio mastering, and **6 automated QA gates**.

---

## Overview

`cinematic-mirror-incursion` packages a deterministic, four-stage video production workflow and its operational specification (`SKILL.md`) for both autonomous AI coding agents and direct CLI execution:

1. **Pure 1:1 All-Intra CFR Plate Preparation** (`scripts/prepare_plates.py`)
2. **Two-Pass EBU R128 Broadcast Audio Mastering** (`scripts/mix_audio_master.py`)
3. **PyTorch CUDA `float32` Compositor & NVDEC/NVENC Renderer** (`scripts/render_incursion_gpu.py`)
4. **Automated 6-Gate Quality Assurance Verifier** (`scripts/verify_qa_gates.py`)

Every script is decoupled, configuration-driven, and free of hardcoded locations, paths, or commercial media assets.

---

## Architecture & Core Invariants

```mermaid
flowchart LR
    RAW["Raw Aerial Clips"] --> S1["1. prepare_plates.py<br/>All-Intra 1:1 CFR + Tail Budget"]
    AUD["Backbone WAV + SFX Stems"] --> S2["2. mix_audio_master.py<br/>48 kHz 24-bit Two-Pass EBU R128"]
    CFG["project_config.json"] --> S1
    CFG --> S2
    CFG --> S3

    S1 --> S3["3. render_incursion_gpu.py<br/>NVDEC Ring-Buffer -> CUDA float32<br/>2-Stage Dissolution + Overscan Rig<br/>-> h264_nvenc + AAC Mux"]
    S2 --> S3
    S3 --> S4["4. verify_qa_gates.py<br/>6 Automated QA Gates + Contact Sheet"]
    TH["templates/qa_thresholds.json"] --> S4
```

### Enforced Engineering Invariants

- **`vidstab=OFF` & `minterpolate=OFF` (Pure 1:1 CFR 24fps):** Source clips are conformed strictly to All-Intra constant frame rate (`-vsync cfr -g 1 -bf 0 -crf 10`) with mandatory tail handles (`>= 4.0 s`) and fail-fast frame-budget checks (`plate_frames >= frame_count + upper_offset`). Zero ping-pong looping or modulo wrap-around.
- **Single-Camera Motion Parity (`Flip V` + Temporal Offset + Spatial Shift):** The Upper World uses vertical-only inversion (`Flip V`), short temporal offset via an in-memory `collections.deque` NVDEC ring-buffer, horizontal spatial shift, and optical distance anti-aliasing (`sigma ~ 0.60`). Horizontal flips on lateral pans are forbidden.
- **Strict Layer Order & 2-Stage Luminous Aerial Dissolution:** Upper World is composited strictly OVER Lower World in linear `float32` (IEC 61966-2-1 LUT). Stage 1 samples local Lower-World sky luminance with a wide horizontal GPU Gaussian blur and applies aerial pre-lift (desaturation, shadow-floor lift, sky scatter mix); Stage 2 applies a multi-octave organically modulated cosine alpha feather across a clean 12%–25% sky corridor. No synthetic cloud/smoke cutouts.
- **Unified Overscan Virtual Camera Rig:** Lower and Upper worlds are merged first, then transformed together in a single GPU bicubic `grid_sample` warp (`roll`, `push-in`, `tilt`, `sway`) inside a guaranteed overscan margin (`common_scale_min >= 1.22`), preventing black corner warp triangles.
- **Single Master Show-LUT:** One unified linear-light color target governs Act II through the finale, with relative Upper-World underexposure (`-0.5` to `-0.8 EV`) and shared quarter-resolution halation, vignette, and deterministic 35mm film grain.
- **6 Automated QA Gates:** `verify_qa_gates.py` machine-verifies (1) CIELAB `ΔE76` color unification, (2) cut-boundary continuity and intra-shot stability, (3) corner/edge cleanliness against warp leaks, (4) end-credit legibility and pure-black final frame, (5) strict CFR `ffprobe` timestamps and stream integrity, and (6) `48 kHz` stereo EBU R128 loudness (`-14.0 LUFS`, true peak `<= -1.0 dBTP`).

For complete mathematical definitions, tensor matrices, and NVENC presets, see [references/pipeline_invariants.md](references/pipeline_invariants.md).

---

## Repository Structure

```text
.
├── .github/
│   └── workflows/
│       └── ci.yml                           # Syntax, JSON schema, and repository integrity checks
├── .gitignore                               # Python, CUDA weights, secrets, and heavy media exclusions
├── CHANGELOG.md                             # Version release history
├── LICENSE                                  # MIT License
├── README.md                                # Project documentation
├── SKILL.md                                 # AI Agent Skill entrypoint & operational specification
├── requirements.txt                         # Core Python dependencies + CUDA wheel instructions
├── references/
│   └── pipeline_invariants.md               # Linear-light math, 2-stage dissolution & QA formulas
├── scripts/
│   ├── prepare_plates.py                    # Stage 1: Pure 1:1 All-Intra CFR conform + budget guard
│   ├── mix_audio_master.py                  # Stage 2: Two-pass EBU R128 48 kHz stereo audio master
│   ├── render_incursion_gpu.py              # Stage 3: PyTorch CUDA float32 compositor + NVENC encoder
│   └── verify_qa_gates.py                   # Stage 4: Automated 6-Gate QA verifier + contact sheet
└── templates/
    ├── project_config.template.json         # Location-agnostic project, shot lookdev & credit schema
    └── qa_thresholds.json                   # Machine-readable pass/fail bounds for all 6 QA gates
```

---

## Prerequisites & Installation

### System Requirements

- **Python:** `>= 3.10`
- **GPU:** NVIDIA GPU with CUDA driver and NVENC support (`~620 MiB` peak VRAM at 1080p24)
- **FFmpeg & ffprobe:** Available on `PATH`, compiled with `h264_nvenc` (CUDA `nvdec` recommended)
- **yt-dlp (optional):** Only if used externally to acquire licensed or Creative Commons aerial footage

### Python Environment Setup

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# 1. Install PyTorch with CUDA support (match cu124 / cu128 to your NVIDIA driver)
pip install "torch>=2.5.0" --index-url https://download.pytorch.org/whl/cu124

# 2. Install core pipeline dependencies
pip install -r requirements.txt
```

### Hardware Pre-Flight Check

Verify CUDA and FFmpeg `h264_nvenc` availability before rendering:

```bash
python scripts/render_incursion_gpu.py --check-gpu
```

---

## Usage

### 1. As an AI Agent Skill

Copy this repository folder into your agent's skills directory:

- **OMP (Oh-My-Pi):** `<workspace>/.omp/skills/cinematic-mirror-incursion/`
- **Claude Code / Cursor / Codex:** `<workspace>/skills/cinematic-mirror-incursion/` or `~/.claude/skills/cinematic-mirror-incursion/`

The agent reads [SKILL.md](SKILL.md) and [references/pipeline_invariants.md](references/pipeline_invariants.md) and orchestrates all four pipeline scripts automatically for any target city or aerial corridor.

### 2. Direct CLI Execution

Start by copying the location-agnostic configuration template and setting your local clip paths, shot timings, color lookdev, audio stems, and font paths:

```bash
cp templates/project_config.template.json project_config.json
```

**Stage 1 — Conform Raw Plates (Pure 1:1 All-Intra CFR):**

```bash
python scripts/prepare_plates.py \
  --config project_config.json \
  --input-dir assets/raw_clips \
  --output-dir assets/plates_cfr24 \
  --fps 24 \
  --tail-handle-sec 4.0 \
  --crf 10
```

**Stage 2 — Master Broadcast Audio (Two-Pass EBU R128):**

```bash
python scripts/mix_audio_master.py \
  --config project_config.json \
  --backbone assets/audio/backbone.wav \
  --sfx-dir assets/audio/sfx \
  --output renders/master_audio_48k.wav \
  --target-lufs -14.0 \
  --true-peak -1.0 \
  --report-json reports/audio_mix_report.json
```

**Stage 3 — GPU Smoke Test & Full Master Render:**

```bash
# 24-frame CUDA + NVENC smoke test
python scripts/render_incursion_gpu.py --config project_config.json --dry-smoke

# Full master render
python scripts/render_incursion_gpu.py \
  --config project_config.json \
  --assets-dir assets/plates_cfr24 \
  --audio renders/master_audio_48k.wav \
  --credit-line1 "EDITED BY" \
  --credit-line2 "YOUR NAME" \
  --output renders/incursion_master_1080p_cfr24.mp4 \
  --telemetry-json reports/gpu_render_telemetry.json
```

**Stage 4 — Automated 6-Gate QA Verification:**

```bash
python scripts/verify_qa_gates.py \
  --video renders/incursion_master_1080p_cfr24.mp4 \
  --config project_config.json \
  --thresholds templates/qa_thresholds.json \
  --output-json reports/qa_report.json \
  --contact-sheet reports/qa_contact_sheet.png
```

---

## Media & Copyright Notice

This repository contains **only** source code, configuration templates, mathematical references, and agent skill documentation. No video footage, music tracks, sound effects, or third-party font files are distributed in this repository.

Users are solely responsible for ensuring they hold the appropriate rights, licenses, or permissions for any aerial video footage, audio/music recordings, sound effects, and font files processed with this pipeline.

---

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 **Sleepy KOALA**.
