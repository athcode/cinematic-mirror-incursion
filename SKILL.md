---
name: cinematic-mirror-incursion
author: Sleepy KOALA
description: Produce cinematic aerial Mirror Incursion videos (dual-horizon 180-degree inverted sky cityscapes) for any city or location using PyTorch CUDA float32 linear-light compositing, 2-stage luminous atmospheric dissolution, unified overscan camera rig, broadcast EBU R128 audio mastering, and FFmpeg h264_nvenc with 6 automated QA gates.
---

# Cinematic Mirror Incursion Pipeline

Location-agnostic, GPU-accelerated production skill for turning aerial drone or helicopter footage of **any city, coastline, or urban corridor** into a seamless **Mirror Incursion** film—an upright Lower World meeting an inverted 180° Upper World across a luminous atmospheric collision corridor—with zero seams, zero interpolation glitches, unified Show-LUT color continuity, and broadcast-grade audio.

## Aesthetic & Compositional Grammar

- **3-Band Horizontal Grammar (Act II & Finale):**
  - `35%–45%` **Upper World**: inverted (`Flip V`) aerial cityscape/horizon massif underexposed relative to the Lower World (`~ -0.5` to `-0.8 EV` darker) with subtle optical distance softening.
  - `12%–25%` **Atmospheric Collision Corridor**: clean, luminous open-sky separation where the Upper World dissolves organically into local Lower World sky light.
  - `35%–45%` **Lower World**: upright aerial cityscape, shoreline, or corridor anchoring scale and perspective.
- **Subdued Cosmic Dread:** No HUD overlays, no lower-thirds, no glitch transitions, and no synthetic cloud/smoke cutouts. Tension comes from megalophobic scale, unified overcast/storm color science, controlled virtual camera roll/push-in, and disciplined editorial pacing.

---

## Locked Engineering Invariants & Forbidden Anti-Patterns

Every production run **MUST** enforce all 6 empirical engineering invariants. Violating any invariant causes visible compositing breaks, motion shear, or QA gate failures.

### 1. Zero-Glitch Plate Conform & Tail Handle Budget
- **Required:**
  - `vidstab=OFF`, `minterpolate=OFF`.
  - **Pure 1:1 Frame Conform** to strict Constant Frame Rate (CFR) `24 fps` (`30 fps -> 24 fps` at natural `0.80×` slow-motion; `60 fps -> every 2nd frame -> 24 fps`).
  - Every conformed plate MUST carry a minimum **tail handle `>= 4.0 s`** (`>= 96` frames @ `24 fps`) beyond the shot's active `frame_count`.
- **Forbidden Anti-Patterns:**
  - Optical-flow frame interpolation (`minterpolate`), which creates melting rooflines and ghosted water speculars.
  - Post-hoc `vidstab` warping on VFR/B-frame sources or on aerial plates that will be paired vertically.
  - Frame dropping, frame duplication (`MAD < 0.15`), or variable frame rate (VFR) plates.

### 2. Single-Camera Motion Parity & Zero-Overrun Pairing
- **Required:**
  - Pure vertical flip (**`Flip V`** / `vertical_only`, PyTorch `torch.flip(..., dims=[2])`) for the Upper World.
  - Short positive temporal offset (**`<= 1.0 s`**, i.e., `0 <= upper_temporal_offset_frames <= 24` @ `24 fps`; typical `16–20` frames) combined with opposing horizontal spatial shifts (`lower_shift_x_px`, `upper_shift_x_px`) to break mirror symmetry while preserving identical parallax direction.
  - Hard fail-fast assertion before decoding any shot:
    ```text
    upper_temporal_offset_frames >= 0
    len(plate) >= frame_count + upper_temporal_offset_frames
    ```
- **Forbidden Anti-Patterns:**
  - **`Flip H`** (`dims=[2, 3]`) on lateral panning or orbiting shots—it reverses horizontal camera motion in the Upper World and causes nauseating counter-shear.
  - Ping-pong playback, modulo wrap-around, frame clamping, negative temporal offsets, or double-seeking decoders.

### 3. Strict Layer Order & 2-Stage Luminous Atmospheric Dissolution
- **Required:**
  - Strict layer order: **`Upper OVER Lower`**, composited directly onto the clean Lower World open sky.
  - **Stage 1 (Luminous Aerial Pre-Lift):** sample actual local Lower World sky columns `RGB(x)` (quantile `0.70`), smooth horizontally via wide 1D GPU Gaussian blur (`sigma_x ≈ 96 px` @ 1080p), enforce a luminance floor (`scatter_sky_y_min >= 0.16`), then apply vertical ramp desaturation, shadow-floor lift, and aerial sky-scatter mix to the Upper World's lower edge.
  - **Stage 2 (Smooth Cosine Alpha Feather):** multi-octave sinusoidal organic contour (`contour_amp_px ≈ 9–11 px`) + raised-cosine alpha feather (`feather_frac ≈ 0.065–0.070`, `35%` above / `65%` below horizon target).
- **Forbidden Anti-Patterns:**
  - Synthetic cloud/smoke PNG overlays or painted fog sprites.
  - Dark "eclipse" shadow-cloud bars painted beneath the Upper World (destroys atmospheric perspective and creates a muddy stripe).
  - Hard-edged mattes or un-lifted dark building silhouettes protruding into the sky corridor.

### 4. Unified Overscan Virtual Camera Rig
- **Required:**
  - Composite Upper World and Lower World first on a linear-light overscan canvas (e.g., `2304×1296` = `1.20×` for `1920×1080` delivery).
  - Apply **one unified GPU bicubic affine warp** (`F.affine_grid` + `F.grid_sample(mode="bicubic")` in `float32`) **after** the composite merges to execute zoom, roll (or multi-keyframe roll choreography), pan, tilt, and organic drift—guarded by an automatic zero-black-corner safety zoom floor `z_safe`.
- **Forbidden Anti-Patterns:**
  - Separate `warpPerspective` or independent virtual camera transforms on the Upper World vs. Lower World (breaks horizon lock and introduces seam swim).
  - Rolling or drifting a `1920×1080` frame without overscan margin, leaking black corner triangles.

### 5. Single Master Show-LUT Continuity & Shared Film Grain
- **Required:**
  - Lock a **single Master Show-LUT color anchor** across all Incursion shots through the finale (`ΔE76 <= 3.5` vs. Show-LUT anchor; cut-boundary `ΔE76 <= 2.5`), using linear-light exposure, mid-gray pivot contrast, selective green suppression, and selective warm/red-orange facade suppression.
  - Apply **shared deterministic 35mm fine organic film grain** (`grain_35mm_sigma ≈ 0.0038`) **after** filmic tonemapping and **after** end-credit compositing, modulated by `grain_env = max(fade, credit_opacity)` so typography shares the film emulsion and the final frame resolves to pure `#000000`.
- **Forbidden Anti-Patterns:**
  - Divergent per-shot color palettes or a jarring bright-daytime jump on the finale shot.
  - Applying film grain before end-credit typography (leaves sterile digital text floating on grain) or leaving residual noise on the final black frame.

### 6. Mandatory CUDA Float32 + NVENC & Broadcast Audio Master
- **Required:**
  - **100% PyTorch CUDA `float32`** linear-light compositing + **FFmpeg `h264_nvenc`** (`-preset p6 -tune hq -rc vbr -cq 15 -spatial-aq 1 -temporal-aq 1 -rc-lookahead 32 -pix_fmt yuv420p -fps_mode cfr -movflags +faststart`). Fail-fast immediately if CUDA or `h264_nvenc` is unavailable.
  - **Broadcast Audio Master:** `48 kHz` stereo, two-pass EBU R128 loudnorm targeting **`-14.0 LUFS` (±0.2 LU)** and **`<= -1.0 dBTP`**, with a final `0.15 s` cosine taper to exact `0.0` (`tail RMS < -80 dBFS`).
- **Forbidden Anti-Patterns:**
  - Silent fallback to CPU `uint8` compositing or VFR software encoding.
  - Un-normalized audio, clipping above `-1.0 dBTP`, or abrupt audio tails/clicks.

---

## End-to-End Execution Workflow

Start every new city/project by copying `templates/project_config.template.json` to your project config (e.g., `config/project.json`) and referencing `templates/qa_thresholds.json` for automated verification.

### Step 1 — Scouting & Plate Filtering
Select high-resolution (`>= 1080p`, ideally `4K/1440p`) aerial drone or helicopter clips for your target city:
1. **Horizon Band:** Stable horizon line in `y_horizon_orig ∈ [0.25, 0.55]` with a clean, unobstructed open-sky upper band (no overhanging foliage, wires, or watermarked corners).
2. **Continuous Motion:** Zero internal hard cuts, cross-dissolves, or speed ramps (`MAD` continuous, Bhattacharyya histogram diff `<= 0.12`, zero active optical-flow pan reversals).
3. **Duration Budget:** Each raw clip window must provide at least `shot_duration_s + 4.0 s` of clean conformed footage at `24 fps`.

### Step 2 — Conform + Tail Handle (`scripts/prepare_plates.py`)
Conform raw aerial clips into lossless-quality All-Intra CFR `24 fps` plates with `vidstab=OFF`, `minterpolate=OFF`, Pure 1:1 Frame Conform, and `>= 4.0 s` tail handles:

```bash
python scripts/prepare_plates.py \
  --config config/project.json \
  --input-dir assets/raw_footage \
  --output-dir assets/plates_24fps \
  --fps 24 \
  --tail-handle-sec 4.0
```

Use `--dry-run` first to validate source frame rates, calculated frame budgets, and tail-handle sufficiency before writing plates.

### Step 3 — Audio & SFX Master (`scripts/mix_audio_master.py`)
Assemble the `48 kHz` stereo master WAV (musical backbone + Act I ambience + Incursion drop sub-rumble + Finale sub-swell & high-altitude wind + `0.15 s` cosine zero-taper) with two-pass EBU R128 loudnorm:

```bash
python scripts/mix_audio_master.py \
  --config config/project.json \
  --backbone assets/audio/backbone.wav \
  --sfx-dir assets/audio/sfx \
  --output renders/master_audio_48k.wav \
  --report-json reports/audio_master_report.json \
  --target-lufs -14.0 \
  --true-peak -1.0
```

Optional flags: `--duration <sec>` to override timeline duration, `--dry-run` to inspect stem timing and filter plans.

### Step 4 — GPU Master Render (`scripts/render_incursion_gpu.py`)
*(In the workspace root this script is `scripts/render_master_incursion_gpu.py`; inside this skill bundle it is packaged as `scripts/render_incursion_gpu.py`.)*

Run a fast smoke test (`--dry-smoke` or `--frames 0:48`) first, then render the full `1080p` CFR `24 fps` master directly on CUDA `float32` -> `h264_nvenc`:

```bash
python scripts/render_incursion_gpu.py \
  --config config/project.json \
  --assets-dir assets/plates_24fps \
  --audio renders/master_audio_48k.wav \
  --credit-line1 "EDITED BY" \
  --credit-line2 "YOUR_STUDIO" \
  --output renders/incursion_master_1080p.mp4 \
  --telemetry-json reports/gpu_render_telemetry.json
```

Optional flags:
- `--frames START:END`: render a specific global frame slice for lookdev iteration.
- `--dry-smoke`: verify CUDA/NVENC availability and fail-fast plate frame budgets without encoding.
- `--no-nvdec`: decode plates on CPU while keeping 100% CUDA `float32` compositing and `h264_nvenc` encoding (useful if a source codec is unsupported by NVDEC).

### Step 5 — 6 Automated QA Gates (`scripts/verify_qa_gates.py`)
Run the full automated 6-Gate verification suite against `templates/qa_thresholds.json` and generate visual contact sheets for human/vision sign-off:

```bash
python scripts/verify_qa_gates.py \
  --video renders/incursion_master_1080p.mp4 \
  --config config/project.json \
  --thresholds templates/qa_thresholds.json \
  --output-json reports/qa_gates_report.json \
  --contact-sheet reports/qa_contact_sheet.png
```

All 6 gates **MUST** report `PASS` before final delivery:
1. **Gate 1 — Color Unification Audit** (CIELAB `ΔE76` vs. Show-LUT anchor across all Incursion shots through finale).
2. **Gate 2 — Cut-Boundary Continuity & Finale Camera Rig** (`ΔE76` & `ΔL*` across cuts, zero black corner leaks).
3. **Gate 3 — Edge/Corner Artifact & Clean Plate Integrity** (zero peeking borders, zero plate overruns/cuts/duplicates).
4. **Gate 4 — End-Credit & Pure-Black Tail** (crisp hold legibility, clean resolve to `#000000` on final frame).
5. **Gate 5 — GPU Execution & Strict CFR** (`1920×1080`, `yuv420p`, `24/1` CFR, exact frame count, `DECODE_OK`).
6. **Gate 6 — Broadcast Audio Master & Tail Decay** (`-14.0 LUFS`, `<= -1.0 dBTP`, `48 kHz` stereo, `< -80 dBFS` tail).

---

## Skill Structure & Reference Files

```text
skills/cinematic-mirror-incursion/
├── SKILL.md                                 # This workflow & invariant specification
├── references/
│   └── pipeline_invariants.md               # Deep math, CUDA pipeline, NVENC preset & QA formulas
├── templates/
│   ├── project_config.template.json         # Location-agnostic project & shot lookdev template
│   └── qa_thresholds.json                   # Machine-readable thresholds for all 6 QA gates
└── scripts/                                 # Core decoupled pipeline scripts
    ├── prepare_plates.py                    # Step 2: 1:1 CFR conform + tail handle guard
    ├── mix_audio_master.py                  # Step 3: 48 kHz EBU R128 master audio mix
    ├── render_incursion_gpu.py              # Step 4: PyTorch CUDA float32 + NVENC compositor
    └── verify_qa_gates.py                   # Step 5: Automated 6-Gate QA verifier
```

For exact equations, tensor normalization matrices, 2-stage dissolution formulas, end-credit compositor math, NVDEC/NVENC parameters, and QA gate definitions, read [references/pipeline_invariants.md](references/pipeline_invariants.md).

---

## Credits

- **Created & Directed by:** **Sleepy KOALA**
- **Skill & Pipeline Engineering:** **Sleepy KOALA** — *Cinematic Mirror Incursion* GPU compositing workflow, 2-stage luminous dissolution architecture, and 6-Gate automated QA specification.
