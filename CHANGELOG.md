# Changelog

All notable changes to the **Cinematic Mirror Incursion** skill and GPU video production pipeline will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-25

### Added
- **Agent Skill Specification (`SKILL.md` & `references/pipeline_invariants.md`):** Complete location-agnostic operational workflow, 6 locked engineering invariants, IEC 61966-2-1 linear-light math, 2-stage luminous aerial dissolution formulas, and NVENC/QA specifications.
- **Pure 1:1 CFR Plate Conform (`scripts/prepare_plates.py`):** All-Intra constant frame rate conformer (`vidstab=OFF`, `minterpolate=OFF`) with strict tail-handle budget assertions (`>= 4.0 s`) and `plates_manifest.json` output.
- **Broadcast Audio Master (`scripts/mix_audio_master.py`):** Two-pass FFmpeg EBU R128 loudness normalization (`-14.0 LUFS`, `<= -1.0 dBTP`), configurable Butterworth-filtered SFX layering, and `0.15 s` cosine-to-zero tail taper (`48 kHz` stereo 24-bit PCM WAV).
- **PyTorch CUDA `float32` Compositor (`scripts/render_incursion_gpu.py`):** Single-pipe NVDEC `deque` ring-buffer decoder, linear-light color science, vertical-only `Flip V` Upper World with optical AA, 2-stage atmospheric dissolution, unified overscan virtual camera rig, shared halation/vignette/35mm grain finishing, optional typographic end-credit compositor, and `h264_nvenc` + AAC muxing with `--check-gpu` pre-flight.
- **Automated 6-Gate QA Verifier (`scripts/verify_qa_gates.py`):** Machine-verifies CIELAB `ΔE76` color unification, cut-boundary continuity, corner/edge cleanliness, end-credit & pure-black tail convergence, strict CFR `ffprobe` timestamps, and EBU R128 audio loudness, with contact sheet export.
- **Templates & Open-Source Packaging:** Location-agnostic `templates/project_config.template.json` (`v7.0.0`), `templates/qa_thresholds.json`, MIT `LICENSE`, `.gitignore`, `requirements.txt`, `README.md`, and GitHub Actions CI workflow (`.github/workflows/ci.yml`).
