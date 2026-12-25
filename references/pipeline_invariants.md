# Pipeline Invariants & Mathematical Reference

Deep technical specification for the **Cinematic Mirror Incursion** GPU video pipeline (`PyTorch CUDA float32` + `FFmpeg NVDEC/NVENC`). All formulas, coordinate transforms, presets, and QA thresholds below are location-agnostic and apply to any city or aerial corridor.

---

## 1. CUDA Float32 Tensor Pipeline & Linear-Light Color Science

### 1.1 Pinned Upload & Exact `sRGB -> Linear` LUT
Every decoded `rgb24` (`uint8`) frame of shape `(H, W, 3)` is copied into a reusable CPU pinned-memory staging buffer (`pin_memory=True`), transferred asynchronously (`non_blocking=True`) to CUDA, and linearized via a precomputed 256-entry `float32` IEC 61966-2-1 lookup table:

$$
u = \frac{k}{255}, \quad k \in \{0, \dots, 255\}
$$

$$
\text{LUT}[k] = \begin{cases}
\dfrac{u}{12.92}, & u \le 0.04045 \\[8pt]
\left(\dfrac{u + 0.055}{1.055}\right)^{2.4}, & u > 0.04045
\end{cases}
$$

The resulting tensor is permuted to NCHW `(1, 3, H, W)` in linear `float32` for all subsequent warps, grading, dissolution, and finishing operations.

### 1.2 Linear Grading Chain (`_grade_linear_gpu`)
Applied independently to the Lower World and Upper World using shot-specific Show-LUT parameters:

1. **Exposure Gain (with optional intro micro-exposure ramp):**
   For the first $D_{\text{intro}}$ local frames of a shot, an optional cosine ramp softens luminance transitions across cuts:
   $$
   \Delta\text{EV}_{\text{intro}}(n) = \begin{cases}
   \text{EV}_{\text{offset}} \cdot \frac{1}{2}\left(1 + \cos\left(\pi \frac{n}{D_{\text{intro}}}\right)\right), & n < D_{\text{intro}} \\
   0, & \text{otherwise}
   \end{cases}
   $$
   $$
   C_1 = C \cdot 2^{\text{EV} + \Delta\text{EV}_{\text{intro}}(n)}
   $$

2. **Mid-Gray Pivot Contrast ($\text{pivot} = 0.18$ linear):**
   $$
   C_2 = 0.18 \cdot \left(\frac{\max(C_1, 10^{-6})}{0.18}\right)^{\gamma_c}
   $$

3. **Rec.709 Luminance Saturation & Linear Show-LUT Tint ($T_{\text{lin}} = [t_R, t_G, t_B]$):**
   $$
   Y = 0.2126 R + 0.7152 G + 0.0722 B
   $$
   $$
   C_3 = \max\big((Y + s \cdot (C_2 - Y)) \odot T_{\text{lin}},\; 0\big)
   $$
   Typical unified overcast storm cyan-teal Show-LUT tints:
   - Lower World `lower_tint_lin`: `[0.78–0.84, 1.01–1.03, 0.98–1.00]`, `lower_ev ∈ [-1.35, -1.20]`, `lower_sat ∈ [0.60, 0.66]`, `lower_contrast ∈ [1.06, 1.07]`.
   - Upper World `upper_tint_lin`: `[0.72–0.77, 1.00–1.02, 0.96–0.98]`, `upper_ev ∈ [-2.15, -1.78]`, `upper_sat ∈ [0.42, 0.46]`, `upper_contrast ∈ [1.04, 1.05]`.

4. **Selective Green Suppression ($\beta_g$, tames tropical/suburban foliage neon-green cast):**
   $$
   g_{\text{ex}} = \max(0,\; G - \max(R, B)), \qquad m_g = \text{clamp}\left(\frac{g_{\text{ex}}}{G + 10^{-4}},\; 0,\; 1\right)
   $$
   $$
   G' = G \cdot (1 - \beta_g m_g), \qquad B' = B + 0.18\,\beta_g\,m_g\,g_{\text{ex}}
   $$

5. **Selective Red-Orange / Warm Facade Suppression ($\beta_{\text{ro}}$, neutralizes terracotta roofs & warm signage):**
   $$
   r_{\text{ex}} = \max(0,\; R - \max(G, B)), \qquad yo_{\text{raw}} = \max(0,\; \min(R, G) - B)
   $$
   $$
   r_{\text{dom}} = \text{clamp}\left(\frac{R - 0.70\,G}{R + 10^{-4}},\; 0,\; 1\right), \qquad w_{\text{ex}} = r_{\text{ex}} + 0.65\,yo_{\text{raw}}\,r_{\text{dom}}
   $$
   $$
   m_0 = \text{clamp}\left(\frac{w_{\text{ex}}}{R + 10^{-4}},\; 0,\; 1\right), \qquad m_{\text{warm}} = m_0^2 (3 - 2 m_0)
   $$
   $$
   C_{\text{cool}} = [0.96\,Y,\; 1.01\,Y,\; 1.04\,Y], \qquad C_4 = (1 - \beta_{\text{ro}} m_{\text{warm}}) C + (\beta_{\text{ro}} m_{\text{warm}}) C_{\text{cool}}
   $$

6. **Exponential Shadow-Floor Lift ($F_{\text{lin}} = [f_R, f_G, f_B]$, prevents crushed pure-black shadows before fade):**
   $$
   C_5 = \max\Big(C_4 + F_{\text{lin}} \cdot \exp\Big(-\frac{\max(C_4, 0)}{0.015}\Big),\; 0\Big)
   $$
   Typical `shadow_floor_lin`: `[0.0032, 0.0042, 0.0052]`.

### 1.3 Unified Sky Corridor Tint & Optional Dusk Glow
Applied to the Lower World before Upper World compositing along a Gaussian vertical band centered at $y_c = \frac{1}{2}(y_{\text{upper}} + y_{\text{lower}})$:

$$
w_{\text{corr}}(y_{\text{norm}}) = \exp\left(-\left(\frac{y_{\text{norm}} - y_c}{0.068}\right)^2\right)
$$

$$
L \leftarrow (1 - m_{\text{corr}} w_{\text{corr}}) L + (m_{\text{corr}} w_{\text{corr}}) C_{\text{corr}} + (g_{\text{climax}} w_{\text{corr}}) C_{\text{climax}}
$$

### 1.4 Shared Finishing, Filmic Tonemap & `Linear -> sRGB`
Executed on the `1920×1080` post-camera-rig linear frame:

1. **Quarter-Resolution Optical Halation:**
   - Threshold highlights: $H_m = \max(C - \tau_{\text{hal}}, 0)$ ($\tau_{\text{hal}} = 0.72$).
   - Area-downsample to `(H/4, W/4)`, apply separable 2D GPU Gaussian blur with $\sigma_q = \sigma_{\text{hal}} / 4$ ($\sigma_{\text{hal}} = 10.0\,\text{px}$), bilinearly upsample to `(H, W)`, and add $s_{\text{hal}} \cdot T_{\text{hal}} \odot H_{\text{blur}}$ ($s_{\text{hal}} \approx 0.050$).
2. **Optical Radial Vignette:**
   - Normalized radius $r^2 = x_n^2 + y_n^2$ where $x_n, y_n \in [-1, 1]$:
     $$
     V(x, y) = 1 - s_{\text{vig}} \cdot \text{clamp}(r^2 - r_{\text{in}}^2,\; 0,\; 1.75)
     $$
     with $s_{\text{vig}} = 0.08$, $r_{\text{in}}^2 = 0.25$.
3. **Shot Fade-to-Black Multiplier ($f \in [0, 1]$):**
   - Raised cosine over $[f_{\text{start}}, f_{\text{end}}]$: $f = \frac{1}{2}(1 + \cos(\pi t))$.
4. **Filmic Shoulder Tonemap + Exact `Linear -> sRGB` OETF:**
   $$
   M(x) = \frac{x(1 + 0.14\,x)}{1 + 1.14\,x}, \quad x = \max(C, 0)
   $$
   $$
   \text{sRGB}(M) = \begin{cases}
   12.92\,M, & M \le 0.0031308 \\
   1.055\,M^{1/2.4} - 0.055, & M > 0.0031308
   \end{cases}
   $$

---

## 2. 2-Stage Soft Atmospheric Dissolution (`Upper OVER Lower`)

Before dissolution, the Upper World is vertically flipped (`torch.flip(upper_lin, dims=[2])`, **never** horizontal flip), softened with a separable 2D GPU Gaussian Optical Distance AA kernel (`upper_aa_sigma ≈ 0.58–0.62 px`), affinely scaled/shifted with **1:1 scale parity** (`scale_parity_mode=true`, `upper_scale_ratio=1.00`), and linearly graded into `upper_graded`.

### 2.1 Stage 1 — Luminous Aerial Pre-Lift
The Upper World's lower edge must dissolve into the **actual local sky color** of the Lower World directly below it—never into black or a hardcoded constant.

1. **Local Sky Strip Sampling:**
   Slice the clean Lower World sky band `lower_pre_eclipse[:, :, r0:r1, :]` where:
   $$
   r_0 = \text{clamp}(\text{round}(y_t + 0.010\,H_{\text{ov}}),\; 0,\; H_{\text{ov}} - 4), \qquad r_1 = \text{clamp}(\text{round}(y_{\text{lower}} H_{\text{ov}} - 0.015\,H_{\text{ov}}),\; r_0 + 2,\; H_{\text{ov}})
   $$
   Compute the per-column quantile $q = 0.70$ across rows to reject isolated cloud dips or mast tips, producing a `(1, 3, 1, W_ov)` strip.

2. **Wide Horizontal 1D Gaussian Blur:**
   Smooth horizontally with $\sigma_x = \sigma_{\text{sky},x} \cdot \frac{W_{\text{ov}}}{W}$ (default $\sigma_{\text{sky},x} = 96.0\,\text{px}$ @ 1080p) using replicate padding to yield $C_{\text{sky}}(x)$.

3. **Sky Luminance Floor Guard:**
   Guarantee the aerial dissolution target never drops into muddy dark tones:
   $$
   Y_{\text{sky}}(x) = 0.2126 R_{\text{sky}} + 0.7152 G_{\text{sky}} + 0.0722 B_{\text{sky}}
   $$
   $$
   S_{\text{sky}}(x) = C_{\text{sky}}(x) \cdot \max\!\left(1.0,\; \frac{Y_{\min}}{\max(Y_{\text{sky}}(x), 10^{-4})}\right), \quad Y_{\min} \in [0.16, 0.18]
   $$

4. **Vertical Pre-Lift Weight Ramp:**
   Over the dissolution band $[y_{\text{pre0}}, y_{\text{pre1}}]$ where $y_{\text{pre0}} = y_t - 0.065 H_{\text{ov}}$ and $y_{\text{pre1}} = y_t + 0.035 H_{\text{ov}}$:
   $$
   v_{\text{pre}}(y) = \text{clamp}\!\left(\frac{y - y_{\text{pre0}}}{\max(y_{\text{pre1}} - y_{\text{pre0}}, 1.0)},\; 0,\; 1\right), \qquad w_{\text{pre}}(y) = v_{\text{pre}}(y)^{\gamma_{\text{pre}}}, \quad \gamma_{\text{pre}} = 1.6
   $$

5. **Desaturation, Shadow-Floor Lift & Sky-Scatter Mix:**
   - **Desaturation** ($k_{\text{desat}} \approx 0.65$):
     $$
     U_{\text{desat}} = Y_U + (1 - k_{\text{desat}} w_{\text{pre}}) \cdot (U_{\text{graded}} - Y_U)
     $$
   - **Shadow-Floor Lift** ($r_{\text{floor}} \approx 0.78$):
     $$
     U_{\text{lifted}} = \max\!\big(U_{\text{desat}},\; (w_{\text{pre}} \cdot r_{\text{floor}}) \cdot S_{\text{sky}}(x)\big)
     $$
   - **Luminous Aerial Scatter Mix** ($m_{\max} \approx 0.72$, $\lambda_{\text{boost}} \approx 1.04\text{–}1.06$):
     $$
     m_w = \text{clamp}(w_{\text{pre}} \cdot m_{\max},\; 0,\; 0.95)
     $$
     $$
     U_{\text{diss}} = (1 - m_w)\,U_{\text{lifted}} + m_w\,(\lambda_{\text{boost}} S_{\text{sky}}(x))
     $$

### 2.2 Stage 2 — Multi-Octave Organic Smooth Cosine Alpha Feather
1. **3-Octave Organic Horizon Contour ($\Delta y(x, t)$):**
   Modulate the horizon seam horizontally (with optional slow phase drift $\omega = \text{contour\_drift\_rad\_s}$):
   $$
   \Delta y(x_n, t) = A_{\text{ov}} \Big[
     0.55 \sin(2\pi \cdot 1.0\,x_n + \phi_0 + \omega t)
   + 0.30 \sin(2\pi \cdot 2.3\,x_n + \phi_1 - 0.6\omega t)
   + 0.15 \sin(2\pi \cdot 4.7\,x_n + \phi_2 + 0.4\omega t)
   \Big]
   $$
   where $x_n = x / W_{\text{ov}} \in [0, 1)$ and $A_{\text{ov}} = \text{contour\_amp\_px} \cdot (H_{\text{ov}} / H)$ (typical `9.0–11.0 px` @ 1080p).

2. **Raised-Cosine Alpha Ramp:**
   Let $F_{\text{px}} = \max(\text{feather\_frac} \cdot H_{\text{ov}}, 1.0)$ (`feather_frac ≈ 0.065–0.070`), $r_{\text{above}} = 0.35$, $r_{\text{below}} = 0.65$, and $y_{\text{eff}}(x, t) = y_t + \Delta y(x, t)$:
   $$
   y_{a0} = y_{\text{eff}} - r_{\text{above}} F_{\text{px}}, \qquad u_\alpha = \text{clamp}\!\left(\frac{y - y_{a0}}{F_{\text{px}}},\; 0,\; 1\right)
   $$
   $$
   \alpha(x, y, t) = \frac{1}{2}\big(1 + \cos(\pi\,u_\alpha)\big)
   $$

3. **Strict `Upper OVER Lower` Composite** on rows $y \in [0, y_{\text{cut}})$ where $y_{\text{cut}} = \min(H_{\text{ov}}, \lceil y_t + |A_{\text{ov}}| + r_{\text{below}} F_{\text{px}} + 4 \rceil)$:
   $$
   C_{\text{work}}[:, :, :y_{\text{cut}}, :] = \alpha \cdot U_{\text{diss}} + (1 - \alpha) \cdot L_{\text{lin}}[:, :, :y_{\text{cut}}, :]
   $$

---

## 3. Unified Overscan Virtual Camera Rig

Compositing runs on an overscan working canvas (`W_ov × H_ov = 2304 × 1296` for `1920 × 1080` delivery), then a **single** unified affine warp projects the merged world to `1920 × 1080`.

### 3.1 OpenCV-to-PyTorch Affine Conversion (`_cv2_affine_to_torch_theta`)
Given a forward OpenCV $2 \times 3$ affine matrix $M$ extended to homogeneous $M_3 \in \mathbb{R}^{3\times 3}$, the normalized inverse sampling matrix $\Theta \in \mathbb{R}^{2\times 3}$ for `F.affine_grid(..., align_corners=False)` + `F.grid_sample(..., mode="bicubic", padding_mode="border", align_corners=False)` is:

$$
S_{\text{out}} = \begin{bmatrix}
\frac{W_{\text{out}}}{2} & 0 & \frac{W_{\text{out}} - 1}{2} \\
0 & \frac{H_{\text{out}}}{2} & \frac{H_{\text{out}} - 1}{2} \\
0 & 0 & 1
\end{bmatrix}, \qquad
N_{\text{in}} = \begin{bmatrix}
\frac{2}{W_{\text{in}}} & 0 & \frac{1}{W_{\text{in}}} - 1 \\
0 & \frac{2}{H_{\text{in}}} & \frac{1}{H_{\text{in}}} - 1 \\
0 & 0 & 1
\end{bmatrix}
$$

$$
\Theta_{3\times 3} = N_{\text{in}} \cdot M_3^{-1} \cdot S_{\text{out}}, \qquad \Theta = \Theta_{3\times 3}[0:2, :]
$$

Output tensors are clamped `>= 0.0` immediately after bicubic sampling to eliminate negative ringing overshoot in linear light.

### 3.2 Motion Choreography, Roll Keyframes & Drift Decay
- **Easing Curves** over normalized shot progress $p \in [0, 1]$:
  - `linear`: $e = p$
  - `cosine`: $e = \frac{1}{2}(1 - \cos(\pi p))$
  - `cubic`: $e = 4p^3$ for $p < 0.5$, else $1 - \frac{1}{2}(-2p + 2)^3$
- **Multi-Keyframe Roll Choreography (`roll_keyframes`):**
  Piecewise raised-cosine interpolation between `(t_local_s, deg)` keyframes (enabling smooth banking, counter-banking, and level settle to `0.0°` before end credits).
- **Dual-Frequency Organic Drift with Cosine Decay:**
  $$
  d_x(t) = A_{\text{drift}}(t) \sin(2\pi f_d t), \qquad d_y(t) = 0.65\,A_{\text{drift}}(t) \cos(2\pi \cdot 0.79 f_d t)
  $$
  When `drift_fade_start_s` and `drift_fade_end_s` are configured, $A_{\text{drift}}(t)$ tapers smoothly via $\frac{1}{2}(1 + \cos(\pi u_{\text{df}}))$ to exact `0.0 px` so the camera locks rock-steady during end-credit resolve.

### 3.3 Zero-Black-Corner Safety Zoom Floor
For total translation $(d_x, d_y)$ and roll angle $\theta$, the minimum zoom required so no output corner ever samples outside the overscan canvas (with an `8 px` safety margin) is:

$$
z_{\text{req},w} = \frac{W|\cos\theta| + H|\sin\theta|}{\max(W_{\text{ov}} - 2|d_x| - 8,\; 1)}, \qquad
z_{\text{req},h} = \frac{W|\sin\theta| + H|\cos\theta|}{\max(H_{\text{ov}} - 2|d_y| - 8,\; 1)}
$$

$$
z_{\text{safe}} = \max(z,\; z_{\text{req},w},\; z_{\text{req},h})
$$

---

## 4. Float32 GPU End-Credit Renderer

Positioned in the pipeline **after** filmic tonemap + `Linear -> sRGB` and **before** shared 35mm fine grain:

1. **2× Supersampled Rasterization:**
   - Render Line 1 and Line 2 alpha masks at `2W × 2H` (`3840×2160`) with explicit per-glyph letter tracking (`tracking_em * font_size_px * 2`), then area-downsample (`F.interpolate(..., mode="area")`) to `(1, 1, H, W)` on CUDA `float32`.
   - Precompute a normalized radial atmospheric backing shadow mask by 2D Gaussian-blurring $\max(M_1, M_2)$ with `backing_shadow_sigma_px` (default `52.0 px`) and normalizing by its maximum.

2. **Cubic Ease-Out Optical Reveal (`fade_in_start_s .. fade_in_end_s`):**
   $$
   e_{\text{in}} = 1 - (1 - u_{\text{in}})^3
   $$
   - Opacity: $\text{op}_{\text{in}} = e_{\text{in}}$
   - Optical blur resolve: $\sigma_{\text{blur}} = \sigma_{\text{start}} (1 - e_{\text{in}})$ (default `5.0 px -> 0.0 px`)
   - Subtle scale settle: $s = s_{\text{start}} + (1 - s_{\text{start}}) e_{\text{in}}$ (default `0.975 -> 1.0`, applied via GPU bicubic `F.grid_sample` anchored at `(center_x_frac, center_y_frac)`).

3. **Compositing Stack (in `srgb_01`):**
   - **Backing Shadow:** $I \leftarrow I \cdot (1 - \text{op}_{\text{sh}} \cdot \text{op}_{\text{cr}} \cdot M_{\text{sh}})$ (`op_sh = 0.38`)
   - **Ice-Cyan Halation:** $I \leftarrow I + (k_{\text{hal}} \cdot \text{op}_{\text{cr}}) \cdot C_{\text{hal}} \odot G_{\sigma_{\text{hal}}}(M_2)$ (`sigma = 12.0 px`, `k_hal = 0.18`)
   - **Typography Over:** standard alpha-over for Line 1 (`opacity = 0.85`) and Line 2 (`opacity = 1.00`), clamped to `[0, 1]`.

4. **Shared 35mm Fine Grain & Pure `#000000` Final Frame:**
   - Credit fade-out runs via raised cosine over `[fade_out_start_s, min(fade_out_end_s, total_frames - 1)]`, hitting `credit_opacity = 0.0` on the final frame.
   - Deterministic half-resolution Gaussian grain (bilinearly upsampled, midtone-weighted $w_Y = 0.4 + 2.4\,Y(1 - Y)$) uses:
     $$
     \sigma_{\text{eff}} = \sigma_{\text{35mm}} \cdot \max(f_{\text{fade}},\; \text{op}_{\text{credit}})
     $$
   - On the final frame (`global_frame_idx == total_frames - 1`), both $f_{\text{fade}} = 0$ and $\text{op}_{\text{credit}} = 0 \implies \sigma_{\text{eff}} = 0$, guaranteeing a pure `#000000` black tail.

---

## 5. NVDEC Ring-Buffer Decoding & FFmpeg `h264_nvenc` Preset

### 5.1 Single-Pipe Sequential NVDEC Ring Buffer
Each shot plate is decoded via **one** sequential FFmpeg pipe (`ffmpeg -hwaccel cuda -i <plate> -f rawvideo -pix_fmt rgb24 -`) using a `collections.deque(maxlen=upper_offset + 1)` ring buffer:
- Pre-fill `upper_offset` frames (`0 .. upper_offset - 1`).
- For each `local_idx` in `0 .. local_end`, read one new frame (`local_idx + upper_offset`), append to `deque`, and yield `(local_idx, ring[0], ring[-1])`.
- **Properties:** zero seeking, zero duplicate decoding, zero modulo/clamping, and fail-fast `RuntimeError` on any unexpected EOF.

### 5.2 Locked `h264_nvenc` Encoding Preset
Composited `rgb24` frames stream directly via `pipe:0` into FFmpeg:

```text
-c:v h264_nvenc
-preset p6
-tune hq
-rc vbr
-cq 15
-b:v 0
-maxrate 35M
-bufsize 70M
-spatial-aq 1
-temporal-aq 1
-rc-lookahead 32
-pix_fmt yuv420p
-fps_mode cfr
-r 24
-movflags +faststart
```

Audio muxing (from the locked `48 kHz` stereo 24-bit WAV master):
```text
-c:a aac -b:a 256k -ar 48000 -ac 2 -shortest
```

*Empirical Reference Benchmark (57.0 s / 1368 frames @ 1080p24 on an RTX 5060, PyTorch CUDA 12.8): `61.13 s` wall-clock (`22.38 fps`), `616.34 MiB` peak allocated VRAM, `21.30 Mbps` video bitrate, strict `24/1` CFR.*

---

## 6. Complete 6 Automated QA Gates — Thresholds & Formulas

All 6 gates are machine-verified by `scripts/verify_qa_gates.py` against `templates/qa_thresholds.json`:

| Gate | Name | Measurement Formula | Pass Threshold |
| :--- | :--- | :--- | :--- |
| **Gate 1** | **Color Unification Audit** | Sample 5 evenly spaced frames per shot (excluding fade-to-black tail). Convert BGR -> OpenCV `Lab` and rescale to standard CIELAB: $L^* = L_{\text{cv}} \cdot \frac{100}{255}$, $a^* = a_{\text{cv}} - 128$, $b^* = b_{\text{cv}} - 128$. Compute anchor $(\bar{L}^*, \bar{a}^*, \bar{b}^*)$ across core Act II shots and evaluate $\Delta E_{76} = \sqrt{(\Delta L^*)^2 + (\Delta a^*)^2 + (\Delta b^*)^2}$. | All Act II & finale Incursion shots: $\Delta E_{76} \le 3.5$ vs. Show-LUT anchor. |
| **Gate 2** | **Cut-Boundary Continuity & Finale Camera Rig** | Measure CIELAB $\Delta E_{76}$ and $|\Delta L^*|$ between last frame of preceding shot and first frame of following shot (especially into finale). Scan `border_px = 4` frame perimeter and `16×16` corners across non-fade frames for black warp triangles. | Cut boundary: $\Delta E_{76} \le 2.5$, $|\Delta L^*| \le 2.0$. Zero black corner triangles (`corner_leak_area == 0`). |
| **Gate 3** | **Edge Artifact & Clean Plate Integrity** | Verify plate budget `nb_frames >= frame_count + upper_offset` and `upper_offset >= 0`. Check plates for internal cuts (`MAD > max(12.0, med + 3.5*std)` or Bhattacharyya hist diff `> 0.12`), duplicate frames (`MAD < 0.15`), and active Farneback optical-flow pan reversals. Inspect 2.5× corner/edge crops on wide-shift shots. | `0` plate overruns, `0` internal cuts, `0` duplicate frames, `0` active pan reversals, `0` peeking border/edge pixels (`zero_px == 0`). |
| **Gate 4** | **End-Credit & Pure-Black Tail** | Evaluate credit-hold frame (midpoint of black hold before credit fade-out) for center peak luminance and border darkness; evaluate final frame (`total_frames - 1`) for pure-black convergence. | Credit hold: `center_max_rgb >= 200`, `border_max_rgb <= 5`. Final frame: `mean_rgb <= 0.1`, `max_rgb <= 4` (YUV420p residual tolerance), `border_max_rgb <= 2`. |
| **Gate 5** | **GPU Telemetry & Strict CFR** | `ffprobe` stream metadata + per-frame `best_effort_timestamp_time` delta scan + full-stream `ffmpeg -v error -i <mp4> -f null -` decode check. | `1920×1080`, `yuv420p`, `r_frame_rate == avg_frame_rate == 24/1`, `nb_frames == expected_frames`, `min_dt, max_dt ∈ [0.0410, 0.0422]` s, `DECODE_OK` (exit `0`), telemetry confirms CUDA + `h264_nvenc`. |
| **Gate 6** | **Broadcast Audio Master & Tail Decay** | `ffprobe` audio stream + FFmpeg `loudnorm` / `ebur128` measurement on both master WAV and muxed MP4 + RMS/peak scan of final `0.10 s` tail. | `48000 Hz` stereo, exact duration match, integrated loudness `-14.0 ± 0.3 LUFS`, true peak `<= -1.0 dBTP`, final `0.10 s` tail RMS `< -80.0 dBFS`, final sample `0.0`. |

---

*Credits: Created by **Sleepy KOALA**.*
