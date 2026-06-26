# Line Gap Detection via 1-D Intensity Projection

## Problem

Measuring the physical spacing between parallel lines under a Dino-Lite microscope.
Typical targets: PCB traces, ruled gratings, fibre arrays, micro-scratches.

## Why Not Edge Detection + Hough?

Canny + HoughLinesP is the standard approach but has several failure modes for this task:

- **MJPEG compression noise.** Even on a perfectly stationary scene, the camera re-encodes every frame and DCT block artifacts produce spurious short edges that Hough picks up.
- **Discrete angle histogram instability.** If a line's true angle sits on a 1° bin boundary, the dominant direction flips between frames, changing which segments survive the ±tolerance filter entirely.
- **Segment-level offset noise.** Short spurious segments near a real line skew the averaged perpendicular offset, shifting the reported spacing.

The result is measurable jitter on a static target. Temporal median smoothing reduces it but cannot eliminate the root cause.

## 1-D Projection Method

For high-contrast targets (bright stripes on dark background, or vice versa) there is a much simpler and more stable approach: collapse the 2-D image into a 1-D intensity profile perpendicular to the lines, then find features directly in that profile.

### Step 1 — Blur

```
blurred = GaussianBlur(gray, kernel=(9,9))
```

A larger kernel (9×9 vs the typical 5×5) is used to average out MJPEG block artifacts before any analysis. The lines of interest are much wider than the 8×8 DCT blocks, so this does not degrade the signal.

### Step 2 — Find the dominant line angle

Compute Sobel gradients and build a 1° histogram weighted by gradient magnitude:

```
angle_deg = argmax over θ of  Σ |∇I(x,y)| · δ(edge_dir(x,y) − θ)
```

where `edge_dir = atan2(Gy, Gx) + 90°` (gradient direction is the edge normal; adding 90° gives the line direction).

Because the histogram is weighted by gradient magnitude, long bright edges dominate over short noise edges — a property Hough lacks.

Result: a single angle in (−90°, 90°] with no iterative fitting.

### Step 3 — Rotate so lines are horizontal

```
rotated = warpAffine(gray, rotation_matrix(angle_deg), border=REPLICATE)
```

Rotating around the frame centre with `BORDER_REPLICATE` avoids introducing black borders that would corrupt the profile.

### Step 4 — 1-D intensity profile

```
profile[r] = mean(rotated[r, :])   for each row r
```

Each row is now parallel to the lines, so averaging across columns suppresses pixel-level noise while preserving the across-line intensity structure. The result is a 1-D signal of length = frame height.

### Step 5 — Threshold and segment

```
binary[r] = 1 if profile[r] ≥ threshold else 0
```

Contiguous runs of 1s are **lines**; contiguous runs of 0s are **gaps**. Runs shorter than `min_width` pixels are discarded as noise.

The threshold is a simple scalar (user-adjustable via trackbar, default 128). No adaptive thresholding is needed because the 1-D profile is already very smooth.

### Step 6 — Convert to physical units

Each feature width in display pixels is converted to µm using the FOVx calibration:

```
width_µm = width_px × um_per_pixel
         = width_px × (FOVx(mag) / NATIVE_SENSOR_WIDTH) × (capture_w / display_w)
```

### Step 7 — Temporal median smoothing

Detected widths are stored in a rolling window of `SMOOTHING_FRAMES` (default 10) frames. Before displaying, the median is taken across frames that agree on the number of features. The median is used rather than the mean to reject occasional outlier frames where a noise feature is spuriously added or removed.

## Visualisation

Edge positions are converted back to lines in the original (non-rotated) frame. A row `r` in the rotated frame corresponds to the original-frame line:

```
point on line:  (cx − (r−cy)·sin θ,  cy + (r−cy)·cos θ)
line direction: (cos θ,  sin θ)
```

where `(cx, cy)` is the frame centre and `θ = angle_deg` in radians.

Features that touch the frame boundary (start at row 0 or end at the last row) are discarded — these are always the background extending off-screen, not objects of interest. Only fully-bounded interior features are displayed. Green lines mark bright features ("line"); orange lines mark dark features ("gap").

## Parameters

| Parameter   | Default | Effect |
|-------------|---------|--------|
| `Threshold` | 128     | Intensity split between line and gap. Increase if lines are dim; decrease if background is bright. |
| `Min Width` | 15 px   | Minimum feature width. Increase to suppress narrow noise features at image edges (rotation artefacts). |
| `Magnify x` | 50×     | Must match the physical magnification on the scope body for accurate µm values. |

## Limitations

- Assumes **one dominant orientation** per frame. Multiple crossing line families are not handled.
- Works best when lines span most of the frame width (so the row-mean is representative). Very short line segments may not produce a clear profile transition.
- The `BORDER_REPLICATE` padding after rotation introduces a constant-intensity region at the corners; ensure `min_width` is large enough to discard these artefacts (they appear as narrow bright or dark runs at the very top/bottom of the profile).
