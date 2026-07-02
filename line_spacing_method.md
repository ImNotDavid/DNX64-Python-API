# Blade Gap Detection via 1-D Intensity Projection

## Problem

Measuring the physical width of the bright gap between two blades under a
Dino-Lite microscope, as the gap is varied by a serial-controlled device.

## Why Not Edge Detection + Hough?

Canny + HoughLinesP is the standard approach but has several failure modes:

- **MJPEG compression noise.** The camera re-encodes every frame; DCT block
  artifacts produce spurious short edges that Hough picks up.
- **Discrete angle histogram instability.** If a line's true angle sits on a
  1° bin boundary, the dominant direction flips between frames.
- **Segment-level offset noise.** Short spurious segments near a real edge
  skew the averaged perpendicular offset.

The 1-D projection method is simpler, more stable, and requires no parameter
tuning beyond a single intensity threshold.

## Detection Algorithm

```mermaid
flowchart TD
    A[Raw BGR frame from camera] --> B[Convert to grayscale]
    B --> C[Gaussian blur 9×9\nsuppresses MJPEG DCT artifacts]
    C --> D[Sobel gradients Gx Gy]
    D --> E[Gradient magnitude map]
    E --> F[Keep top 10% strongest pixels\nfocuses on blade edges\nnot surface texture]
    F --> G[1° angle histogram\nweighted by magnitude]
    G --> H[Peak angle θ\ndominant blade-edge direction]
    H --> I[Rotate frame by θ\nso blade edges are horizontal\nBORDER_REPLICATE padding]
    I --> J[Per-row mean intensity\n1-D profile of length = frame height]
    J --> K{profile row ≥ threshold?}
    K -->|yes| L[Bright run = gap candidate]
    K -->|no| M[Dark run — discard]
    L --> N{Width ≥ Min Width?}
    N -->|no| O[Discard as noise]
    N -->|yes| P[Valid gap feature]
    P --> Q[Convert row boundaries → lines\nin original frame coordinates]
    Q --> R[width_µm = width_px × FOVx / NATIVE_SENSOR_WIDTH\n× capture_w / display_w]
    R --> S[Store in rolling window\nSMOOTHING_FRAMES = 10]
    S --> T[Median across frames\nwith matching feature count]
    T --> U[Display annotated frame\nwith gap width in µm]
```

### Step 1 — Blur

```
blurred = GaussianBlur(gray, kernel=(9,9))
```

A 9×9 kernel averages out MJPEG 8×8 DCT block artifacts. The gap is much
wider than these blocks so the signal is not degraded.

### Step 2 — Find the dominant blade-edge angle

Sobel gradients are computed and a 1° histogram is built weighted by gradient
magnitude, but **only for the top 10% of gradient magnitudes**:

```
strong_mask = gradient_magnitude ≥ percentile(magnitude, 90)
angle_deg   = argmax over θ of  Σ_{strong} |∇I| · δ(edge_dir − θ)
```

where `edge_dir = atan2(Gy, Gx) + 90°` converts gradient normals to line
directions. Restricting to the top 10% ensures the blade edges (which produce
the sharpest transitions in the image) dominate over surface texture and
reflections.

### Step 3 — Rotate so blade edges are horizontal

```
rotated = warpAffine(gray, rotation_matrix(θ), border=BORDER_REPLICATE)
```

`BORDER_REPLICATE` avoids introducing black borders that would corrupt the
intensity profile.

### Step 4 — 1-D intensity profile

```
profile[r] = mean(rotated[r, :])   for each row r
```

Each row is parallel to the blade edges. Averaging across columns suppresses
pixel-level noise while preserving the across-gap intensity variation.

### Step 5 — Threshold and segment

```
is_bright[r] = profile[r] ≥ threshold
```

Contiguous bright runs are gap candidates; dark runs are discarded. Runs
narrower than `Min Width` pixels are also discarded as noise or rotation
corner artifacts.

### Step 6 — Convert to physical units

```
width_µm = width_px × (FOVx(mag) / NATIVE_SENSOR_WIDTH) × (capture_w / display_w)
```

`FOVx(mag)` is the optical field of view in µm returned by the DNX64 SDK.
`NATIVE_SENSOR_WIDTH` equals the capture width (2560) because `Init()` is
called before `FOVx()`, which calibrates to the capture resolution.

### Step 7 — Temporal median smoothing

Widths are stored in a rolling window of `SMOOTHING_FRAMES = 10` frames. The
median is taken across frames that agree on the number of detected features.
Median rather than mean rejects occasional outlier frames.

### Visualisation

A row `r` in the rotated frame maps back to a line in the original frame via:

```
point on line:  (cx − (r−cy)·sin θ,  cy + (r−cy)·cos θ)
line direction: (cos θ,  sin θ)
```

where `(cx, cy)` is the frame centre and `θ` is in radians. Both blade edges
must be visible in the frame; if one is off-screen the measured width will be
the distance from the frame boundary to the visible edge, which is incorrect.

## Parameters

| Parameter   | Default | Effect |
|-------------|---------|--------|
| `Threshold` | 128     | Pixels above this are counted as gap. Increase if the blade surface is bright; decrease if the gap is dim. |
| `Min Width` | 15 px   | Minimum gap width in display pixels. Increase to suppress narrow noise runs from rotation corner artifacts. |
| `Magnify x` | 50×     | Must match the physical magnification on the scope body for accurate µm values. |

## Limitations

- Assumes **one dominant orientation** per frame. Two crossing blade
  families are not handled.
- Both blade edges must be **fully in frame**; a truncated gap gives a
  measurement to the frame boundary, not to the true blade edge.
- Works best when the gap spans most of the frame width so the row-mean
  is representative. A very narrow gap may not produce a sharp profile peak.
