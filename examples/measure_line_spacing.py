"""
Automatically detect parallel lines in a live Dino-Lite image and report their
spacing in physical units using the microscope's FOVx calibration.

Typical targets: PCB traces, ruled gratings, fibre arrays, micro-scratches.

Controls window trackbars:
  - Threshold : intensity value (0–255) separating bright lines from dark gaps
  - Min Width : minimum feature width in display pixels (filters noise)
  - Magnify x : current objective magnification (20–220x) for scale bar

Keyboard shortcuts in the preview window:
  d   : freeze / unfreeze detection (toggle live detection)
  s   : save annotated snapshot
  ESC : quit

Detection algorithm — see line_spacing_method.md for full details.
  1. Gaussian blur to suppress MJPEG compression noise.
  2. Dominant line angle found via Sobel gradient histogram (no Hough needed).
  3. Frame rotated so lines are horizontal.
  4. Per-row mean intensity gives a 1-D profile across the lines.
  5. Profile thresholded → contiguous bright (line) and dark (gap) segments.
  6. Segment widths converted to µm via FOVx calibration.
  7. Displayed values are the median over the last SMOOTHING_FRAMES frames.
"""
import math
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from dino_helpers import (
    CameraReader,
    clamp,
    display_size,
    draw_scale_bar,
    format_um,
    init_camera,
    init_microscope,
    um_per_pixel,
)

DNX64_PATH = "C:\\Program Files\\DNX64\\DNX64.dll"
DEVICE_INDEX = 0
CAM_INDEX = 0

CAMERA_WIDTH = 2560
CAMERA_HEIGHT = 1920
CAMERA_FPS = 5

NATIVE_SENSOR_WIDTH = 2560

MAG_MIN = 20
MAG_MAX = 220
MAG_DEFAULT = 50

GAIN_INDEX = 9
GAIN_BOOT = 2

AUTO_EXPOSURE = 0    # 0 = manual, 1 = auto
EXPOSURE = 300       # shutter value (used when AUTO_EXPOSURE = 0)
LED_LEVEL = 1        # FLC brightness 1–6

EXPOSURE_MIN = 1
EXPOSURE_MAX = 10000

PREVIEW_WINDOW = "Line Spacing  [d=freeze  s=snapshot  ESC=quit]"
CONTROLS_WINDOW = "Detection Controls"

SMOOTHING_FRAMES = 10  # median over this many recent frames to reduce MJPEG noise


# ---------------------------------------------------------------------------
# Line detection — 1-D intensity projection method
# ---------------------------------------------------------------------------

def _find_line_angle(gray: np.ndarray) -> float:
    """
    Dominant line angle in (-90, 90] degrees.

    Uses a Sobel gradient histogram weighted by gradient magnitude.  Edge
    normals are perpendicular to lines, so the line angle is the gradient
    direction rotated 90°.  Falls back to 0° if the image has no structure.
    """
    sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(sobelx, sobely)
    if mag.max() < 1e-6:
        return 0.0
    # Edge direction = gradient direction + 90°, mapped to [0, 180)
    edge_angles = (np.degrees(np.arctan2(sobely, sobelx)) + 90.0) % 180.0
    indices = np.clip(edge_angles.astype(np.int32), 0, 179)
    bins = np.bincount(indices.ravel(), weights=mag.ravel(), minlength=180)
    peak = int(np.argmax(bins))
    return float(peak) if peak <= 90 else float(peak - 180)


def _intensity_profile(gray: np.ndarray, angle_deg: float) -> np.ndarray:
    """
    Rotate gray so that lines are horizontal, then return the per-row mean
    intensity as a 1-D array of length = frame height.
    """
    h, w = gray.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    rotated = cv2.warpAffine(gray, M, (w, h),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    return rotated.mean(axis=1)  # shape (h,)


def _find_features(
    profile: np.ndarray, threshold: int, min_width: int
) -> list[tuple[int, int, bool]]:
    """
    Segment profile into contiguous bright (≥ threshold) and dark (< threshold)
    runs.  Returns list of (row_start, row_end, is_bright); only runs at least
    min_width rows wide are kept.
    """
    if len(profile) == 0:
        return []
    above = profile >= threshold
    features: list[tuple[int, int, bool]] = []
    start = 0
    current = bool(above[0])
    for i in range(1, len(above)):
        if bool(above[i]) != current:
            if i - start >= min_width:
                features.append((start, i, current))
            start = i
            current = bool(above[i])
    if len(above) - start >= min_width:
        features.append((start, len(above), current))
    return features


def _row_to_segment(row: float, angle_deg: float, frame_shape) -> tuple:
    """
    Convert a row index in the rotation-aligned frame back to a full-width
    line segment (x1, y1, x2, y2) in the original frame.

    Rotation is around the frame centre, so row r maps back to a point
    (cx - (r-cy)*sin θ,  cy + (r-cy)*cos θ) in original coords, and the
    line direction is (cos θ, sin θ).
    """
    h, w = frame_shape[:2]
    cx, cy = w / 2.0, h / 2.0
    theta = math.radians(angle_deg)
    px = cx - (row - cy) * math.sin(theta)
    py = cy + (row - cy) * math.cos(theta)
    dx, dy = math.cos(theta), math.sin(theta)
    t = float(max(w, h))
    return (int(px - t * dx), int(py - t * dy),
            int(px + t * dx), int(py + t * dy))


def detect_line_spacings(
    frame,
    threshold: int,
    min_width: int,
) -> tuple[list, list[float], list[str]]:
    """
    Detect bright (line) and dark (gap) features via 1-D intensity projection.

    Returns:
        edge_segments : (x1,y1,x2,y2) boundary line for each feature edge
        widths_px     : width in pixels of each detected feature
        labels        : "line" or "gap" for each feature
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)

    angle = _find_line_angle(blurred)
    profile = _intensity_profile(blurred, angle)
    features = _find_features(profile, threshold, min_width)

    if not features:
        return [], [], []

    edge_segments: list = []
    widths_px: list[float] = []
    labels: list[str] = []

    profile_len = len(profile)
    for start, end, is_bright in features:
        if start == 0 or end == profile_len:
            continue  # truncated by frame edge — background, not a feature of interest
        edge_segments.append(_row_to_segment(start, angle, frame.shape))
        edge_segments.append(_row_to_segment(end,   angle, frame.shape))
        widths_px.append(float(end - start))
        labels.append("line" if is_bright else "gap")

    return edge_segments, widths_px, labels


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def _draw_edges(frame, segments: list) -> None:
    """Draw edge lines; odd/even pairs are (start, end) boundaries of one feature."""
    LINE_COLOUR = (0, 255, 0)
    GAP_COLOUR  = (0, 165, 255)
    for i, (x1, y1, x2, y2) in enumerate(segments):
        colour = LINE_COLOUR if (i // 2) % 2 == 0 else GAP_COLOUR
        cv2.line(frame, (x1, y1), (x2, y2), (0, 0, 0), 4, cv2.LINE_AA)
        cv2.line(frame, (x1, y1), (x2, y2), colour, 2, cv2.LINE_AA)


def _draw_spacings(
    frame, widths_px: list[float], labels: list[str], um_per_px: float
) -> None:
    """Print feature widths in the top-right corner, coloured by type."""
    w = frame.shape[1]
    font = cv2.FONT_HERSHEY_COMPLEX
    fscale, thick, line_h = 0.65, 1, 28
    y = 30
    for label, d in zip(labels, widths_px):
        text = f"{label}: {format_um(d * um_per_px)}"
        colour = (0, 255, 0) if label == "line" else (0, 165, 255)
        (tw, _), _ = cv2.getTextSize(text, font, fscale, thick)
        x = w - tw - 15
        cv2.putText(frame, text, (x, y), font, fscale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (x, y), font, fscale, colour, thick, cv2.LINE_AA)
        y += line_h


def _nothing(_):
    pass


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    microscope = init_microscope(DNX64_PATH, DEVICE_INDEX)

    cap = init_camera(CAM_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS)
    if not cap.isOpened():
        print("Error: could not open camera. Check CAM_INDEX.")
        return

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    display_w, display_h = display_size(CAMERA_WIDTH, CAMERA_HEIGHT)
    print(f"Camera: {actual_w}x{actual_h}  |  Display: {display_w}x{display_h}")

    cv2.namedWindow(PREVIEW_WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow(CONTROLS_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CONTROLS_WINDOW, 640, 130)

    cv2.createTrackbar("Threshold", CONTROLS_WINDOW, 128, 255, _nothing)
    cv2.createTrackbar("Min Width", CONTROLS_WINDOW, 15,  200, _nothing)
    cv2.createTrackbar("Magnify x", CONTROLS_WINDOW, MAG_DEFAULT - MAG_MIN,
                       MAG_MAX - MAG_MIN, _nothing)

    microscope.SetAutoExposure(DEVICE_INDEX, AUTO_EXPOSURE)
    time.sleep(0.1)
    microscope.SetVideoProcAmp(GAIN_INDEX, GAIN_BOOT)
    if AUTO_EXPOSURE == 0:
        microscope.SetExposureValue(DEVICE_INDEX, clamp(EXPOSURE, EXPOSURE_MIN, EXPOSURE_MAX))
    microscope.SetLEDState(DEVICE_INDEX, 1)
    microscope.SetFLCLevel(DEVICE_INDEX, LED_LEVEL)
    time.sleep(0.25)

    fov_um = microscope.FOVx(DEVICE_INDEX, float(MAG_DEFAULT))
    um_px = um_per_pixel(fov_um, NATIVE_SENSOR_WIDTH, actual_w, display_w)
    prev_mag = MAG_DEFAULT

    reader = CameraReader(cap)
    last_frame = None
    last_segments: list = []
    last_spacings: list[float] = []
    last_labels: list[str] = []
    spacing_history: deque[list[float]] = deque(maxlen=SMOOTHING_FRAMES)
    label_history:   deque[list[str]]   = deque(maxlen=SMOOTHING_FRAMES)
    detection_live = True

    print("d=freeze/unfreeze detection  s=snapshot  ESC=quit")

    while True:
        frame = reader.latest()
        if frame is not None:
            last_frame = frame

        mag = cv2.getTrackbarPos("Magnify x", CONTROLS_WINDOW) + MAG_MIN
        if mag != prev_mag:
            fov_um = microscope.FOVx(DEVICE_INDEX, float(mag))
            um_px = um_per_pixel(fov_um, NATIVE_SENSOR_WIDTH, actual_w, display_w)
            print(f"FOVx({mag}x) = {fov_um:.1f} µm  →  {um_px:.4f} µm/display-px")
            prev_mag = mag
            spacing_history.clear()
            label_history.clear()

        if last_frame is not None:
            if display_w != actual_w or display_h != actual_h:
                display = cv2.resize(last_frame, (display_w, display_h))
            else:
                display = last_frame.copy()

            if detection_live:
                threshold = cv2.getTrackbarPos("Threshold", CONTROLS_WINDOW)
                min_width = max(5, cv2.getTrackbarPos("Min Width", CONTROLS_WINDOW))
                last_segments, raw_spacings, raw_labels = detect_line_spacings(
                    display, threshold, min_width
                )
                if raw_spacings:
                    spacing_history.append(raw_spacings)
                    label_history.append(raw_labels)

                # Smooth: median over frames that agree on feature count.
                if spacing_history:
                    modal_n = max(
                        set(len(s) for s in spacing_history),
                        key=lambda n: sum(1 for s in spacing_history if len(s) == n),
                    )
                    matching_s = [s for s in spacing_history if len(s) == modal_n]
                    matching_l = [l for l in label_history  if len(l) == modal_n]
                    last_spacings = [
                        float(np.median([s[i] for s in matching_s]))
                        for i in range(modal_n)
                    ]
                    last_labels = matching_l[-1] if matching_l else []
                else:
                    last_spacings = []
                    last_labels = []

            _draw_edges(display, last_segments)
            if last_spacings:
                _draw_spacings(display, last_spacings, last_labels, um_px)
            else:
                msg = "No features detected"
                cv2.putText(display, msg, (display_w - 290, 30),
                            cv2.FONT_HERSHEY_COMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(display, msg, (display_w - 290, 30),
                            cv2.FONT_HERSHEY_COMPLEX, 0.65, (0, 165, 255), 1, cv2.LINE_AA)

            if not detection_live:
                cv2.putText(display, "FROZEN", (15, display_h - 50),
                            cv2.FONT_HERSHEY_COMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(display, "FROZEN", (15, display_h - 50),
                            cv2.FONT_HERSHEY_COMPLEX, 0.8, (0, 165, 255), 2, cv2.LINE_AA)

            draw_scale_bar(display, um_px)
            cv2.imshow(PREVIEW_WINDOW, display)

        key = cv2.waitKey(30) & 0xFF
        if key == 27:
            break
        elif key == ord("d"):
            detection_live = not detection_live
            if not detection_live:
                spacing_history.clear()
                label_history.clear()
            print("Detection", "live" if detection_live else "frozen")
        elif key == ord("s") and last_frame is not None:
            ts = time.strftime("%Y%m%d_%H%M%S")
            fname = f"line_spacing_{ts}.png"
            cv2.imwrite(fname, display)
            parts = [f"{lbl}: {format_um(d * um_px)}"
                     for lbl, d in zip(last_labels, last_spacings)]
            print(f"Saved: {fname}  |  {', '.join(parts) or 'none detected'}")

    reader.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
