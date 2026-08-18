"""
Measure the physical width of a bright gap between two blades using a live
Dino-Lite image and the microscope's FOVx calibration.

Only bright (above-threshold) regions are reported, labelled "gap".  Both
blade edges must be visible in the frame for a valid measurement.

Controls window trackbars:
  - Threshold : intensity value (0–255); pixels above this count as gap
  - Min Width : minimum gap width in display pixels (filters noise)
  - Magnify x : current objective magnification (20–220x) for scale bar

Keyboard shortcuts in the preview window:
  d   : freeze / unfreeze detection (toggle live detection)
  s   : save annotated snapshot
  ESC : quit

Detection algorithm — see line_spacing_method.md for full details.
  1. Gaussian blur to suppress MJPEG compression noise.
  2. Dominant blade-edge angle found via Sobel gradient histogram using only
     the top 10% strongest gradients (blade edges), ignoring surface texture.
  3. Frame rotated so blade edges are horizontal.
  4. Per-row mean intensity gives a 1-D profile perpendicular to the edges.
  5. Profile thresholded → contiguous bright (gap) segments kept; dark regions
     and segments narrower than Min Width are discarded.
  6. Gap widths converted to µm via FOVx calibration.
  7. Displayed values are the median over the last SMOOTHING_FRAMES frames.

Public API for use from other scripts:
  from measure_line_spacing import MeasurementSession, MeasurementReading
  session = MeasurementSession(magnification=220, exposure=400, threshold=180)
  threading.Thread(target=session._run, daemon=True).start()
  readings = session.measure()   # list[MeasurementReading]
"""
import math
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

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
    Dominant line angle in (-90, 90] degrees with sub-degree precision.

    Uses a Sobel gradient histogram weighted by gradient magnitude.  Edge
    normals are perpendicular to lines, so the line angle is the gradient
    direction rotated 90°.  Falls back to 0° if the image has no structure.
    """
    sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(sobelx, sobely)
    if mag.max() < 1e-6:
        return 0.0
    # Only use the top 10% strongest gradients — these are the sharp blade edges,
    # not surface texture or reflections which would skew the angle estimate.
    strong = mag >= np.percentile(mag, 90)
    weights = np.where(strong, mag, 0.0)
    # Edge direction = gradient direction + 90°, mapped to [0, 180).
    # Use a doubled-angle circular mean so 0° and 180° are treated as equivalent.
    edge_angles = (np.degrees(np.arctan2(sobely, sobelx)) + 90.0) % 180.0
    theta = np.deg2rad(edge_angles * 2.0)
    x = float(np.sum(weights * np.cos(theta)))
    y = float(np.sum(weights * np.sin(theta)))
    if abs(x) < 1e-12 and abs(y) < 1e-12:
        return 0.0

    angle = 0.5 * math.degrees(math.atan2(y, x))
    return float(angle) if angle > -90.0 else float(angle + 180.0)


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


def _subpixel_crossing(profile: np.ndarray, i: int, threshold: float) -> float:
    """
    Linearly-interpolated fractional row where `profile` crosses `threshold`
    between rows i-1 and i. `_find_features` only calls this at an index
    where the threshold comparison actually flips, so `threshold` is
    guaranteed to lie between profile[i-1] and profile[i] (in either
    direction); falls back to the raw integer row if the two samples are
    numerically identical (guards a div-by-zero that shouldn't occur given
    a real crossing, but noise makes "shouldn't" worth guarding anyway).
    """
    if i <= 0 or i >= len(profile):
        return float(i)
    y0, y1 = float(profile[i - 1]), float(profile[i])
    denom = y1 - y0
    if abs(denom) < 1e-6:
        return float(i)
    frac = clamp((threshold - y0) / denom, 0.0, 1.0)
    return (i - 1) + frac


def _find_features(
    profile: np.ndarray, threshold: int, min_width: int
) -> list[tuple[float, float, bool]]:
    """
    Segment profile into contiguous bright (>= threshold) and dark (< threshold)
    runs.  Returns list of (row_start, row_end, is_bright); only runs at least
    min_width rows wide are kept (min_width is a noise filter measured on the
    whole-row grid, not a precision target).

    Boundaries are sub-pixel: rather than snapping to the row where the
    thresholded profile flips, each boundary is linearly interpolated to the
    fractional row where the underlying (pre-threshold) intensity actually
    crosses `threshold`. Without this, every measurement is quantized to
    whole profile rows (~1px, ~1-1.5um at typical magnification here) —
    interpolating recovers sub-pixel precision from the same data. Adjacent
    runs share the same interpolated boundary (computed once, reused as both
    the end of one run and the start of the next).
    """
    if len(profile) == 0:
        return []
    above = profile >= threshold
    n = len(above)
    features: list[tuple[float, float, bool]] = []
    start_idx = 0
    start_row = 0.0
    current = bool(above[0])
    for i in range(1, n):
        if bool(above[i]) != current:
            if i - start_idx >= min_width:
                end_row = _subpixel_crossing(profile, i, threshold)
                features.append((start_row, end_row, current))
            start_idx = i
            start_row = _subpixel_crossing(profile, i, threshold)
            current = bool(above[i])
    if n - start_idx >= min_width:
        features.append((start_row, float(n), current))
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
    Detect bright (above-threshold) gap features via 1-D intensity projection.

    Returns:
        edge_segments : (x1,y1,x2,y2) boundary line for each feature edge
        widths_px     : width in pixels of each detected feature
        labels        : "gap" for each detected feature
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

    for start, end, is_bright in features:
        if not is_bright:
            continue  # only report bright (above-threshold) features
        edge_segments.append(_row_to_segment(start, angle, frame.shape))
        edge_segments.append(_row_to_segment(end,   angle, frame.shape))
        widths_px.append(float(end - start))
        labels.append("gap")

    return edge_segments, widths_px, labels


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def _draw_edges(frame, segments: list) -> None:
    """Draw edge lines; odd/even pairs are (start, end) boundaries of one gap feature."""
    GAP_COLOUR = (0, 165, 255)
    for x1, y1, x2, y2 in segments:
        cv2.line(frame, (x1, y1), (x2, y2), (0, 0, 0), 4, cv2.LINE_AA)
        cv2.line(frame, (x1, y1), (x2, y2), GAP_COLOUR, 2, cv2.LINE_AA)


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
# Public API — MeasurementSession
# ---------------------------------------------------------------------------

class MeasurementReading(NamedTuple):
    label: str       # "line" or "gap"
    width_um: float  # physical wi  dth in micrometres
    width_px: float  # width in display pixels


class MeasurementSession:
    """
    Run the line-spacing preview loop in a background thread and expose a
    thread-safe ``measure()`` method so external scripts can read the current
    smoothed gap/line widths without coupling to the OpenCV event loop.

    Usage::

        session = MeasurementSession()
        session.start()
        readings = session.measure()   # list[MeasurementReading]
        session.stop()

    The preview window and controls remain fully interactive while the session
    is running.  ``measure()`` returns the most recently computed smoothed
    values; call it as often as needed — it never blocks.

    Pass ``record_path="out.mp4"`` to save the annotated preview (including
    detected edges, gap width overlay, and scale bar) to an MP4 file for the
    duration of the session. Recording stops automatically when ``stop()`` is
    called or the window is closed.

    Pass ``min_width`` to set the initial "Min Width" trackbar value (still
    adjustable live from the controls window). Call ``set_trial()`` — or pass
    ``trial=`` to ``dino_helpers.wait_for_frames`` — to overlay a trial number
    on both the live preview and the recorded video.
    """

    def __init__(
        self,
        dnx64_path: str = DNX64_PATH,
        device_index: int = DEVICE_INDEX,
        cam_index: int = CAM_INDEX,
        magnification: int = MAG_DEFAULT,
        exposure: int = EXPOSURE,
        led_level: int = LED_LEVEL,
        auto_exposure: int = AUTO_EXPOSURE,
        gain_boot: int = GAIN_BOOT,
        threshold: int = 128,
        min_width: int = 5,
        record_path: str | None = None,
    ):
        self._dnx64_path = dnx64_path
        self._device_index = device_index
        self._cam_index = cam_index
        self._magnification = magnification
        self._exposure = exposure
        self._led_level = led_level
        self._auto_exposure = auto_exposure
        self._gain_boot = gain_boot
        self._threshold = threshold
        self._min_width = min_width
        self._record_path = record_path

        self._lock = threading.Lock()
        self._latest_readings: list[MeasurementReading] = []
        self._um_px: float = 1.0
        self._window_depth: int = 0
        self._trial: int | None = None
        self._stop_event = threading.Event()
        self._reset_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the preview loop in a background daemon thread."""
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Signal the preview loop to exit and wait for it."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)

    def reset(self) -> None:
        """
        Discard the rolling smoothing window (and the last reported readings)
        so that ``measure()`` only reflects frames captured after this call.

        Call this right after commanding a move: without it, the median over
        SMOOTHING_FRAMES keeps blending in frames from *before* the move,
        which can make a stale pre-move reading look "settled" to a caller
        polling for stability.
        """
        with self._lock:
            self._latest_readings = []
            self._window_depth = 0
        self._reset_event.set()

    def measure(self) -> list[MeasurementReading]:
        """Return the latest smoothed readings (may be empty before first detection)."""
        with self._lock:
            return list(self._latest_readings)

    def set_trial(self, trial: int | None) -> None:
        """
        Set the trial number overlaid on the preview and any recorded video.
        Pass ``None`` to clear it. See ``dino_helpers.wait_for_frames``, which
        calls this on the caller's behalf.
        """
        with self._lock:
            self._trial = trial

    def window_depth(self) -> int:
        """
        Number of frames currently contributing to the smoothing median
        (0 right after ``reset()``, growing up to SMOOTHING_FRAMES). A
        "stable" reading built from very few frames is still mostly raw,
        unaveraged per-frame detection noise — useful for callers deciding
        whether a reading is trustworthy yet, not just unchanging.
        """
        with self._lock:
            return self._window_depth

    def _update_readings(self, spacings: list[float], labels: list[str]) -> None:
        with self._lock:
            um_px = self._um_px
        readings = [
            MeasurementReading(label=lbl, width_um=d * um_px, width_px=d)
            for lbl, d in zip(labels, spacings)
        ]
        with self._lock:
            self._latest_readings = readings

    def _run(self) -> None:
        microscope = init_microscope(self._dnx64_path, self._device_index)

        cap = init_camera(self._cam_index, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS)
        if not cap.isOpened():
            print("MeasurementSession: could not open camera.")
            return

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        display_w, display_h = display_size(CAMERA_WIDTH, CAMERA_HEIGHT)

        writer = None
        if self._record_path:
            fourcc = cv2.VideoWriter.fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                self._record_path, fourcc, CAMERA_FPS, (display_w, display_h)
            )
            if not writer.isOpened():
                print(f"MeasurementSession: could not open '{self._record_path}' for recording.")
                writer = None

        cv2.namedWindow(PREVIEW_WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.namedWindow(CONTROLS_WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(CONTROLS_WINDOW, 640, 130)

        cv2.createTrackbar("Threshold", CONTROLS_WINDOW, self._threshold, 255, _nothing)
        cv2.createTrackbar("Min Width", CONTROLS_WINDOW, self._min_width, 200, _nothing)
        cv2.createTrackbar("Magnify x", CONTROLS_WINDOW,
                           self._magnification - MAG_MIN, MAG_MAX - MAG_MIN, _nothing)

        microscope.SetAutoExposure(self._device_index, self._auto_exposure)
        time.sleep(0.1)
        microscope.SetVideoProcAmp(GAIN_INDEX, self._gain_boot)
        if self._auto_exposure == 0:
            microscope.SetExposureValue(
                self._device_index, clamp(self._exposure, EXPOSURE_MIN, EXPOSURE_MAX)
            )
        microscope.SetLEDState(self._device_index, 1)
        microscope.SetFLCLevel(self._device_index, self._led_level)
        time.sleep(0.25)

        fov_um = microscope.FOVx(self._device_index, float(self._magnification))
        um_px = um_per_pixel(fov_um, NATIVE_SENSOR_WIDTH, actual_w, display_w)
        with self._lock:
            self._um_px = um_px
        prev_mag = self._magnification

        reader = CameraReader(cap)
        last_frame = None
        last_segments: list = []
        last_spacings: list[float] = []
        last_labels: list[str] = []
        spacing_history: deque[list[float]] = deque(maxlen=SMOOTHING_FRAMES)
        label_history:   deque[list[str]]   = deque(maxlen=SMOOTHING_FRAMES)
        detection_live = True

        while not self._stop_event.is_set():
            if self._reset_event.is_set():
                spacing_history.clear()
                label_history.clear()
                last_spacings = []
                last_labels = []
                self._reset_event.clear()

            frame = reader.latest()
            if frame is not None:
                last_frame = frame

            mag = cv2.getTrackbarPos("Magnify x", CONTROLS_WINDOW) + MAG_MIN
            if mag != prev_mag:
                fov_um = microscope.FOVx(self._device_index, float(mag))
                um_px = um_per_pixel(fov_um, NATIVE_SENSOR_WIDTH, actual_w, display_w)
                with self._lock:
                    self._um_px = um_px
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
                        with self._lock:
                            self._window_depth = len(spacing_history)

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

                    self._update_readings(last_spacings, last_labels)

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

                trial = self._trial
                if trial is not None:
                    text = f"Trial {trial}"
                    cv2.putText(display, text, (15, 30),
                                cv2.FONT_HERSHEY_COMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(display, text, (15, 30),
                                cv2.FONT_HERSHEY_COMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)

                draw_scale_bar(display, um_px)
                cv2.imshow(PREVIEW_WINDOW, display)
                if writer is not None:
                    writer.write(display)

            key = cv2.waitKey(30) & 0xFF
            if key == 27:
                self._stop_event.set()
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
                parts = [f"{r.label}: {format_um(r.width_um)}" for r in self.measure()]
                print(f"Saved: {fname}  |  {', '.join(parts) or 'none detected'}")

        reader.stop()
        if writer is not None:
            writer.release()
            print(f"Recording saved: {self._record_path}")
        cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    session = MeasurementSession(exposure=400,led_level=2)
    print("d=freeze/unfreeze detection  s=snapshot  ESC=quit")
    session._run()  # run on main thread so OpenCV windows work on all platforms


if __name__ == "__main__":
    main()
