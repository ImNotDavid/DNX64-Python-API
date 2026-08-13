"""
Shared helpers for Dino-Lite microscope scripts.

Provides camera setup, microscope initialisation, scale-bar drawing, and
measurement utilities that are common across multiple example scripts.

Typical usage:
    from dino_helpers import (
        init_microscope, init_camera, CameraReader, display_size,
        um_per_pixel, format_um, clamp, wait_for_settled, get_unique_filename,
        draw_scale_bar, draw_measurement, overlay_text,
    )
"""

import ctypes
import importlib
import math
import os
import threading
import time

import cv2

_NICE_UM = [10, 20, 50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000]


# ---------------------------------------------------------------------------
# Microscope / camera initialisation
# ---------------------------------------------------------------------------

def init_microscope(dll_path: str, device_index: int):
    """
    Load DNX64.dll, call Init() (loads model-specific FOVx calibration), and
    select the video device.  Returns a DNX64 instance ready for use.
    """
    DNX64 = getattr(importlib.import_module("DNX64"), "DNX64")
    microscope = DNX64(dll_path)
    microscope.Init()
    microscope.SetVideoDeviceIndex(device_index)
    time.sleep(0.15)
    return microscope


def init_camera(
    cam_index: int, width: int, height: int, fps: int
) -> cv2.VideoCapture:
    """Open a DirectShow VideoCapture in MJPEG at the requested resolution."""
    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc("M", "J", "P", "G"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


class CameraReader:
    """Reads frames from a VideoCapture in a background thread.

    Calling ``latest()`` always returns the most recent frame without blocking
    the display loop.
    """

    def __init__(self, cap: cv2.VideoCapture):
        self._cap = cap
        self._frame = None
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while self._running:
            ret, frame = self._cap.read()
            if ret:
                with self._lock:
                    self._frame = frame

    def latest(self):
        with self._lock:
            return self._frame

    def stop(self):
        self._running = False
        self._thread.join(timeout=3)
        self._cap.release()


# ---------------------------------------------------------------------------
# Display geometry
# ---------------------------------------------------------------------------

def display_size(camera_width: int, camera_height: int) -> tuple[int, int]:
    """
    Return the largest integer downscale of camera_width × camera_height that
    fits the physical screen.  Uses SetProcessDpiAwareness(2) so that
    GetSystemMetrics reports physical pixels rather than DPI-virtualised ones.
    """
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
    try:
        sw = ctypes.windll.user32.GetSystemMetrics(0)
        sh = ctypes.windll.user32.GetSystemMetrics(1) - 80
        scale = min(sw / camera_width, sh / camera_height, 1.0)
    except Exception:
        scale = 0.5
    return int(camera_width * scale), int(camera_height * scale)


# ---------------------------------------------------------------------------
# Scale maths
# ---------------------------------------------------------------------------

def um_per_pixel(
    fov_um: float,
    native_sensor_width: int,
    capture_width: int,
    display_width: int,
) -> float:
    """
    µm per displayed pixel.

    FOVx(mag) returns the optical field of view across native_sensor_width
    physical sensor pixels.  The capture resolution is capture_width pixels
    wide, and we then resize to display_width for display.
    """
    return (fov_um / native_sensor_width) * (capture_width / display_width)


def nice_scale_um(target_um: float) -> int:
    """Round target_um to the nearest human-friendly scale-bar length."""
    return min(_NICE_UM, key=lambda v: abs(v - target_um))


def format_um(um: float) -> str:
    if um >= 1_000:
        return f"{um / 1_000:.3g} mm"
    return f"{um:.3g} um"


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


# ---------------------------------------------------------------------------
# File naming
# ---------------------------------------------------------------------------

def get_unique_filename(filename: str) -> str:
    """
    Return a filename (without extension) not already used by a
    ``raw_data/{filename}.csv``, by appending an incrementing suffix to the
    original base name: ``name``, ``name_0``, ``name_1``, ``name_2``, ...
    """
    base = filename
    index = 0
    while os.path.exists(f'raw_data/{filename}.csv'):
        filename = f'{base}_{index}'
        index += 1
    return filename


# ---------------------------------------------------------------------------
# Settling / stability polling
# ---------------------------------------------------------------------------

def wait_for_settled(
    session,
    min_wait: float = 1.0,
    poll_interval: float = 0.3,
    stable_reads: int = 5,
    tolerance_px: float = 1.0,
    min_window_frames: int = 8,
    timeout: float = 20.0,
):
    """
    Poll ``session.measure()`` until the reported gap width stops changing.

    A fixed sleep before measuring doesn't account for move distance: a
    stage commanded to move further takes longer to arrive, so a fixed wait
    under-measures larger moves specifically. This calls ``session.reset()``
    first to discard the rolling smoothing window — without that, the
    median blends in frames from before the move and a stale pre-move
    reading can look "settled" immediately. It then waits at least
    ``min_wait`` seconds (so a stage that hasn't started moving yet can't
    look stable either) and polls every ``poll_interval`` seconds — kept
    above the camera's frame period so each poll is very likely a distinct
    frame, not a repeat of the last one — until ``stable_reads`` consecutive
    readings agree within ``tolerance_px`` of each other *and* report the
    same number of detected features.

    Agreement alone isn't enough right after a reset: with very few frames
    behind it, the smoothing median is close to raw per-frame detection
    noise, and small moves (a pixel or less of real signal) can look
    "stable" purely by quantization coincidence before any real averaging
    has happened. So this also requires ``session.window_depth()`` to have
    reached ``min_window_frames`` before accepting a stable reading.

    The feature-count check guards a different failure: MeasurementSession
    picks the modal feature count by majority vote over its window, so a
    spurious extra detection (glare, dust, a reflection) flickering in and
    out can occasionally win that vote — and readings[0] then refers to an
    entirely different, wrong feature that happens to look numerically
    stable for a few polls. Requiring the *count* to also hold steady across
    the whole streak catches that even when the wrong feature's width
    coincidentally passes the tolerance check.

    Falls back to the last readings seen once ``timeout`` is reached
    (possibly ``[]`` if nothing was ever detected).
    """
    session.reset()
    start = time.time()
    time.sleep(min_wait)
    readings = []
    consecutive = 0
    last_px = None
    last_count = None
    while time.time() - start < timeout:
        readings = session.measure()
        if readings:
            px = readings[0].width_px
            count = len(readings)
            if (
                last_px is not None
                and count == last_count
                and abs(px - last_px) <= tolerance_px
            ):
                consecutive += 1
                if consecutive >= stable_reads and session.window_depth() >= min_window_frames:
                    return readings
            else:
                consecutive = 0
            last_px = px
            last_count = count
        else:
            consecutive = 0
            last_px = None
            last_count = None
        time.sleep(poll_interval)
    return readings


# ---------------------------------------------------------------------------
# OpenCV drawing helpers
# ---------------------------------------------------------------------------

def draw_scale_bar(frame, um_per_px: float) -> None:
    """Overlay a labelled scale bar in the bottom-left corner of frame."""
    h, w = frame.shape[:2]
    target_um = 0.15 * w * um_per_px
    bar_um = nice_scale_um(target_um)
    bar_px = int(round(bar_um / um_per_px))
    margin, bar_h = 20, 6
    x0, x1 = margin, margin + bar_px
    y_bar, y_top = h - margin, h - margin - bar_h
    for colour, thickness in [((0, 0, 0), 4), ((255, 255, 255), 2)]:
        cv2.rectangle(frame, (x0, y_top), (x1, y_bar), colour, -1)
        cv2.line(frame, (x0, y_top), (x0, y_bar + 4), colour, thickness)
        cv2.line(frame, (x1, y_top), (x1, y_bar + 4), colour, thickness)
    label = format_um(bar_um)
    font, fscale, thick = cv2.FONT_HERSHEY_COMPLEX, 0.6, 1
    (tw, _), _ = cv2.getTextSize(label, font, fscale, thick)
    tx = x0 + (bar_px - tw) // 2
    ty = y_top - 6
    cv2.putText(frame, label, (tx, ty), font, fscale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, label, (tx, ty), font, fscale, (255, 255, 255), thick, cv2.LINE_AA)


def draw_measurement(frame, pts: list, um_per_px: float) -> None:
    """
    Draw a two-point measurement overlay on frame.

    pts must be in pixel coordinates of *this* frame.  A labelled cyan line is
    drawn between the two points; a single point shows just the marker.
    """
    if not pts:
        return
    CYAN, BLACK = (0, 255, 255), (0, 0, 0)
    fh, fw = frame.shape[:2]
    for pt in pts:
        cv2.circle(frame, pt, 10, BLACK, -1)
        cv2.circle(frame, pt, 7, CYAN, -1)
    if len(pts) == 2:
        p1, p2 = pts
        cv2.line(frame, p1, p2, BLACK, 4, cv2.LINE_AA)
        cv2.line(frame, p1, p2, CYAN, 2, cv2.LINE_AA)
        pixel_dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        label = format_um(pixel_dist * um_per_px)
        mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
        font, fscale, thick = cv2.FONT_HERSHEY_COMPLEX, 0.8, 2
        (tw, th), _ = cv2.getTextSize(label, font, fscale, thick)
        tx = clamp(mx - tw // 2, 4, fw - tw - 4)
        ty = clamp(my - 18, th + 4, fh - 4)
        cv2.putText(frame, label, (tx, ty), font, fscale, BLACK, thick + 2, cv2.LINE_AA)
        cv2.putText(frame, label, (tx, ty), font, fscale, CYAN, thick, cv2.LINE_AA)


def overlay_text(frame, exposure: int, led: int, auto: int, mag: int) -> None:
    """Render a semi-transparent status block in the top-left of frame."""
    lines = [
        f"Auto Exp : {'ON' if auto else 'OFF'}",
        f"Exposure : {exposure}",
        f"LED Level: {led}",
        f"Mag      : {mag}x",
    ]
    y = 30
    for line in lines:
        cv2.putText(frame, line, (15, y), cv2.FONT_HERSHEY_COMPLEX,
                    0.7, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, line, (15, y), cv2.FONT_HERSHEY_COMPLEX,
                    0.7, (255, 255, 255), 1, cv2.LINE_AA)
        y += 28
