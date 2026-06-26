"""
Dino-Lite calibration script — dial in exposure, magnification and LED brightness.

Controls window trackbars:
  - Auto Exp     : 0 = manual, 1 = auto exposure
  - Exposure     : manual shutter value (active when Auto Exp = 0)
  - LED Level    : FLC brightness 1-6 (requires FLC-equipped Dino-Lite)
  - Magnification: current objective magnification for scale bar (20–220x)

Keyboard shortcuts in the preview window:
  Left-click    : place measurement point (click twice to draw a measured line)
  Right-click   : clear measurement
  Scroll wheel  : fine-tune magnification ±1x (use over the preview window)
  + / -         : fine-tune magnification ±1x (keyboard fallback)
  c             : clear measurement
  s             : save full-res snapshot
  ESC           : quit

Scale accuracy:
  FOVx returns the FOV across the full physical sensor (NATIVE_SENSOR_WIDTH px).
  The capture resolution is narrower (CAMERA_WIDTH px), so the formula is:

      um_per_frame_px = FOVx(mag) / NATIVE_SENSOR_WIDTH

  NATIVE_SENSOR_WIDTH (3072) was back-calculated from a 1 mm reference at 60x:
      NATIVE_SENSOR_WIDTH = CAMERA_WIDTH / (displayed_mm / actual_mm)
                          = 2560 / (1.2 / 1.0) ≈ 3072

  If the scale is off at all magnifications by a constant factor, adjust
  NATIVE_SENSOR_WIDTH using the same formula with a fresh measurement.

  The Magnification slider must match the actual optical magnification shown
  on the scope body — FOVx is accurate when given the correct value.
"""
import ctypes
import importlib
import math
import threading
import time

import cv2

DNX64_PATH = "C:\\Program Files\\DNX64\\DNX64.dll"
DEVICE_INDEX = 0
CAM_INDEX = 0

CAMERA_WIDTH = 2560
CAMERA_HEIGHT = 1920
CAMERA_FPS = 5

# Gain is fixed at boot — the DirectShow driver ratchets and cannot raise gain
# while the stream is open, so runtime control is not practical.
GAIN_INDEX = 9
GAIN_BOOT = 2  # 0–7

MAG_MIN = 20
MAG_MAX = 220
MAG_DEFAULT = 50

# FOVx returns the optical FOV across the full physical sensor, independent of
# capture resolution.  µm/pixel must therefore use the native sensor pixel width,
# not the capture width.  Back-calculated from a 1 mm reference at 60x:
#   NATIVE_SENSOR_WIDTH = CAMERA_WIDTH / (displayed_mm / actual_mm)
#                       = 2560 / (1.2 / 1.0) ≈ 3072
NATIVE_SENSOR_WIDTH = 2560

PREVIEW_WINDOW = "Dino-Lite Calibration  [click=measure  c=clear  s=snapshot  ESC=quit]"
CONTROLS_WINDOW = "Controls"

EXPOSURE_MIN = 1
EXPOSURE_MAX = 10000
EXPOSURE_DEFAULT = 500

_NICE_UM = [10, 20, 50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000]
_meas: dict = {"pts": [], "mag_delta": 0}


def _display_size() -> tuple[int, int]:
    """
    Largest downscale of CAMERA_WIDTH × CAMERA_HEIGHT that fits the screen.
    SetProcessDpiAwareness(2) ensures GetSystemMetrics returns physical pixels
    instead of DPI-virtualised logical pixels.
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
        scale = min(sw / CAMERA_WIDTH, sh / CAMERA_HEIGHT, 1.0)
    except Exception:
        scale = 0.5
    return int(CAMERA_WIDTH * scale), int(CAMERA_HEIGHT * scale)


def _mouse_cb(event, x, y, flags, param):
    pts = param["pts"]
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(pts) >= 2:
            pts.clear()
        pts.append((x, y))
    elif event == cv2.EVENT_RBUTTONDOWN:
        pts.clear()
    elif event == cv2.EVENT_MOUSEWHEEL:
        # Scroll up → increase magnification, scroll down → decrease.
        param["mag_delta"] += 1 if flags > 0 else -1


def _nothing(_):
    pass


def _init_camera() -> cv2.VideoCapture:
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc("M", "J", "P", "G"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    return cap


def _clamp(value, lo, hi):
    return max(lo, min(hi, value))


def _nice_scale_um(target_um: float) -> int:
    return min(_NICE_UM, key=lambda v: abs(v - target_um))


def _format_um(um: float) -> str:
    if um >= 1_000:
        return f"{um / 1_000:.3g} mm"
    return f"{um:.3g} um"


def _overlay_text(frame, exposure, led, auto, mag):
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


def _draw_scale_bar(frame, um_per_px: float):
    """Overlay a scale bar.  um_per_px must be µm per pixel of *this* frame."""
    h, w = frame.shape[:2]
    target_um = 0.15 * w * um_per_px
    bar_um = _nice_scale_um(target_um)
    bar_px = int(round(bar_um / um_per_px))
    margin = 20
    bar_h = 6
    x0, x1 = margin, margin + bar_px
    y_bar, y_top = h - margin, h - margin - bar_h
    for colour, thickness in [((0, 0, 0), 4), ((255, 255, 255), 2)]:
        cv2.rectangle(frame, (x0, y_top), (x1, y_bar), colour, -1)
        cv2.line(frame, (x0, y_top), (x0, y_bar + 4), colour, thickness)
        cv2.line(frame, (x1, y_top), (x1, y_bar + 4), colour, thickness)
    label = _format_um(bar_um)
    font, fscale, thick = cv2.FONT_HERSHEY_COMPLEX, 0.6, 1
    (tw, _), _ = cv2.getTextSize(label, font, fscale, thick)
    tx = x0 + (bar_px - tw) // 2
    ty = y_top - 6
    cv2.putText(frame, label, (tx, ty), font, fscale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, label, (tx, ty), font, fscale, (255, 255, 255), thick, cv2.LINE_AA)


def _draw_measurement(frame, pts: list, um_per_px: float):
    """Draw measurement points and line.  pts must be in pixel coords of *this* frame."""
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
        label = _format_um(pixel_dist * um_per_px)
        mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
        font, fscale, thick = cv2.FONT_HERSHEY_COMPLEX, 0.8, 2
        (tw, th), _ = cv2.getTextSize(label, font, fscale, thick)
        tx = _clamp(mx - tw // 2, 4, fw - tw - 4)
        ty = _clamp(my - 18, th + 4, fh - 4)
        cv2.putText(frame, label, (tx, ty), font, fscale, BLACK, thick + 2, cv2.LINE_AA)
        cv2.putText(frame, label, (tx, ty), font, fscale, CYAN, thick, cv2.LINE_AA)


class CameraReader:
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


def main():
    DNX64 = getattr(importlib.import_module("DNX64"), "DNX64")
    microscope = DNX64(DNX64_PATH)
    microscope.Init()                        # loads model-specific FOVx calibration data
    microscope.SetVideoDeviceIndex(DEVICE_INDEX)
    time.sleep(0.15)

    cap = _init_camera()
    if not cap.isOpened():
        print("Error: could not open camera. Check CAM_INDEX.")
        return

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    display_w, display_h = _display_size()
    print(f"Camera: {actual_w}x{actual_h}  |  Display: {display_w}x{display_h}")

    cv2.namedWindow(PREVIEW_WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(PREVIEW_WINDOW, _mouse_cb, _meas)
    cv2.namedWindow(CONTROLS_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CONTROLS_WINDOW, 640, 160)

    exp_init = _clamp(int(microscope.GetExposureValue(DEVICE_INDEX)),
                      EXPOSURE_MIN, EXPOSURE_MAX) or EXPOSURE_DEFAULT

    cv2.createTrackbar("Auto Exp  ", CONTROLS_WINDOW, 0, 1, _nothing)
    cv2.createTrackbar("Exposure  ", CONTROLS_WINDOW, exp_init, EXPOSURE_MAX, _nothing)
    cv2.createTrackbar("LED Level ", CONTROLS_WINDOW, 3, 6, _nothing)
    cv2.createTrackbar("Magnify x ", CONTROLS_WINDOW, MAG_DEFAULT - MAG_MIN,
                       MAG_MAX - MAG_MIN, _nothing)

    microscope.SetAutoExposure(DEVICE_INDEX, 0)
    time.sleep(0.1)
    microscope.SetVideoProcAmp(GAIN_INDEX, GAIN_BOOT)
    microscope.SetLEDState(DEVICE_INDEX, 1)
    microscope.SetFLCLevel(DEVICE_INDEX, 3)
    time.sleep(0.25)

    prev = dict(auto=0, exposure=exp_init, led=3, mag=MAG_DEFAULT)
    fov_um = microscope.FOVx(DEVICE_INDEX, float(MAG_DEFAULT))

    # µm per display pixel:
    #   FOVx spans NATIVE_SENSOR_WIDTH physical pixels on the sensor.
    #   We capture CAMERA_WIDTH of those, then display at display_w.
    #   um_per_display_px = (fov_um / NATIVE_SENSOR_WIDTH) * (actual_w / display_w)
    um_per_display_px = (fov_um / NATIVE_SENSOR_WIDTH) * (actual_w / display_w)

    print(f"FOVx({MAG_DEFAULT}x) = {fov_um:.1f} µm  "
          f"→  {um_per_display_px:.3f} µm/display-px  "
          f"(NATIVE_SENSOR_WIDTH={NATIVE_SENSOR_WIDTH})")
    print("Click twice on preview to measure.  c=clear  s=snapshot  ESC=quit")

    reader = CameraReader(cap)
    last_frame = None

    while True:
        frame = reader.latest()
        if frame is not None:
            last_frame = frame

        # Apply any scroll-wheel or keyboard magnification nudge.
        if _meas["mag_delta"]:
            raw = cv2.getTrackbarPos("Magnify x ", CONTROLS_WINDOW)
            raw = _clamp(raw + _meas["mag_delta"], 0, MAG_MAX - MAG_MIN)
            cv2.setTrackbarPos("Magnify x ", CONTROLS_WINDOW, raw)
            _meas["mag_delta"] = 0

        auto     = cv2.getTrackbarPos("Auto Exp  ", CONTROLS_WINDOW)
        exposure = cv2.getTrackbarPos("Exposure  ", CONTROLS_WINDOW)
        led      = max(1, cv2.getTrackbarPos("LED Level ", CONTROLS_WINDOW))
        mag      = cv2.getTrackbarPos("Magnify x ", CONTROLS_WINDOW) + MAG_MIN

        if auto != prev["auto"]:
            microscope.SetAutoExposure(DEVICE_INDEX, auto)
            prev["auto"] = auto
        if auto == 0 and exposure != prev["exposure"]:
            microscope.SetExposureValue(DEVICE_INDEX, max(EXPOSURE_MIN, exposure))
            prev["exposure"] = exposure
        if led != prev["led"]:
            microscope.SetFLCLevel(DEVICE_INDEX, led)
            prev["led"] = led
        if mag != prev["mag"]:
            fov_um = microscope.FOVx(DEVICE_INDEX, float(mag))
            um_per_display_px = (fov_um / NATIVE_SENSOR_WIDTH) * (actual_w / display_w)
            print(f"FOVx({mag}x) = {fov_um:.1f} µm  →  {um_per_display_px:.3f} µm/display-px")
            prev["mag"] = mag

        if last_frame is not None:
            if display_w != actual_w or display_h != actual_h:
                display = cv2.resize(last_frame, (display_w, display_h))
            else:
                display = last_frame.copy()

            _overlay_text(display, exposure, led, auto, mag)
            _draw_scale_bar(display, um_per_display_px)
            _draw_measurement(display, _meas["pts"], um_per_display_px)
            cv2.imshow(PREVIEW_WINDOW, display)

        key = cv2.waitKey(30) & 0xFF
        if key == 27:
            break
        elif key == ord("c"):
            _meas["pts"].clear()
        elif key in (ord("+"), ord("=")):   # = is unshifted + on most keyboards
            _meas["mag_delta"] += 1
        elif key == ord("-"):
            _meas["mag_delta"] -= 1
        elif key == ord("s") and last_frame is not None:
            ts = time.strftime("%Y%m%d_%H%M%S")
            fname = f"snapshot_{ts}.png"
            cv2.imwrite(fname, last_frame)
            print(f"Saved: {fname}")

    reader.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
