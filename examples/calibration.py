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
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))

from dino_helpers import (
    CameraReader,
    clamp,
    display_size,
    draw_measurement,
    draw_scale_bar,
    init_camera,
    init_microscope,
    overlay_text,
    um_per_pixel,
)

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

_meas: dict = {"pts": [], "mag_delta": 0}


def _mouse_cb(event, x, y, flags, param):
    pts = param["pts"]
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(pts) >= 2:
            pts.clear()
        pts.append((x, y))
    elif event == cv2.EVENT_RBUTTONDOWN:
        pts.clear()
    elif event == cv2.EVENT_MOUSEWHEEL:
        param["mag_delta"] += 1 if flags > 0 else -1


def _nothing(_):
    pass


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
    cv2.setMouseCallback(PREVIEW_WINDOW, _mouse_cb, _meas)
    cv2.namedWindow(CONTROLS_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CONTROLS_WINDOW, 640, 160)

    exp_init = clamp(int(microscope.GetExposureValue(DEVICE_INDEX)),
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
    um_px = um_per_pixel(fov_um, NATIVE_SENSOR_WIDTH, actual_w, display_w)

    print(f"FOVx({MAG_DEFAULT}x) = {fov_um:.1f} µm  "
          f"→  {um_px:.3f} µm/display-px  "
          f"(NATIVE_SENSOR_WIDTH={NATIVE_SENSOR_WIDTH})")
    print("Click twice on preview to measure.  c=clear  s=snapshot  ESC=quit")

    reader = CameraReader(cap)
    last_frame = None

    while True:
        frame = reader.latest()
        if frame is not None:
            last_frame = frame

        if _meas["mag_delta"]:
            raw = cv2.getTrackbarPos("Magnify x ", CONTROLS_WINDOW)
            raw = clamp(raw + _meas["mag_delta"], 0, MAG_MAX - MAG_MIN)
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
            um_px = um_per_pixel(fov_um, NATIVE_SENSOR_WIDTH, actual_w, display_w)
            print(f"FOVx({mag}x) = {fov_um:.1f} µm  →  {um_px:.3f} µm/display-px")
            prev["mag"] = mag

        if last_frame is not None:
            if display_w != actual_w or display_h != actual_h:
                display = cv2.resize(last_frame, (display_w, display_h))
            else:
                display = last_frame.copy()

            overlay_text(display, exposure, led, auto, mag)
            draw_scale_bar(display, um_px)
            draw_measurement(display, _meas["pts"], um_px)
            cv2.imshow(PREVIEW_WINDOW, display)

        key = cv2.waitKey(30) & 0xFF
        if key == 27:
            break
        elif key == ord("c"):
            _meas["pts"].clear()
        elif key in (ord("+"), ord("=")):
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
