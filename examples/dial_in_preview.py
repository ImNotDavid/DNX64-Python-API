"""
Dino-Lite live preview with dial-in controls for exposure and LED brightness.

Controls window trackbars:
  - Auto Exp   : 0 = manual, 1 = auto exposure
  - Exposure   : manual shutter value (active when Auto Exp = 0)
  - LED Level  : FLC brightness 1-6 (requires FLC-equipped Dino-Lite)

Keyboard shortcuts in the preview window:
  s   : save full-res snapshot
  ESC : quit
"""
import importlib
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
GAIN_BOOT = 2  # 0–7; set to maximum by default

PREVIEW_WINDOW = "Dino-Lite Preview  [s=snapshot  ESC=quit]"
CONTROLS_WINDOW = "Controls"

EXPOSURE_MIN = 1
EXPOSURE_MAX = 10000
EXPOSURE_DEFAULT = 500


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


def _overlay_text(frame, exposure, led, auto):
    lines = [
        f"Auto Exp : {'ON' if auto else 'OFF'}",
        f"Exposure : {exposure}",
        f"LED Level: {led}",
    ]
    y = 30
    for line in lines:
        cv2.putText(frame, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 1, cv2.LINE_AA)
        y += 28


class CameraReader:
    """Reads frames on a background thread so cap.read() never blocks the UI loop."""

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
    microscope.SetVideoDeviceIndex(DEVICE_INDEX)
    time.sleep(0.15)

    cap = _init_camera()
    if not cap.isOpened():
        print("Error: could not open camera. Check CAM_INDEX.")
        return

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera opened at {actual_w}x{actual_h}")

    auto_init = int(microscope.GetAutoExposure(DEVICE_INDEX))
    exp_init = _clamp(int(microscope.GetExposureValue(DEVICE_INDEX)),
                      EXPOSURE_MIN, EXPOSURE_MAX) or EXPOSURE_DEFAULT

    cv2.namedWindow(PREVIEW_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(PREVIEW_WINDOW, 1280, 960)
    cv2.namedWindow(CONTROLS_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CONTROLS_WINDOW, 640, 120)

    cv2.createTrackbar("Auto Exp  ", CONTROLS_WINDOW, 0, 1, _nothing)
    cv2.createTrackbar("Exposure  ", CONTROLS_WINDOW, exp_init, EXPOSURE_MAX, _nothing)
    cv2.createTrackbar("LED Level ", CONTROLS_WINDOW, 3, 6, _nothing)

    microscope.SetAutoExposure(DEVICE_INDEX, 0)
    time.sleep(0.1)
    microscope.SetVideoProcAmp(GAIN_INDEX, GAIN_BOOT)
    microscope.SetLEDState(DEVICE_INDEX, 1)
    microscope.SetFLCLevel(DEVICE_INDEX, 3)
    time.sleep(0.25)

    prev = dict(auto=0, exposure=exp_init, led=3)
    reader = CameraReader(cap)

    print(f"Camera: {actual_w}x{actual_h}  Gain fixed at {GAIN_BOOT}")
    print("Auto exposure OFF. Preview running.  s = snapshot,  ESC = quit")

    last_frame = None

    while True:
        frame = reader.latest()
        if frame is not None:
            last_frame = frame

        auto     = cv2.getTrackbarPos("Auto Exp  ", CONTROLS_WINDOW)
        exposure = cv2.getTrackbarPos("Exposure  ", CONTROLS_WINDOW)
        led      = max(1, cv2.getTrackbarPos("LED Level ", CONTROLS_WINDOW))

        if auto != prev["auto"]:
            microscope.SetAutoExposure(DEVICE_INDEX, auto)
            prev["auto"] = auto

        if auto == 0 and exposure != prev["exposure"]:
            microscope.SetExposureValue(DEVICE_INDEX, max(EXPOSURE_MIN, exposure))
            prev["exposure"] = exposure

        if led != prev["led"]:
            microscope.SetFLCLevel(DEVICE_INDEX, led)
            prev["led"] = led

        if last_frame is not None:
            display = last_frame.copy()
            _overlay_text(display, exposure, led, auto)
            cv2.imshow(PREVIEW_WINDOW, display)

        key = cv2.waitKey(30) & 0xFF
        if key == 27:
            break
        elif key == ord("s") and last_frame is not None:
            ts = time.strftime("%Y%m%d_%H%M%S")
            fname = f"snapshot_{ts}.png"
            cv2.imwrite(fname, last_frame)
            print(f"Saved: {fname}")

    reader.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
