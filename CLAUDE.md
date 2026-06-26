# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Python wrapper around the `DNX64.dll` Windows SDK for controlling Dino-Lite and Dino-Eye USB microscopes. The wrapper uses `ctypes` to call into the DLL directly — no C compilation required.

**Hardware dependency:** The DLL (`DNX64.dll`, `DNX32.dll`, `libusbK.dll`) must be installed via the DNX64 installer and the physical microscope must be connected for most functionality. DLL version must be ≥ v1.0.15.

## Setup

```sh
python3 -m venv .venv
pip3 install -r requirements.txt
```

## Common Commands

```sh
# Check DLL version
python3 ./version.py

# Run calibration tool (requires connected microscope)
python3 ./examples/calibration.py

# Run simple USB preview
python3 ./examples/simple_usb_preview_window.py

# Lint
ruff check .
ruff format .
```

## Architecture

**`DNX64/__init__.py`** — the entire API lives here as a single `DNX64` class:

- `METHOD_SIGNATURES` dict declares every DLL function's argtypes and restype (ctypes types). `setup()` wires these to the loaded DLL at init time.
- Each public method wraps exactly one DLL call. Methods that return multiple values via pointer args (e.g. `GetLensPosLimits`, `GetVideoProcAmpValueRange`) allocate `ctypes.c_long()` locals, pass them by reference, then return `.value` attributes.
- `SetEventCallback` is special: it stores a `ctypes.CFUNCTYPE` wrapper to prevent the callback from being garbage-collected.

**`examples/dino_helpers.py`** — shared helper module imported by all example scripts:
- `init_microscope(dll_path, device_index)` — loads DLL, calls `Init()`, sets device index
- `init_camera(cam_index, width, height, fps)` → `cv2.VideoCapture` (DirectShow/MJPEG)
- `CameraReader` — background thread that keeps `latest()` frame hot without blocking the display loop
- `display_size(camera_width, camera_height)` → `(w, h)` fitting the physical screen (DPI-aware)
- `um_per_pixel(fov_um, native_sensor_width, capture_width, display_width)` → µm/display-px
- `draw_scale_bar`, `draw_measurement`, `overlay_text`, `format_um`, `clamp`

**`examples/calibration.py`** — interactive dial-in tool that imports from `dino_helpers`:
- OpenCV trackbar controls for exposure, LED level, and magnification.
- Two-point click measurement and scroll-wheel magnification fine-tuning.
- Display size computed via `SetProcessDpiAwareness(2)` + `GetSystemMetrics`; `WINDOW_AUTOSIZE` ensures mouse coordinates map 1-to-1 onto displayed pixels with no coordinate conversion.

**`examples/measure_line_spacing.py`** — automatic parallel-line detector:
- Dominant line angle found via Sobel gradient histogram (weighted by magnitude); no Hough needed.
- Frame rotated so lines are horizontal; per-row mean gives a 1-D intensity profile across the lines.
- Profile thresholded → contiguous bright ("line") and dark ("gap") segments; boundary-touching features discarded.
- Trackbars for `Threshold`, `Min Width`, and `Magnify x`; `d` key freezes/unfreezes detection.
- Algorithm documented in `line_spacing_method.md`.

## Key Gotchas

- **Device index vs camera index:** `DEVICE_INDEX` is the DNX64 SDK device index; `CAM_INDEX` is the OpenCV `VideoCapture` index. On machines with a built-in webcam, the Dino-Lite is typically not index 0 for OpenCV.
- **`Init()` must be called before `FOVx()`** — it loads model-specific calibration data from the DLL. `GetVideoDeviceCount()` calls `Init()` internally but other methods do not.
- **`time.sleep()` after device calls** — the SDK needs settling time after `SetVideoDeviceIndex`, `SetAutoExposure`, etc. The examples use 0.1–0.25 s delays; removing them can cause silent failures.
- **Gain cannot be changed at runtime** — the DirectShow driver ratchets gain and cannot raise it once the stream is open. Set `GAIN_BOOT` before opening the capture.
- **`NATIVE_SENSOR_WIDTH`** in `calibration.py` equals the capture width (2560). When `Init()` is called, `FOVx` is calibrated to that capture resolution, so no separate sensor-width adjustment is needed. If scale is off by a constant factor at all magnifications, verify `Init()` was called and check this constant against a known reference.
- **Windows only** — the DLL is Win32/Win64; `ctypes.windll` calls in `calibration.py` assume Windows.

## Parameter Reference

Full parameter tables for `GetConfig`, `SetLEDState`, `SetFLCSwitch`, `SetExposureValue`, and `GetVideoProcAmp` are at the [project wiki](https://github.com/dino-lite/DNX64-Python-API/wiki/Appendix:-Parameter-Table).
