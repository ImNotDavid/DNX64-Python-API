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

**`examples/`** — standalone scripts that import `DNX64` dynamically via `importlib`. `calibration.py` is the most complete example:

- Background `CameraReader` thread (OpenCV `VideoCapture` via DirectShow/MJPEG) keeps the UI responsive at 2560×1920.
- OpenCV trackbar controls for exposure, LED level, and magnification.
- `FOVx()` drives a live scale bar; `NATIVE_SENSOR_WIDTH` (= capture width, 2560) converts the returned µm value to µm/pixel.
- Two-point click measurement: left-click two points on the preview to draw a line and display the physical distance.
- Scroll wheel or `+`/`-` keys fine-tune the magnification slider ±1× to correct for zoom-ring marking inaccuracy.
- Display size is computed from physical screen dimensions via `SetProcessDpiAwareness(2)` + `GetSystemMetrics`; `WINDOW_AUTOSIZE` ensures mouse coordinates map 1-to-1 onto displayed image pixels with no coordinate conversion.

## Key Gotchas

- **Device index vs camera index:** `DEVICE_INDEX` is the DNX64 SDK device index; `CAM_INDEX` is the OpenCV `VideoCapture` index. On machines with a built-in webcam, the Dino-Lite is typically not index 0 for OpenCV.
- **`Init()` must be called before `FOVx()`** — it loads model-specific calibration data from the DLL. `GetVideoDeviceCount()` calls `Init()` internally but other methods do not.
- **`time.sleep()` after device calls** — the SDK needs settling time after `SetVideoDeviceIndex`, `SetAutoExposure`, etc. The examples use 0.1–0.25 s delays; removing them can cause silent failures.
- **Gain cannot be changed at runtime** — the DirectShow driver ratchets gain and cannot raise it once the stream is open. Set `GAIN_BOOT` before opening the capture.
- **`NATIVE_SENSOR_WIDTH`** in `calibration.py` equals the capture width (2560). When `Init()` is called, `FOVx` is calibrated to that capture resolution, so no separate sensor-width adjustment is needed. If scale is off by a constant factor at all magnifications, verify `Init()` was called and check this constant against a known reference.
- **Windows only** — the DLL is Win32/Win64; `ctypes.windll` calls in `calibration.py` assume Windows.

## Parameter Reference

Full parameter tables for `GetConfig`, `SetLEDState`, `SetFLCSwitch`, `SetExposureValue`, and `GetVideoProcAmp` are at the [project wiki](https://github.com/dino-lite/DNX64-Python-API/wiki/Appendix:-Parameter-Table).
