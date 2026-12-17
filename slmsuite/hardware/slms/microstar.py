"""Hardware control for CAS Microstar SLMs using the Windows SDK 2.2."""

import ctypes as ct
import os
from contextlib import contextmanager
from ctypes import wintypes as wt
from functools import wraps
from pathlib import Path
from threading import Lock, current_thread
from typing import NamedTuple

import numpy as np

from slmsuite.hardware.slms.slm import SLM
from slmsuite.misc.xp import as_numpy


class _Display(NamedTuple):
    number: int
    geometry: tuple[int, int, int, int]
    primary: bool


class _MonitorInfo(ct.Structure):
    """Windows MONITORINFOEXW."""

    _fields_ = (
        ("size", wt.DWORD),
        ("bounds", wt.RECT),
        ("work", wt.RECT),
        ("flags", wt.DWORD),
        ("device", wt.WCHAR * 32),
    )


@contextmanager
def _physical_pixels():
    """Use physical pixels for both monitor enumeration and SDK window placement."""
    if os.name != "nt":
        raise OSError("The Microstar SDK 2.2 requires Windows.")
    user32 = ct.WinDLL("user32", use_last_error=True)
    set_context = user32.SetThreadDpiAwarenessContext
    set_context.argtypes = [ct.c_void_p]
    set_context.restype = ct.c_void_p
    previous = set_context(-4)  # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
    if not previous:
        raise ct.WinError(ct.get_last_error())
    try:
        yield user32
    finally:
        set_context(previous)


def _displays(user32):
    """Enumerate Windows displays in the calling thread's DPI context."""
    callback = ct.WINFUNCTYPE(wt.BOOL, wt.HMONITOR, wt.HDC, ct.POINTER(wt.RECT), wt.LPARAM)
    user32.EnumDisplayMonitors.argtypes = [wt.HDC, ct.POINTER(wt.RECT), callback, wt.LPARAM]
    user32.GetMonitorInfoW.argtypes = [wt.HMONITOR, ct.POINTER(_MonitorInfo)]
    handles = []

    @callback
    def collect(handle, _dc, _rect, _data):
        handles.append(handle)
        return True

    if not user32.EnumDisplayMonitors(None, None, collect, 0):
        raise ct.WinError(ct.get_last_error())
    displays = []
    for handle in handles:
        info = _MonitorInfo()
        info.size = ct.sizeof(info)
        if not user32.GetMonitorInfoW(handle, ct.byref(info)):
            raise ct.WinError(ct.get_last_error())
        number = info.device.removeprefix(r"\\.\DISPLAY")
        if number.isdecimal():
            rect = info.bounds
            geometry = (rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top)
            displays.append(_Display(int(number), geometry, bool(info.flags & 1)))
    return sorted(displays)


def _load_sdk(sdk_dir):
    """Load the two SDK entry points used for single-frame display."""
    if ct.sizeof(ct.c_void_p) != 8:
        raise OSError("The Microstar x64 SDK requires 64-bit Python.")
    if sdk_dir is None:
        sdk_dir = os.environ.get("MICROSTAR_SDK_DIR")
    if not sdk_dir:
        raise ValueError("Pass sdk_dir or set MICROSTAR_SDK_DIR to the SDKDLL.dll directory.")
    path = Path(sdk_dir).expanduser().resolve() / "SDKDLL.dll"
    if not path.is_file():
        raise FileNotFoundError(f"Microstar SDK not found at {path}")
    try:
        with os.add_dll_directory(str(path.parent)):
            sdk = ct.CDLL(str(path))
    except OSError as exc:
        raise OSError(f"Could not load {path}. Check the x64 SDK dependencies: {exc}") from exc

    sdk.saShowBlock.argtypes = [
        ct.POINTER(ct.c_double),
        ct.c_uint32,
        ct.c_uint32,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_bool,
    ]
    sdk.saShowBlock.restype = None
    sdk.saCloseWindow.argtypes = []
    sdk.saCloseWindow.restype = None
    return sdk


class MicrostarSLM(SLM):
    r"""
    Display 8-bit grayscale frames on a CAS Microstar SLM via SDK 2.2.

    Use 64-bit Python on Windows with the SLM configured as an extended display
    at native resolution. Obtain the x64 SDK from CAS Microstar and keep its DLLs
    together. The SDK exposes one output window per process. Create, write to,
    and close the instance on the same thread. Construction does not send a frame.

    Floating-point phases use the standard :class:`~slmsuite.hardware.slms.slm.SLM`
    convention of decreasing phase delay with increasing gray level. Use
    :meth:`~slmsuite.hardware.slms.slm.SLM.set_gamma` for a measured response.
    Passing a raw uint8 array bypasses phase correction and quantization.

    Examples
    --------
    Identify the SLM among the Windows displays, then substitute its number and
    optical parameters below.

    .. code-block:: python

        from slmsuite.hardware.slms.microstar import MicrostarSLM

        MicrostarSLM.info()
        slm = MicrostarSLM(
            display_number=2,
            sdk_dir=r"C:\Microstar\python_VS2015_x64",
            resolution=(2048, 2048),
            pitch_um=6.4,
            wav_um=1.064,
        )
        try:
            slm.set_phase(None, settle=True)
        finally:
            slm.close()
    """

    # saShowBlock and saCloseWindow have no per-device handle.
    _window = Lock()

    def __init__(
        self,
        display_number,
        *,
        pitch_um,
        wav_um,
        sdk_dir=None,
        resolution=None,
        wav_design_um=None,
        settle_time_s=0.3,
        gpu=None,
    ):
        """
        Select an extended display and load the vendor library.

        Parameters
        ----------
        display_number : int
            Number following DISPLAY in :meth:`info`. The primary display is rejected.
        pitch_um : float or (float, float)
            Pixel pitch in micrometers, scalar or (x, y).
        wav_um : float
            Operating wavelength in micrometers.
        sdk_dir : str or pathlib.Path or None
            Directory containing SDKDLL.dll. Defaults to the environment variable
            MICROSTAR_SDK_DIR.
        resolution : (int, int) or None
            Expected (width, height) in pixels. If omitted, use the current display mode.
        wav_design_um : float or None
            Wavelength in micrometers for a full phase stroke of 2 pi. Defaults to wav_um.
        settle_time_s : float
            Delay in seconds when settling is requested.
        gpu : bool or None
            Use CuPy for phase buffers. By default use CuPy when available.
        """
        self._sdk = None
        if isinstance(display_number, bool) or not isinstance(display_number, (int, np.integer)):
            raise ValueError("display_number must be an integer from MicrostarSLM.info().")
        target = next((d for d in self.info(False) if d.number == display_number), None)
        if target is None or target.primary:
            raise ValueError("Select a non-primary display listed by MicrostarSLM.info().")
        size = target.geometry[2:]
        if resolution is not None and tuple(resolution) != size:
            raise ValueError(f"Expected resolution {resolution}, got {size}.")
        pitch = np.asarray(pitch_um, dtype=float)
        if pitch.shape not in ((), (2,)) or not np.all(np.isfinite(pitch) & (pitch > 0)):
            raise ValueError("pitch_um must be a positive finite scalar or pair.")
        if wav_design_um is None:
            wav_design_um = wav_um
        wavelengths = np.asarray([wav_um, wav_design_um], dtype=float)
        if wavelengths.shape != (2,) or not np.all(np.isfinite(wavelengths) & (wavelengths > 0)):
            raise ValueError("Wavelengths must be finite and positive.")
        if not np.isfinite(settle_time_s) or settle_time_s < 0:
            raise ValueError("settle_time_s must be finite and nonnegative.")

        super().__init__(
            resolution=size,
            bitdepth=8,
            name=f"Microstar-SDK22-DISPLAY{display_number}",
            pitch_um=float(pitch) if pitch.ndim == 0 else pitch,
            wav_um=wav_um,
            wav_design_um=wav_design_um,
            settle_time_s=settle_time_s,
            gpu=gpu,
        )
        self._target = target
        self._owner = current_thread()
        self._frame = np.empty(self.shape, dtype=np.float64)
        self._pointer = self._frame.ctypes.data_as(ct.POINTER(ct.c_double))
        if not self._window.acquire(blocking=False):
            raise RuntimeError("Close the existing Microstar SLM before opening another.")
        try:
            self._sdk = _load_sdk(sdk_dir)
        except BaseException:
            self._window.release()
            raise

    @staticmethod
    def info(verbose=True):
        """
        List active Windows displays without loading the SDK.

        Parameters
        ----------
        verbose : bool
            Print the display numbers and physical desktop coordinates.

        Returns
        -------
        list of tuple
            Each entry contains (number, (left, top, width, height), primary).
            Windows display numbers do not identify the SLM model or serial number.
        """
        with _physical_pixels() as user32:
            displays = _displays(user32)
        if verbose:
            for number, (x, y, width, height), primary in displays:
                label = "primary" if primary else "extended"
                print(f"DISPLAY{number}  {width}x{height}  ({x}, {y})  {label}")
        return displays

    def _check_access(self):
        if self._sdk is None:
            raise RuntimeError("The Microstar SLM is closed.")
        if current_thread() is not self._owner:
            raise RuntimeError("Use the Microstar SLM on the thread that opened it.")

    @wraps(SLM.set_phase)
    def set_phase(self, *args, **kwargs):
        # Reject cross-thread calls before the base class mutates its shared phase buffers.
        self._check_access()
        return super().set_phase(*args, **kwargs)

    def _format_phase_hw(self, phase):
        if not self.xp.isfinite(phase).all():
            raise ValueError("The corrected phase must contain only finite values.")
        return super()._format_phase_hw(phase)

    def _set_phase_hw(self, display):
        # load_phase() also calls this method directly.
        self._check_access()
        if display.shape != self.shape or display.dtype != self.dtype:
            raise ValueError(f"Expected a uint8 display array of shape {self.shape}.")
        x, y, width, height = self._target.geometry
        with _physical_pixels() as user32:
            if self._target not in _displays(user32):
                raise RuntimeError("Display layout changed. Reopen the Microstar SLM.")
            # The SDK takes a row-major double buffer even for 8-bit grayscale.
            np.copyto(self._frame, as_numpy(display))
            self._sdk.saShowBlock(self._pointer, width, height, x, y, width, height, False)

    def close(self):
        """Close the SDK window and release the process-wide slot, even on SDK errors."""
        if self._sdk is None:
            return
        self._check_access()
        try:
            self._sdk.saCloseWindow()
        finally:
            self._sdk = None
            self._window.release()
