"""Exercise Microstar SDK 2.2 without a Windows desktop, vendor DLLs or hardware."""

import ctypes as ct
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from slmsuite.hardware.slms import microstar
from slmsuite.hardware.slms.microstar import MicrostarSLM


class TestMicrostarSLM(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.primary = microstar._Display(1, (0, 0, 1920, 1080), True)
        self.target = microstar._Display(5, (-4, 20, 4, 3), False)
        stack.enter_context(patch.object(microstar, "_physical_pixels"))
        self.displays = stack.enter_context(
            patch.object(microstar, "_displays", return_value=[self.primary, self.target])
        )
        self.sdk = Mock()
        self.load = stack.enter_context(patch.object(microstar, "_load_sdk", return_value=self.sdk))
        self.frames = []

        def capture(pointer, width, height, *geometry):
            frame = np.ctypeslib.as_array(pointer, shape=(height, width))
            self.frames.append((frame.copy(), geometry))

        self.sdk.saShowBlock.side_effect = capture

    def open_slm(self, **kwargs):
        options = {"display_number": 5, "pitch_um": 6.4, "wav_um": 1.064, "gpu": False}
        slm = MicrostarSLM(**(options | kwargs))
        self.addCleanup(slm.close)
        return slm

    def test_raw_frame(self):
        slm = self.open_slm(resolution=(4, 3), pitch_um=(6.4, 7.2))
        self.sdk.saShowBlock.assert_not_called()
        self.assertEqual(slm.shape, (3, 4))
        np.testing.assert_array_equal(slm.pitch_um, [6.4, 7.2])
        slm.set_gamma(np.linspace(0, 1, 256) ** 2)
        slm.source["phase"] = np.ones(slm.shape)
        raw = np.array([[0, 17, 98, 255], [33, 22, 100, 11], [72, 55, 1, 6]], dtype=np.uint8)
        slm.set_phase(raw[:, ::-1])
        frame, geometry = self.frames[0]
        self.assertEqual(frame.dtype, np.float64)
        np.testing.assert_array_equal(frame, raw[:, ::-1])
        self.assertEqual(geometry, (-4, 20, 4, 3, False))

    def test_phase_correction_and_lut(self):
        slm = self.open_slm()
        phase = np.full(slm.shape, np.pi / 2, dtype=np.float32)
        slm.source["phase"] = phase.copy()
        slm.set_phase(phase)
        np.testing.assert_array_equal(self.frames[-1][0], 127)
        slm.set_phase(phase, phase_correct=False)
        np.testing.assert_array_equal(self.frames[-1][0], 191)
        slm.set_gamma(np.linspace(0, 1, 256) ** 2)
        slm.set_phase(phase)
        np.testing.assert_array_equal(self.frames[-1][0], slm.display)
        self.assertFalse(np.any(slm.display == 127))

    def test_display_selection(self):
        self.assertEqual(MicrostarSLM.info(False), [self.primary, self.target])
        for number in (1, 7):
            with self.assertRaisesRegex(ValueError, "non-primary"):
                self.open_slm(display_number=number)
        with self.assertRaisesRegex(ValueError, "resolution"):
            self.open_slm(resolution=(3, 4))
        self.load.assert_not_called()
        slm = self.open_slm()
        self.displays.return_value = [self.primary, self.target._replace(geometry=(9, 20, 4, 3))]
        with self.assertRaisesRegex(RuntimeError, "layout changed"):
            slm.set_phase(None)
        self.sdk.saShowBlock.assert_not_called()

    def test_invalid_settings(self):
        for options in (
            {"display_number": 5.0},
            {"settle_time_s": -1},
            {"settle_time_s": np.nan},
            {"settle_time_s": np.inf},
            {"pitch_um": (1, 2, 3)},
            {"pitch_um": (6.4, 0)},
            {"wav_um": np.nan},
            {"wav_design_um": 0},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.open_slm(**options)
        self.load.assert_not_called()

    def test_invalid_frame(self):
        slm = self.open_slm()
        slm.source["phase"] = np.full(slm.shape, np.nan)
        with self.assertRaisesRegex(ValueError, "finite"):
            slm.set_phase(None)
        for data in (np.zeros((1, 4), dtype=np.uint8), np.zeros(slm.shape, dtype=np.uint16)):
            with self.assertRaisesRegex(ValueError, "uint8"):
                slm._set_phase_hw(data)
        self.sdk.saShowBlock.assert_not_called()

    def test_thread_affinity(self):
        slm = self.open_slm()
        slm.set_phase(None)
        phase, display = slm.phase.copy(), slm.display.copy()
        with ThreadPoolExecutor(max_workers=1) as pool:
            with self.assertRaisesRegex(RuntimeError, "thread"):
                pool.submit(slm.set_phase, np.ones(slm.shape)).result()
            with self.assertRaisesRegex(RuntimeError, "thread"):
                pool.submit(slm.close).result()
        np.testing.assert_array_equal(slm.phase, phase)
        np.testing.assert_array_equal(slm.display, display)
        self.sdk.saShowBlock.assert_called_once()
        self.sdk.saCloseWindow.assert_not_called()

    def test_single_window(self):
        slm = self.open_slm()
        with self.assertRaisesRegex(RuntimeError, "existing"):
            self.open_slm()
        slm.close()
        slm.close()
        self.sdk.saCloseWindow.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            slm.set_phase(None)
        self.open_slm()
        self.assertEqual(self.load.call_count, 2)

    def test_sdk_failure_releases_window(self):
        self.load.side_effect = OSError("load failed")
        with self.assertRaisesRegex(OSError, "load failed"):
            self.open_slm()
        self.load.side_effect = None
        slm = self.open_slm()
        self.sdk.saCloseWindow.side_effect = OSError("close failed")
        with self.assertRaisesRegex(OSError, "close failed"):
            slm.close()
        self.sdk.saCloseWindow.side_effect = None
        self.open_slm()


class TestSDK(unittest.TestCase):
    def test_dpi_context_restored_on_error(self):
        user32 = Mock()
        set_context = user32.SetThreadDpiAwarenessContext
        set_context.return_value = 123
        with (
            patch.object(microstar, "os") as platform,
            patch.object(ct, "WinDLL", create=True, return_value=user32),
        ):
            platform.name = "nt"
            with self.assertRaisesRegex(RuntimeError, "enumeration failed"):
                with microstar._physical_pixels():
                    raise RuntimeError("enumeration failed")
        self.assertEqual([call.args for call in set_context.call_args_list], [(-4,), (123,)])

    def test_bindings(self):
        directory = Path.cwd()
        with (
            patch.dict(os.environ, {"MICROSTAR_SDK_DIR": str(directory)}),
            patch.object(Path, "is_file", return_value=True),
            patch.object(os, "add_dll_directory", create=True),
            patch.object(ct, "CDLL") as load,
        ):
            sdk = microstar._load_sdk(None)
        load.assert_called_once_with(str(directory.resolve() / "SDKDLL.dll"))
        self.assertEqual(
            sdk.saShowBlock.argtypes,
            [ct.POINTER(ct.c_double), ct.c_uint32, ct.c_uint32, *([ct.c_int] * 4), ct.c_bool],
        )
        self.assertIsNone(sdk.saShowBlock.restype)
        self.assertEqual(sdk.saCloseWindow.argtypes, [])
        self.assertIsNone(sdk.saCloseWindow.restype)

    def test_missing_sdk(self):
        with patch.dict(os.environ, {"MICROSTAR_SDK_DIR": ""}):
            with self.assertRaisesRegex(ValueError, "sdk_dir"):
                microstar._load_sdk(None)
        with patch.object(Path, "is_file", return_value=False):
            with self.assertRaisesRegex(FileNotFoundError, "SDKDLL.dll"):
                microstar._load_sdk("missing")

    def test_windows_required_only_at_runtime(self):
        with patch.object(microstar, "os") as platform:
            platform.name = "posix"
            with self.assertRaisesRegex(OSError, "Windows"):
                MicrostarSLM.info(False)
