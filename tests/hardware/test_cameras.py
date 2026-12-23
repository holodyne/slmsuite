"""
Unit tests for the Camera base class, exercised through SimulatedCamera.
"""

import logging
import types

import numpy as np
import pytest
from conftest import driver_classes

from slmsuite.hardware.cameras import camera as camera_module
from slmsuite.hardware.cameras.camera import Camera
from slmsuite.hardware.cameras.simulated import SimulatedCamera
from slmsuite.hardware.cameraslms import FourierSLM
from slmsuite.hardware.slms.simulated import SimulatedSLM
from slmsuite.holography.toolbox.phase import zernike
from slmsuite.misc.xp import as_numpy

# Non-square sensor, so an axis swapped by the orientation transform cannot hide.
WIDE = (200, 100)

# (label, constructor kwargs, whether the transform swaps the image axes).
ORIENTATIONS = (
    ("identity", {"rot": "0"}, False),
    ("rot90", {"rot": "90"}, True),
    ("rot180", {"rot": "180"}, False),
    ("rot270", {"rot": "270"}, True),
    ("flip", {"fliplr": True}, False),
    ("rot90_flip", {"rot": "90", "fliplr": True}, True),
    ("rot180_flip", {"rot": "180", "fliplr": True}, False),
    ("rot270_flip", {"rot": "270", "fliplr": True}, True),
)


class _FlakyCamera(SimulatedCamera):
    """A SimulatedCamera whose next ``failures`` captures raise, returning ``frame`` if set."""

    failures = 0
    frame = None

    def _get_image_hw(self, timeout_s=0, quantize=True):
        if self.failures > 0:
            self.failures -= 1
            raise RuntimeError(f"{self.failures} failures left")
        if self.frame is not None:
            return self.frame
        return super()._get_image_hw(timeout_s, quantize)


class TestCamera:
    """Tests for the Camera base class via SimulatedCamera, and for its drivers."""

    def test_init(self, slm, subtests):
        """Constructor conventions: shape, pitch, bitdepth, and the dtype probe."""
        cam = SimulatedCamera(slm=slm, resolution=(640, 480), pitch_um=(5.5, 5.5), bitdepth=8)

        with subtests.test("shape transposes the (width, height) resolution"):
            assert cam.shape == (480, 640)

        with subtests.test("pitch and bitdepth are stored as given"):
            np.testing.assert_allclose(cam.pitch_um, [5.5, 5.5])
            assert cam.bitdepth == 8

        with subtests.test("a rotated camera reports the shape get_image() returns"):
            cam_rot = SimulatedCamera(slm=slm, resolution=WIDE, rot="90")
            assert cam_rot.shape == (200, 100)
            assert cam_rot.get_image().shape == cam_rot.shape

        with subtests.test("the dtype probe runs once and types the camera from hardware"):
            calls = []

            def spy(self, timeout_s):
                calls.append(timeout_s)
                return np.zeros(self._shape, dtype=np.int16)

            original = SimulatedCamera._get_image_hw
            SimulatedCamera._get_image_hw = spy
            try:
                probed = SimulatedCamera(slm=slm, resolution=(256, 256), bitdepth=12)
            finally:
                SimulatedCamera._get_image_hw = original

            assert calls == [1]
            assert probed.dtype == np.dtype(np.int16)

        with subtests.test("a bitdepth beyond 16 widens the dtype"):
            cam24 = SimulatedCamera(slm=slm, resolution=(256, 256), bitdepth=24)
            assert cam24.dtype == np.dtype(np.uint32)

    def test_bitresolution(self, camera, subtests):
        """bitresolution is 2**bitdepth, times the number of frames summed into a capture."""
        with subtests.test("bitresolution is exactly 2**bitdepth"):
            assert camera.bitresolution == 2**camera.bitdepth

        with subtests.test("summing N frames multiplies the range by N"):
            camera.averaging = 4
            assert camera.bitresolution == 4 * 2**camera.bitdepth

    def test_set_binning(self, slm, caplog, subtests):
        """set_binning() divides the shape, leaves the WOI unbinned, and honors the transform."""
        cam = SimulatedCamera(slm, resolution=WIDE)

        with subtests.test("binning divides the shape"):
            cam.set_binning(2)
            assert cam.shape == (50, 100)

        with subtests.test("the WOI stays in unbinned coordinates"):
            assert cam.woi == (0, 200, 0, 100) == cam.get_woi()

        with subtests.test("binning of 1 restores the full shape"):
            cam.set_binning(1)
            assert cam.shape == (100, 200)

        rotated = SimulatedCamera(slm, resolution=WIDE, rot="90")

        with subtests.test("an asymmetric request is realized in the transformed frame"):
            with caplog.at_level(logging.WARNING, logger="slmsuite"):
                rotated.set_binning((2, 4))
            assert tuple(rotated.binning) == (2, 4)
            unrealized = [r for r in caplog.records if "Attempted to set binning" in r.getMessage()]
            assert not unrealized, [r.getMessage() for r in unrealized]

        with subtests.test("the binning property setter round-trips under rotation"):
            rotated.binning = (4, 2)
            assert tuple(rotated.binning) == (4, 2) == rotated.get_binning()

    def test_get_binning(self, slm, subtests):
        """get_binning() reports the binning in transformed coordinates."""
        cam = SimulatedCamera(slm, resolution=WIDE)

        with subtests.test("an unbinned camera reports (1, 1)"):
            assert cam.get_binning() == (1, 1) == cam.binning

        with subtests.test("get_binning() follows set_binning()"):
            cam.set_binning(2)
            assert cam.get_binning() == (2, 2) == cam.binning

        with subtests.test("a 90 degree rotation swaps the binning axes"):
            rotated = SimulatedCamera(slm, resolution=WIDE, rot="90")
            rotated._binning = (2, 4)  # raw sensor axes, bypassing the transform in set_binning()
            assert rotated.get_binning() == (4, 2) == rotated.binning

    def test_set_woi(self, camera, slm, subtests):
        """A window stays on the sensor, sets the shape, and carries into every capture."""
        try:
            camera.set_woi()
        except NotImplementedError:
            pytest.skip("set_woi not implemented for this camera")

        orig_woi = camera.woi
        orig_shape = camera.shape
        (_, w_max, _, h_max) = orig_woi

        # default_shape is (h, w) unless a 90/270 rotation swaps the axes.
        swapped = camera.shape[0] != h_max
        (sw, sh) = (w_max // 8, h_max // 8)

        try:
            for label, request in (
                ("full sensor", (0, w_max, 0, h_max)),
                ("centered half", (w_max // 4, w_max // 2, h_max // 4, h_max // 2)),
                ("patch against the far corner", (w_max - sw, sw, h_max - sh, sh)),
                ("wide thin strip", (0, w_max, h_max * 2 // 5, h_max // 5)),
                (
                    "odd offsets, which stress the snapping",
                    (w_max // 10, w_max * 4 // 5, h_max // 10, h_max * 4 // 5),
                ),
            ):
                with subtests.test(label):
                    camera.set_woi(request)
                    (x, w, y, h) = camera.woi

                    # One-sided: hardware is free to snap the window to its own boundaries.
                    assert x >= 0 and y >= 0
                    assert x + w <= w_max and y + h <= h_max
                    assert w > 0 and h > 0
                    assert camera.shape == ((w, h) if swapped else (h, w))
                    assert camera.get_image().shape == camera.shape

            with subtests.test("the window carries into stacked and averaged captures"):
                camera.set_woi((0, w_max // 2, 0, h_max // 2))
                assert camera.get_images(3).shape == (3, *camera.shape)
                assert camera.get_image(averaging=2).shape == camera.shape

            with subtests.test("None restores the full sensor"):
                camera.set_woi(None)
                assert camera.shape == orig_shape
                assert camera.get_image().shape == orig_shape
        finally:
            # Restore, so that a failure here does not shrink every later test's sensor.
            camera.set_woi(orig_woi)

        cam = SimulatedCamera(slm, resolution=WIDE)

        with subtests.test("a window inside the sensor is taken verbatim"):
            cam.set_woi((10, 80, 5, 40))
            assert cam.woi == (10, 80, 5, 40)

        with subtests.test("a scalar or (w, h) request is centered on the sensor"):
            cam.set_woi(50)
            assert cam.shape == (50, 50)
            assert cam.woi == (75, 50, 25, 50)
            cam.set_woi((80, 40))
            assert cam.shape == (40, 80)
            assert cam.woi == (60, 80, 30, 40)

        with subtests.test("a window past the edge is clipped onto the sensor"):
            with pytest.warns(UserWarning, match="was clipped"):
                cam.set_woi((150, 100, 60, 80))
            assert cam.woi == (150, 50, 60, 40)

        with subtests.test("a window wholly off the sensor raises and keeps the old window"):
            with pytest.raises(ValueError, match="outside the sensor"):
                cam.set_woi((250, 20, 10, 20))
            assert cam.woi == (150, 50, 60, 40)

        for label, kwargs, swapped in ORIENTATIONS:
            with subtests.test(f"{label} clips a window to its overlap with the sensor"):
                rotated = SimulatedCamera(slm, resolution=WIDE, **kwargs)
                (full_w, full_h) = (WIDE[1], WIDE[0]) if swapped else WIDE
                # Past all four edges, so every orientation crosses both raw-sensor edges.
                with pytest.warns(UserWarning, match="was clipped"):
                    rotated.set_woi((-10, 40, full_h - 15, 30))
                assert rotated.woi == (0, 30, full_h - 15, 15)
                with pytest.warns(UserWarning, match="was clipped"):
                    rotated.set_woi((full_w - 15, 30, -10, 40))
                assert rotated.woi == (full_w - 15, 15, 0, 30)

    def test_get_woi(self, slm, subtests):
        """get_woi() reports transformed, unbinned coordinates that set_woi() accepts back."""
        cam = SimulatedCamera(slm, resolution=WIDE)

        with subtests.test("set_woi(get_woi()) round-trips"):
            cam.set_woi((10, 40, 20, 30))
            cam.set_woi(cam.get_woi())
            assert cam.get_woi() == (10, 40, 20, 30)

        with subtests.test("coordinates stay unbinned while the shape follows the binning"):
            cam.set_woi((0, 120, 0, 80))
            cam.set_binning(2)
            assert cam.get_woi() == (0, 120, 0, 80) == cam.woi
            assert cam.shape == (40, 60)

        for label, kwargs, swapped in ORIENTATIONS:
            rotated = SimulatedCamera(slm, resolution=WIDE, **kwargs)
            (full_w, full_h) = (WIDE[1], WIDE[0]) if swapped else WIDE

            with subtests.test(f"{label} windows the sensor in the image frame"):
                assert rotated.get_woi() == (0, full_w, 0, full_h)

                (w, h) = (full_w // 2, full_h // 2)
                rotated.set_woi((full_w // 4, w, full_h // 4, h))
                assert rotated.shape == (h, w)
                assert rotated.get_image().shape == rotated.shape

                rotated.set_woi(None)
                assert rotated.shape == (full_h, full_w)

    def test_set_woi_center(self, slm, subtests):
        """A window centered on a point of the current image puts that point at its center."""
        cases = (
            ("on a pixel", (10, 60, 20, 40), (17.0, 9.0)),
            ("between pixels", (10, 60, 20, 40), (17.3, 8.6)),
            ("outside the window", (60, 40, 30, 20), (-20.0, 10.0)),
        )
        for label, kwargs, _ in ORIENTATIONS:
            for binning in (1, 2):
                for case, start, point in cases:
                    with subtests.test(f"{label}, binning {binning}, {case}"):
                        cam = SimulatedCamera(slm, resolution=WIDE, **kwargs)
                        cam.set_binning(binning)
                        cam.set_woi(start)
                        raw = cam._get_ijcam_to_ijraw() @ np.reshape(point, (2, 1))

                        cam.set_woi((30, 20), center=point)
                        assert cam.woi[1::2] == (30, 20)
                        # A binned pixel sits at its block's corner, on a side set by the orientation.
                        np.testing.assert_allclose(
                            cam._get_ijraw_to_ijcam() @ raw,
                            [[15 / binning], [10 / binning]],
                            atol=binning / 2,
                        )

                        # The raw point, taken in the start window, places the same window again.
                        woi = cam.woi
                        for _ in range(2):
                            cam.set_woi((30, 20), center=raw, units="ijraw")
                            assert cam.woi == woi

        with subtests.test("center needs a window to place"):
            cam = SimulatedCamera(slm, resolution=WIDE)
            for woi in (None, (0, 10, 0, 10)):
                with pytest.raises(ValueError, match="center"):
                    cam.set_woi(woi, center=(17.0, 9.0))

    def test_woi_survives_a_pickle_round_trip(self, slm):
        """pickle() records the window and the binning, so a reload delivers the same frame."""
        cam = SimulatedCamera(slm, resolution=WIDE, pitch_um=(5, 5))
        cam.set_binning(2)
        cam.set_woi((20, 80, 10, 60))
        expected = (cam.woi, cam.binning, cam.shape)

        restored = SimulatedCamera(slm, resolution=WIDE, pitch_um=(5, 5))
        restored._unpickle(cam.pickle(attributes=True, metadata=False))

        assert (restored.woi, restored.binning, restored.shape) == expected
        assert restored.get_image().shape == cam.shape

    def test_get_ijraw_to_ijcam(self, slm, subtests):
        """The raw-sensor to camera-image affine places the WOI corners and inverts exactly."""
        woi = (20, 80, 10, 60)  # (x0, w, y0, h) in raw sensor pixels
        (binx, biny) = (2, 4)
        (w_bin, h_bin) = (woi[1] // binx, woi[3] // biny)

        # Camera-image pixel that the WOI origin lands on, per orientation.
        origins = {
            "identity": (0, 0),
            "rot90": (0, w_bin - 1),
            "rot180": (w_bin - 1, h_bin - 1),
            "rot270": (h_bin - 1, 0),
            "flip": (w_bin - 1, 0),
            "rot90_flip": (h_bin - 1, w_bin - 1),
            "rot180_flip": (0, h_bin - 1),
            "rot270_flip": (0, 0),
        }

        for label, kwargs, swapped in ORIENTATIONS:
            cam = SimulatedCamera(slm, resolution=WIDE, **kwargs)
            # Set the raw window and binning directly, to test the affine apart from capture.
            cam._woi = woi
            cam._binning = (binx, biny)

            affine = cam._get_ijraw_to_ijcam()
            origin = np.array([[float(woi[0])], [float(woi[2])]])
            far = origin + np.array([[binx * (w_bin - 1.0)], [biny * (h_bin - 1.0)]])
            (out_h, out_w) = (w_bin, h_bin) if swapped else (h_bin, w_bin)

            with subtests.test(f"{label} maps the WOI origin onto its image corner"):
                np.testing.assert_allclose((affine @ origin).flatten(), origins[label], atol=1e-9)

            with subtests.test(f"{label} maps the far WOI corner onto the opposite image corner"):
                np.testing.assert_allclose(
                    (affine @ far).flatten(),
                    np.subtract((out_w - 1, out_h - 1), origins[label]),
                    atol=1e-9,
                )

            with subtests.test(f"{label} composed with its inverse is the identity"):
                round_trip = cam._get_ijcam_to_ijraw() @ affine
                np.testing.assert_allclose(round_trip.M, np.eye(2), atol=1e-9)
                np.testing.assert_allclose(round_trip.b, 0, atol=1e-9)

    def test_parse_averaging(self, camera, subtests):
        """_parse_averaging() resolves the frame count and rejects nonsense."""
        camera.averaging = 3

        with subtests.test("None falls back to the attribute"):
            assert camera._parse_averaging(None) == 3

        with subtests.test("preserve_none keeps None"):
            assert camera._parse_averaging(None, preserve_none=True) is None

        with subtests.test("False is a single frame"):
            assert camera._parse_averaging(False) == 1

        with subtests.test("a count passes through"):
            assert camera._parse_averaging(5) == 5

        with subtests.test("a negative count raises"):
            with pytest.raises(ValueError, match="averaging must be positive"):
                camera._parse_averaging(-1)

    def test_get_dtype(self, camera, subtests):
        """get_dtype() reports a type wide enough for whatever get_image() sums into it."""
        with subtests.test("a single unbinned frame keeps the hardware dtype"):
            assert camera.get_dtype(averaging=1) == camera.dtype
            assert camera.get_dtype(averaging=False) == camera.dtype
            assert camera.get_dtype(averaging=1, binning=(1, 1)) == camera.dtype

        with subtests.test("averaging=None follows the attribute"):
            camera.averaging = None
            assert camera.get_dtype(averaging=None) == camera.get_dtype(averaging=1)
            camera.averaging = 4
            assert camera.get_dtype(averaging=None) == camera.get_dtype(averaging=4)
            camera.averaging = None

        with subtests.test("the dtype holds the largest sum the settings can produce"):
            for averaging, binning in ((1000, (1, 1)), (1, (2, 2)), (4, (2, 2))):
                dtype = camera.get_dtype(averaging=averaging, binning=binning)
                largest = (2**camera.bitdepth - 1) * averaging * binning[0] * binning[1]
                assert np.dtype(dtype).kind == "f" or np.iinfo(dtype).max >= largest

        with subtests.test("hdr returns float whatever else is set"):
            assert camera.get_dtype(hdr=2) is float
            assert camera.get_dtype(averaging=1, binning=(1, 1), hdr=2) is float

        with subtests.test("a negative count raises"):
            with pytest.raises(ValueError, match="averaging must be positive"):
                camera.get_dtype(averaging=-1)

    def test__get_dtype(self, camera, subtests):
        """_get_dtype() adopts the hardware's dtype, or infers one from the bitdepth."""
        (orig_dtype, orig_bitdepth) = (camera.dtype, camera.bitdepth)

        try:
            with subtests.test("supplied test data types the camera without a probe"):
                assert (
                    camera._get_dtype(lambda: camera._get_image_hw_tolerant(timeout_s=1))
                    == orig_dtype
                )

            with subtests.test("a probe result types the camera and is given a timeout"):
                seen = []
                camera._get_image_hw = lambda timeout_s: (
                    seen.append(timeout_s) or np.zeros((4, 4), dtype=np.int16)
                )
                camera.bitdepth = 12
                assert camera._get_dtype() == np.dtype(np.int16)
                assert camera.dtype == np.dtype(np.int16)
                assert seen == [1]

            with subtests.test("a dtype too narrow for the bitdepth warns"):
                camera._get_image_hw = lambda timeout_s: np.zeros((4, 4), dtype=np.uint8)
                with pytest.warns(UserWarning, match="does not conform"):
                    camera._get_dtype()

            for bitdepth, inferred in ((8, np.uint8), (12, np.uint16)):
                camera.bitdepth = bitdepth

                with subtests.test(
                    f"a probe that raises leaves {bitdepth} bits in {inferred.__name__}"
                ):

                    def raising(timeout_s):
                        raise RuntimeError("no hardware")

                    camera._get_image_hw = raising
                    assert camera._get_dtype() == np.dtype(inferred)

                with subtests.test(
                    f"an unusable probe leaves {bitdepth} bits in {inferred.__name__}"
                ):
                    camera._get_image_hw = lambda timeout_s: None
                    assert camera._get_dtype() == np.dtype(inferred)
        finally:
            camera.__dict__.pop("_get_image_hw", None)
            (camera.dtype, camera.bitdepth) = (orig_dtype, orig_bitdepth)

    def test_parse_hdr(self, camera, subtests):
        """_parse_hdr() resolves the exposure count and its base."""
        with subtests.test("preserve_none keeps None"):
            assert camera._parse_hdr(None, preserve_none=True) is None

        with subtests.test("False is a single exposure"):
            assert camera._parse_hdr(False) == (1, 0)

        with subtests.test("a scalar count implies a base of two"):
            assert camera._parse_hdr(3) == (3, 2)

        with subtests.test("a tuple sets count and base"):
            assert camera._parse_hdr((4, 3)) == (4, 3)

    def test_crop_to_woi(self, slm, subtests):
        """Software WOI and binning crop and block-sum the raw frame without overflowing it."""
        cam = SimulatedCamera(slm, resolution=(64, 64), bitdepth=8)
        full = cam.get_image()

        with subtests.test("a window returns exactly that slice of the full frame"):
            cam.set_woi((8, 32, 4, 40))
            np.testing.assert_array_equal(cam.get_image(), full[4:44, 8:40])
            cam.set_woi(None)

        cam.set_binning(2)
        expected = full.reshape(32, 2, 32, 2).sum(axis=(1, 3))

        with subtests.test("each binned pixel is the sum of its block"):
            assert cam.shape == (32, 32)
            np.testing.assert_array_equal(cam.get_image(averaging=False), expected)

        with subtests.test("averaging N binned frames sums to N times the block sum"):
            np.testing.assert_array_equal(cam.get_image(averaging=2), 2 * expected)

        with subtests.test("the stacked path bins identically"):
            stack = cam.get_images(3)
            assert stack.shape == (3, *cam.shape)
            for frame in stack:
                np.testing.assert_array_equal(frame, expected)

        with subtests.test("the binned dtype is set by the block sum, not by hdr"):
            cam12 = SimulatedCamera(slm, resolution=(64, 64), bitdepth=12)
            cam12.set_binning(2)
            for hdr in (None, 3):
                cam12.hdr = hdr
                assert cam12.get_images(2).dtype == np.uint16

    def test_set_exposure(self, slm, caplog, subtests):
        """set_exposure() never asks the hardware for an exposure outside its bounds."""
        cam = SimulatedCamera(slm, resolution=(64, 48), exposure_bounds_s=(1e-3, 1.0))

        with subtests.test(
            "a request outside exposure_bounds_s is clipped to the bound and warned"
        ):
            for request, bound in ((10.0, 1.0), (1e-6, 1e-3)):
                caplog.clear()
                with caplog.at_level(logging.WARNING, logger="slmsuite"):
                    assert cam.set_exposure(request) == bound
                assert cam.get_exposure() == bound
                assert "out of bounds" in caplog.text

    def test_get_image(self, camera, slm, subtests):
        """get_image() returns one transformed frame of camera.shape, optionally summed."""
        img = camera.get_image()

        with subtests.test("the frame matches camera.shape and dtype and becomes last_image"):
            assert img.shape == camera.shape
            assert img.dtype == camera.dtype
            assert camera.last_image is img

        with subtests.test("pixel values are signal within the range the bitdepth allows"):
            assert np.all(img >= 0) and np.all(img <= camera.bitresolution - 1)
            assert np.any(img > 0)

        saved_exposure = camera.exposure_s
        # Low exposure keeps pixels off the rail, where N frames sum to exactly N times one.
        camera.set_exposure(saved_exposure * 0.05)

        try:
            with subtests.test("averaging sums N frames rather than meaning them"):
                one = camera.get_image(averaging=1).astype(float)
                unsaturated = one < (camera.bitresolution - 1) * 0.9
                assert np.any(unsaturated), "expected unsaturated pixels at reduced exposure"
                np.testing.assert_allclose(
                    camera.get_image(averaging=2)[unsaturated], 2 * one[unsaturated], rtol=1e-6
                )

            with subtests.test("averaging=False is a single frame"):
                np.testing.assert_array_equal(
                    camera.get_image(averaging=False), camera.get_image(averaging=1)
                )
        finally:
            camera.set_exposure(saved_exposure)

        with subtests.test("transform=False returns the raw sensor shape, HDR included"):
            rotated = SimulatedCamera(slm, resolution=WIDE, rot="90")
            assert rotated.get_image(hdr=False, transform=False).shape == (100, 200)
            assert rotated.get_image(hdr=2, transform=False).shape == (100, 200)
            assert rotated.get_image(hdr=2).shape == rotated.shape == (200, 100)

    def test_get_images(self, camera, subtests):
        """get_images() stacks raw frames, applying neither averaging nor HDR."""
        count = 3
        dtype = np.dtype(camera.get_dtype(averaging=1, hdr=False))

        with subtests.test("the stack is (count, *shape) of the single-frame dtype"):
            imgs = camera.get_images(count)
            assert imgs.shape == (count, *camera.shape)
            assert imgs.dtype == dtype
            np.testing.assert_array_equal(camera.last_image, imgs[-1])

        with subtests.test("a preallocated buffer is filled in place"):
            out = np.empty((count, *camera.shape), dtype=dtype)
            assert camera.get_images(count, out=out) is out
            assert out.dtype == dtype

        with subtests.test("neither averaging nor hdr widens the stack dtype"):
            camera.averaging = 4
            camera.hdr = 3
            assert camera.get_images(count).dtype == dtype

        with subtests.test("binning does widen it, and still fills a buffer in place"):
            camera.set_binning(2)
            binned_dtype = np.dtype(camera.get_dtype(averaging=1, hdr=False))
            assert camera.get_images(count).dtype == binned_dtype
            out = np.empty((count, *camera.shape), dtype=binned_dtype)
            assert camera.get_images(count, out=out) is out

    def test_get_image_hw_tolerant(self, slm, caplog, subtests):
        """A failed capture is retried up to capture_attempts times before its error escapes."""
        cam = _FlakyCamera(slm, resolution=(64, 48), capture_attempts=3)

        with subtests.test("fewer failures than attempts return the frame, with a warning"):
            cam.failures = 2
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="slmsuite"):
                img = cam._get_image_hw_tolerant(0)
            np.testing.assert_array_equal(img, cam._get_image_hw_tolerant(0))
            assert "failed 2 times" in caplog.text

        with subtests.test("as many failures as attempts re-raise the last error"):
            cam.failures = 3
            with pytest.raises(RuntimeError, match="0 failures left"):
                cam._get_image_hw_tolerant(0)

        with subtests.test("a frame of more than three dimensions raises"):
            cam.frame = np.zeros((2, 48, 64, 3))
            with pytest.raises(ValueError, match="2D or 3D"):
                cam._get_image_hw_tolerant(0)

    def test_input_trigger(self, slm, subtests):
        """A camera without an input trigger says so; under one, a capture is tried once."""
        cam = _FlakyCamera(slm, resolution=(64, 48), capture_attempts=3)

        with subtests.test("the base camera has no input trigger or exposure period"):
            with pytest.raises(NotImplementedError, match="input triggering"):
                cam.set_input_trigger(True)
            with pytest.raises(NotImplementedError, match="exposure timing"):
                cam.get_exposure_period()

        with subtests.test("a failed capture is retried without an input trigger"):
            for capture in (cam.get_image, lambda: cam.get_images(2)):
                cam.failures = 1
                capture()
                assert cam.failures == 0

        with subtests.test("under an input trigger a failed capture raises at once"):
            cam._input_trigger = True
            for capture in (cam.get_image, lambda: cam.get_images(2)):
                cam.failures = 2
                with pytest.raises(RuntimeError, match="1 failures left"):
                    capture()
                assert cam.failures == 1

    def test_get_image_hdr_analysis(self, subtests):
        """get_image_hdr_analysis() recovers the base exposure from a stack of doublings."""
        base = np.linspace(0, 200, 100).reshape(10, 10)
        imgs = np.array([np.minimum(base * 2**i, 255) for i in range(3)], dtype=np.uint8)

        with subtests.test("the stitch is the base exposure, to within quantization"):
            stitched = Camera.get_image_hdr_analysis(imgs, overexposure_threshold=200)
            assert stitched.shape == (10, 10)
            assert np.all(np.abs(stitched - base) < 1)

        with subtests.test("explicit exposure times match the implied powers of the base"):
            np.testing.assert_allclose(
                Camera.get_image_hdr_analysis(
                    imgs, overexposure_threshold=200, exposure_power=[1.0, 2.0, 4.0]
                ),
                stitched,
            )

        with subtests.test("exposure times that are all zero raise"):
            with pytest.raises(ValueError, match="cannot all be non-positive"):
                Camera.get_image_hdr_analysis(imgs, exposure_power=[0, 0, 0])

    def test_get_image_hdr(self, camera, monkeypatch, caplog, subtests):
        """get_image_hdr() stitches exposures, and hands back the stack when asked."""
        with subtests.test("the stitch is one float frame of the camera's shape"):
            hdr = camera.get_image_hdr(exposures=2)
            assert hdr.shape == camera.shape
            assert np.issubdtype(hdr.dtype, np.floating)

        with subtests.test("return_raw hands back the stack and its exposure times"):
            (raw, times) = camera.get_image_hdr(exposures=3, return_raw=True)
            assert raw.shape == (3, *camera.shape)
            assert len(times) == 3

        with subtests.test("a saturated shortest exposure is reported"):
            full_scale = camera.bitresolution - camera.bitresolution // 2**camera.bitdepth
            monkeypatch.setattr(
                camera, "get_image", lambda *args, **kwargs: np.full(camera.shape, full_scale)
            )
            with caplog.at_level(logging.WARNING):
                camera.get_image_hdr(exposures=2)
            assert "overexposed" in caplog.text

    @pytest.mark.gpu
    def test_get_image_hdr_gpu(self):
        """get=False stitches on the device."""
        import cupy as cp

        device = SimulatedCamera(SimulatedSLM((32, 32), gpu=True), resolution=(32, 32))
        assert isinstance(device.get_image_hdr(exposures=2, get=False), cp.ndarray)
        device.close()

    def test_info(self, camera):
        """info() lists the cameras this class can find, empty where unsupported."""
        assert isinstance(camera.info(verbose=False), list)

    def test_selftest(self, camera, slm, subtests):
        """test() drives exposure, capture, averaging, HDR and info; a sensor that windows or
        bins in hardware also gets set_woi and set_binning."""
        assert camera.test() is True

        with subtests.test("a failing test() still restores the capture settings"):
            camera.averaging = 7
            camera.hdr = 3
            camera.flush = lambda *args, **kwargs: 1 / 0

            try:
                with pytest.raises(AssertionError, match="flush"):
                    camera.test()
            finally:
                del camera.flush

            assert (camera.averaging, camera.hdr) == (7, 3)

        for label, kwargs, binning in (
            ("software binning", {}, 2),
            ("a rotated non-square sensor", {"rot": "90"}, None),
            ("both at once", {"rot": "270", "fliplr": True}, (2, 4)),
        ):
            with subtests.test(f"test() holds under {label}"):
                cam = SimulatedCamera(slm, resolution=WIDE, **kwargs)
                if binning is not None:
                    cam.set_binning(binning)
                    assert cam._software_binning, "SimulatedCamera must bin in software."
                assert cam.test() is True

    def test_plot_aspect(self, mpl_test):
        """Rectangular camera pixels are drawn at their physical aspect ratio."""
        cam = SimulatedCamera(SimulatedSLM((32, 32)), resolution=(32, 24), pitch_um=(5, 10))
        assert cam.plot(image=np.zeros(cam.shape), cbar=False).get_aspect() == pytest.approx(2)

    def test_plot(self, camera, mpl_test, subtests):
        """plot() renders the given array and applies titles, limits, labels, and a colorbar."""
        plt = mpl_test
        img = np.zeros(camera.shape, dtype=camera.dtype)

        # _plot() draws into an open figure if there is one, so each case closes its own.
        with subtests.test("the plotted array is the given image, under the given title"):
            ax = camera.plot(image=img, title="MyTitle")
            assert ax.get_images()[0].get_array().shape == camera.shape
            assert ax.get_title() == "MyTitle"
            plt.close("all")

        with subtests.test("image=False renders last_image"):
            camera.get_image()
            stored_shape = camera.last_image.shape
            ax = camera.plot(image=False)
            assert ax.get_images()[0].get_array().shape == stored_shape
            plt.close("all")

        with subtests.test("colorbar drawn only when requested"):
            ax = camera.plot(image=img, cbar=True)
            assert len(ax.child_axes) == 1
            plt.close("all")
            ax = camera.plot(image=img, cbar=False)
            assert len(ax.child_axes) == 0
            plt.close("all")

        with subtests.test("supplied ax is drawn upon without a colorbar"):
            (fig, given) = plt.subplots()
            ax = camera.plot(image=img, ax=given, cbar=True)
            assert ax is given
            assert len(fig.axes) == 1
            plt.close("all")

        with subtests.test("scalar limits scale the view about its center"):
            ax = camera.plot(image=img)
            (xlim, ylim) = (ax.get_xlim(), ax.get_ylim())
            plt.close("all")

            for factor in (1, 0.5):
                ax = camera.plot(image=img, limits=factor)
                for lim, scaled in zip((xlim, ylim), (ax.get_xlim(), ax.get_ylim())):
                    center = np.mean(lim)
                    np.testing.assert_allclose(scaled, center + np.subtract(lim, center) * factor)
                plt.close("all")

        with subtests.test("2x2 limits are applied directly"):
            ax = camera.plot(image=img, limits=[[10, 50], [20, 40]])
            np.testing.assert_allclose(ax.get_xlim(), (10, 50))
            np.testing.assert_allclose(ax.get_ylim(), (20, 40))
            plt.close("all")

        with subtests.test("limits of any other shape raise"):
            with pytest.raises(ValueError, match="not recognized"):
                camera.plot(image=img, limits=[1, 2, 3])
            plt.close("all")

        with subtests.test("labels applied only when the image fills the camera"):
            ax = camera.plot(image=img)
            assert ax.get_xlabel() == "Camera $i$ [pix]"
            assert ax.get_ylabel() == "Camera $j$ [pix]"
            plt.close("all")
            ax = camera.plot(image=img[::2, ::2])
            assert ax.get_xlabel() == "" and ax.get_ylabel() == ""
            plt.close("all")

        with subtests.test("the image is rendered with the default colormap and full scaling"):
            ax = camera.plot(image=np.arange(img.size).reshape(img.shape) % 251)
            im = ax.get_images()[0]
            assert im.get_cmap().name == plt.rcParams["image.cmap"]
            np.testing.assert_allclose(im.get_clim(), (0, 250))
            plt.close("all")

    def test_autoexpose(self, camera, monkeypatch, subtests):
        """autoexpose() converges on one exposure and pins the image to set_fraction."""
        with subtests.test("the result does not depend on the starting exposure"):
            camera.set_exposure(0.01)
            from_low = camera.autoexpose(verbose=False)
            camera.set_exposure(1)
            assert camera.autoexpose(verbose=False) == pytest.approx(from_low, rel=0.15)

        with subtests.test("set_fraction is the fraction of the range the image reaches"):
            camera.set_exposure(0.01)
            camera.autoexpose(set_fraction=0.3, verbose=False)
            peak = np.max(camera.get_image())
            assert peak == pytest.approx(0.3 * camera.bitresolution, rel=0.2)

        with subtests.test("wider caller bounds never exceed the camera's own"):
            written = []
            write = camera._set_exposure_hw

            def record(e):
                return (written.append(e), write(e))[1]

            monkeypatch.setattr(camera, "_set_exposure_hw", record)
            monkeypatch.setattr(camera, "exposure_bounds_s", (1e-3, 1e-2))
            for bounds, metric in (((1e-6, 10), 0.0), ((1e-6, 1e-4), 1e9)):
                camera.set_exposure(5e-3)
                written.clear()
                camera.autoexpose(
                    exposure_bounds_s=bounds, metric=lambda _, metric=metric: metric, verbose=False
                )
                assert 1e-3 <= min(written) and max(written) <= 1e-2, bounds

    def test_autofocus(self, camera, slm, monkeypatch, subtests):
        """autofocus() recovers a known Zernike defocus and leaves the caller's sweep alone."""
        slm.set_source_analytic()

        fs = FourierSLM(camera, slm)
        fs.fourier_calibrate(array_pitch=10)

        defocus = 1
        slm.source["phase_sim"] = zernike(slm, 4, -defocus, use_mask=False)

        with subtests.test("the recovered defocus cancels the applied one"):
            assert camera.autofocus(set_z=slm) == pytest.approx(defocus, rel=0.25)

        with subtests.test("set_z must be a function or an SLM"):
            with pytest.raises(ValueError, match="set_z must be"):
                camera.autofocus(set_z="not_callable")

        with subtests.test("an SLM displaying its frame memory has no phase to focus"):
            monkeypatch.setattr(slm, "_memory_displayed", True)
            with pytest.raises(ValueError, match="undefined"):
                camera.autofocus(set_z=slm)
            monkeypatch.setattr(slm, "_memory_displayed", False)

        for range_z in ([-1.0, -0.5, 0.0, 0.5, 1.0], np.array([-1, 0, 1])):
            with subtests.test(f"a {type(range_z).__name__} range_z is not mutated"):
                before = np.copy(range_z)
                camera.autofocus(set_z=slm, get_z=0.5, range_z=range_z, verbose=False)
                assert np.array_equal(range_z, before)

        with subtests.test("a custom metric is followed to its own peak"):
            stage = {"z": 0.0}
            peak = 0.37  # Off the 0.2-spaced sweep, so only the fit can land on it.

            def set_z(z):
                stage["z"] = z

            def peaked(_image):
                return 1.0 / (1.0 + ((stage["z"] - peak) / 0.3) ** 2)

            found = camera.autofocus(set_z, get_z=0.0, range_z=1.0, metric=peaked, plot=True)
            assert found == pytest.approx(peak, abs=1e-3)
            assert found not in np.linspace(-1, 1, 11), "the fit interpolates between samples"
            assert stage["z"] == pytest.approx(found), "the stage is left at the optimum"

        with subtests.test("a stage that never moves leaves nothing to fit"):

            def jammed(_z):
                raise RuntimeError("stage jammed")

            with pytest.raises(RuntimeError, match="no valid images"):
                camera.autofocus(jammed, get_z=0.0, range_z=1.0)

        with subtests.test("an slm outside its aperture keeps the pattern it displayed"):
            cropped = SimulatedSLM((64, 64), gpu=False)
            cropped.set_aperture(radius=0.3, units="frac")
            cropped.source["phase"] = np.ones(cropped.shape)
            cropped.set_phase(np.zeros(cropped.shape), phase_correct=True)
            camera.autofocus(cropped, range_z=0.5, metric=lambda _image: 1.0)
            outside = ~as_numpy(cropped.aperture_mask).astype(bool)
            assert np.allclose(as_numpy(cropped.phase)[outside], 0)
            cropped.close()

        with subtests.test("an interrupt during the fit is not swallowed"):

            def interrupt(*args, **kwargs):
                raise KeyboardInterrupt

            monkeypatch.setattr(camera_module, "curve_fit", interrupt)
            with pytest.raises(KeyboardInterrupt):
                camera.autofocus(set_z, get_z=0.0, range_z=1.0, metric=peaked)

    @pytest.mark.parametrize(
        "driver", driver_classes(Camera), ids=lambda cls: cls.__module__.rsplit(".", 1)[-1]
    )
    def test_driver_is_concrete(self, driver):
        """Every shipped camera driver implements the whole abstract interface."""
        assert not driver.__abstractmethods__, (
            f"{driver.__module__}.{driver.__name__} leaves "
            f"{sorted(driver.__abstractmethods__)} abstract, so it cannot be instantiated."
        )


class _FakeNodes:
    """GenICam nodes, made as they are named, logging what is written to them."""

    class Node:
        def __init__(self, log, name):
            (self.log, self.name) = (log, name)
            (self.value, self.low, self.high, self.access) = (0, 0, 2**31, "RW")

        def GetAccessMode(self):
            return self.access

        def GetValue(self):
            return self.value

        def GetMin(self):
            return self.low

        def GetMax(self):
            return self.high

        def GetInc(self):
            return 1

        def ToString(self):
            return str(self.value).rsplit("_", 1)[-1]

        def SetValue(self, value):
            if self.access != "RW":
                raise _FakeSpin.SpinnakerException(f"{self.name} is not writable")
            self.value = value
            self.log.append((self.name, value))

    def __init__(self, log):
        self.log = log
        self.nodes = {}

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return self.nodes.setdefault(name, self.Node(self.log, name))


class _FakeSpinCamera(_FakeNodes):
    """A PySpin camera: its nodes, and frames which carry their count (modulo 256) as level."""

    def __init__(self):
        super().__init__([])
        self.TLStream = _FakeNodes(self.log)
        self.TLStream.StreamBufferCountManual.high = 5000
        self.TriggerSoftware = types.SimpleNamespace(Execute=self.expose)
        self.streaming = False
        self.frames = []
        self.exposed = 0
        self.waits = []
        self.endless = False
        values = {"WidthMax": 256, "HeightMax": 64, "BinningHorizontal": 1, "BinningVertical": 1}
        values.update({"DeviceSerialNumber": "fake", "AcquisitionResultingFrameRate": 400.0})
        values.update({"AcquisitionFrameRateEnable": True, "LineInverter": True})
        values.update({"Width": 256, "Height": 64, "ExposureTime": 100.0})
        for name, value in values.items():
            getattr(self, name).value = value
        (self.ExposureTime.low, self.TriggerDelay.low) = (29.0, 53.0)

    def Init(self):
        pass

    def GetNodeMap(self):
        return types.SimpleNamespace(GetNode=lambda name: getattr(self, name))

    GetTLDeviceNodeMap = GetNodeMap

    def IsStreaming(self):
        return self.streaming

    def BeginAcquisition(self):
        self.streaming = True
        self.log.append(("BeginAcquisition", None))

    def EndAcquisition(self):
        self.streaming = False
        self.frames.clear()
        self.log.append(("EndAcquisition", None))

    def expose(self, count=1, lost=False, incomplete=False):
        """Expose ``count`` frames; a lost one never reaches the stream."""
        mono8 = self.PixelFormat.value == "PixelFormat_Mono8"
        shift = 0 if mono8 else 16 - int(self.AdcBitDepth.ToString()[3:])
        for _ in range(count):
            self.exposed += 1
            image = np.full(
                (self.Height.value, self.Width.value),
                (self.exposed % 256) << shift,
                dtype=np.uint8 if mono8 else np.uint16,
            )
            if not lost:
                self.frames.append((self.exposed, image, incomplete))

    def GetNextImage(self, timeout_ms):
        self.waits.append(timeout_ms)
        if self.endless:
            self.expose()
        if not self.frames:
            raise _FakeSpin.SpinnakerException("timeout")
        (count, image, incomplete) = self.frames.pop(0)
        return types.SimpleNamespace(
            IsIncomplete=lambda: incomplete,
            GetImageStatus=lambda: 9,
            GetNDArray=lambda: image,
            GetFrameID=lambda: count,
            Release=lambda: None,
        )


class _FakeSpin:
    """PySpin over one :class:`_FakeSpinCamera`: an enumeration value is its own name."""

    RW = "RW"
    CStringPtr = CIntegerPtr = staticmethod(lambda node: node)
    IsReadable = IsWritable = staticmethod(lambda node: True)

    class SpinnakerException(Exception):
        pass

    def __init__(self, camera):
        cameras = types.SimpleNamespace(
            GetSize=lambda: 1, GetByIndex=lambda index: camera, Clear=lambda: None
        )
        sdk = types.SimpleNamespace(GetCameras=lambda: cameras)
        self.System = types.SimpleNamespace(GetInstance=lambda: sdk)

    def __getattr__(self, name):
        if name.startswith(("__", "TriggerSource_Line9")):
            raise AttributeError(name)
        return name


class TestFLIR:
    """Tests for the FLIR driver against fake PySpin nodes and frames."""

    @pytest.fixture
    def flir(self, monkeypatch):
        from slmsuite.hardware.cameras import flir

        fake = _FakeSpinCamera()
        monkeypatch.setattr(flir, "PySpin", _FakeSpin(fake))
        monkeypatch.setattr(flir.FLIR, "sdk", None)
        cam = flir.FLIR()
        del fake.log[:], fake.waits[:]
        return (cam, fake)

    @staticmethod
    def _levels(images):
        """The count which each image of a stack carries."""
        assert np.all(images == images[..., :1, :1])
        return images[..., 0, 0].tolist()

    def test_init(self, flir, subtests):
        """The camera opens software-triggered, 12-bit, with a stream sized to its frame."""
        (cam, fake) = flir

        with subtests.test("a capture requests its own frame"):
            assert cam.shape == (64, 256) and cam.bitdepth == 12 and cam.dtype == np.uint16
            exposed = fake.exposed
            assert self._levels(cam.get_image()) == exposed + 1 == fake.exposed

        with subtests.test("the frame rate limiter is off while triggered"):
            assert fake.TriggerMode.value == "TriggerMode_On"
            assert fake.AcquisitionFrameRateEnable.value is False

        with subtests.test("it is on, at the maximum rate, for a free-running camera"):
            fake.TriggerMode.value = "TriggerMode_Off"
            fake.AcquisitionFrameRate.high = 222.0
            cam._configure_frame_rate()
            assert fake.AcquisitionFrameRateEnable.value is True
            assert fake.AcquisitionFrameRate.value == 222.0
            fake.TriggerMode.value = "TriggerMode_On"
            cam._configure_frame_rate()
            assert fake.AcquisitionFrameRateEnable.value is False

        with subtests.test("the stream delivers oldest first, from a fixed amount of memory"):
            stream = fake.TLStream
            assert stream.StreamBufferHandlingMode.value == "StreamBufferHandlingMode_OldestFirst"
            assert stream.StreamBufferCountMode.value == "StreamBufferCountMode_Manual"
            assert stream.StreamBufferCountManual.value == 2**26 // (2 * 64 * 256) == 2048

    def test_stream_buffers(self, flir, subtests):
        """The stream's buffer count follows the frame size, within the SDK's bounds."""
        (cam, fake) = flir
        count = fake.TLStream.StreamBufferCountManual

        with subtests.test("a smaller window holds more frames, up to the stream's limit"):
            cam.set_woi((0, 128, 0, 32))
            assert (fake.Width.value, fake.Height.value) == (128, 32)
            assert count.value == count.high == 5000
            assert fake.streaming and fake.log[-1] == ("BeginAcquisition", None)
            assert fake.log.index(("StreamBufferCountManual", 5000)) < len(fake.log) - 1

        with subtests.test("a large frame keeps the SDK's default count"):
            (fake.Width.value, fake.Height.value) = (5320, 3032)
            cam._configure_stream_buffers()
            assert count.value == 10

        with subtests.test("a camera without the nodes is left as it is"):
            count.access = "RO"
            cam._configure_stream_buffers()
            assert count.value == 10

    def test_set_adc_bitdepth(self, flir, subtests):
        """The digitization and the pixel format change together, with bitdepth and dtype."""
        (cam, fake) = flir

        def state():
            return (
                fake.PixelFormat.value[12:],
                fake.AdcBitDepth.value[12:],
                cam.get_adc_bitdepth(),
                cam.bitdepth,
                cam.dtype,
                cam.bitresolution,
            )

        for args, expected in (
            ((8,), ("Mono8", "Bit8", 8, 8, np.uint8, 256)),
            ((12, 8), ("Mono8", "Bit12", 12, 8, np.uint8, 256)),
            ((10, 8), ("Mono8", "Bit10", 10, 8, np.uint8, 256)),
            ((10,), ("Mono16", "Bit10", 10, 10, np.uint16, 1024)),
            ((12,), ("Mono16", "Bit12", 12, 12, np.uint16, 4096)),
        ):
            with subtests.test(f"set_adc_bitdepth{args}"):
                del fake.log[:]
                cam.set_adc_bitdepth(*args)
                assert state() == expected
                assert fake.log[0] == ("EndAcquisition", None)
                assert fake.log[-1] == ("BeginAcquisition", None) and fake.streaming
                frame_bytes = 64 * 256 * cam.dtype.itemsize
                assert ("StreamBufferCountManual", 2**26 // frame_bytes) in fake.log
                image = cam.get_image()
                assert image.dtype == cam.dtype and self._levels(image) == fake.exposed

        with subtests.test("unsupported depths leave the camera alone"):
            del fake.log[:]
            for args in ((14,), (8, 12), (12, 10), (9,)):
                with pytest.raises(ValueError, match="Unsupported bitdepth"):
                    cam.set_adc_bitdepth(*args)
            assert not fake.log and cam.bitdepth == 12

        with subtests.test("a free-running camera takes the new format's maximum rate"):
            fake.TriggerMode.value = "TriggerMode_Off"
            fake.AcquisitionFrameRate.high = 111.0
            cam.set_adc_bitdepth(8)
            assert fake.AcquisitionFrameRate.value == 111.0
            fake.TriggerMode.value = "TriggerMode_On"

        with subtests.test("acquisition restarts after a refused format"):
            fake.AdcBitDepth.access = "RO"
            with pytest.raises(_FakeSpin.SpinnakerException):
                cam.set_adc_bitdepth(8)
            assert fake.streaming

    def test_set_input_trigger(self, flir, subtests):
        """The input trigger is one line's edge; turning it off restores the software trigger."""
        (cam, fake) = flir

        with subtests.test("an unknown edge or line raises before the camera is touched"):
            with pytest.raises(ValueError, match="edge"):
                cam.set_input_trigger(True, edge="both")
            with pytest.raises(ValueError, match="line"):
                cam.set_input_trigger(True, line="Line9")
            assert not fake.log

        with subtests.test("the line, edge, delay and overlap are set with the trigger off"):
            cam.set_input_trigger(True, delay_s=200e-6, overlap=True)
            assert fake.log == [
                ("EndAcquisition", None),
                ("TriggerMode", "TriggerMode_Off"),
                ("TriggerSource", "TriggerSource_Line2"),
                ("TriggerActivation", "TriggerActivation_RisingEdge"),
                ("LineSelector", "LineSelector_Line2"),
                ("LineMode", "LineMode_Input"),
                ("LineInverter", False),
                ("TriggerOverlap", "TriggerOverlap_ReadOut"),
                ("TriggerDelay", 200.0),
                ("TriggerMode", "TriggerMode_On"),
                ("AcquisitionFrameRateEnable", False),
                ("BeginAcquisition", None),
            ]

        with subtests.test("triggered frames are read without a software trigger"):
            fake.expose(2)
            exposed = fake.exposed
            assert self._levels(cam.get_images(2)) == [exposed - 1, exposed]
            assert fake.exposed == exposed

        with subtests.test("a window change leaves the limiter off"):
            fake.AcquisitionFrameRateEnable.value = True
            cam.set_woi((0, 128, 0, 32))
            assert fake.AcquisitionFrameRateEnable.value is False

        with subtests.test("another line and edge, with the delay raised to the shortest"):
            fake.LineMode.access = "RO"
            del fake.log[:]
            cam.set_input_trigger(True, line="Line3", edge="falling")
            written = dict(fake.log)
            assert written["TriggerSource"] == "TriggerSource_Line3"
            assert written["LineSelector"] == "LineSelector_Line3"
            assert written["TriggerActivation"] == "TriggerActivation_FallingEdge"
            assert written["TriggerOverlap"] == "TriggerOverlap_Off"
            assert written["TriggerDelay"] == 53.0 and "LineMode" not in written

        with subtests.test("off restores the software trigger"):
            del fake.log[:]
            cam.set_input_trigger(False, delay_s=1, overlap=True)
            assert fake.log == [
                ("EndAcquisition", None),
                ("TriggerMode", "TriggerMode_Off"),
                ("TriggerSource", "TriggerSource_Software"),
                ("TriggerOverlap", "TriggerOverlap_Off"),
                ("TriggerDelay", 53.0),
                ("TriggerMode", "TriggerMode_On"),
                ("AcquisitionFrameRateEnable", False),
                ("BeginAcquisition", None),
            ]
            exposed = fake.exposed
            assert self._levels(cam.get_image()) == exposed + 1

        with subtests.test("acquisition restarts after a refused node"):
            fake.TriggerDelay.access = "RO"
            with pytest.raises(_FakeSpin.SpinnakerException):
                cam.set_input_trigger(True)
            assert fake.streaming

    def test_get_exposure_period(self, flir):
        """The exposure period is the camera's period, or its delay and exposure, with a margin."""
        (cam, fake) = flir
        assert cam.get_exposure_period() == pytest.approx(1 / 400 / 0.95)
        (fake.TriggerDelay.value, fake.ExposureTime.value) = (200.0, 3000.0)
        assert cam.get_exposure_period() == pytest.approx(3200e-6 / 0.95)

    def test_triggered_stack(self, flir, subtests):
        """A triggered stack is consecutive frames, read once; a gap raises."""
        (cam, fake) = flir
        cam.set_input_trigger(True)

        def fails(match, waits):
            del fake.waits[:]
            with pytest.raises(RuntimeError, match=match):
                cam.get_images(3)
            assert len(fake.waits) == waits
            fake.frames.clear()

        with subtests.test("the frames return in order, into a buffer if given"):
            fake.expose(5)
            out = np.empty((3, 64, 256), dtype=np.uint16)
            assert cam.get_images(3, out=out) is out
            assert self._levels(out) == [fake.exposed - 4, fake.exposed - 3, fake.exposed - 2]
            assert self._levels(cam.get_images(2)) == [fake.exposed - 1, fake.exposed]

        with subtests.test("a frame which never arrives raises after one wait for it"):
            fake.expose(2)
            fails("Image 2 of 3", waits=3)
            del fake.waits[:]
            with pytest.raises(RuntimeError, match="timeout"):
                cam.get_image()
            assert len(fake.waits) == 1

        with subtests.test("a frame which the stream lost raises"):
            fake.expose(1)
            fake.expose(2, lost=True)
            fake.expose(2)
            fails("Image 1 of 3 follows 2 lost frames", waits=2)

        with subtests.test("an incomplete frame raises"):
            fake.expose(1)
            fake.expose(1, incomplete=True)
            fails("Image 1 of 3: Image incomplete", waits=2)

        with subtests.test("a software-triggered stack retries a frame, not the stack"):
            cam.set_input_trigger(False)
            spoiled = iter([False, True, False])
            fake.TriggerSoftware.Execute = lambda: fake.expose(incomplete=next(spoiled))
            del fake.waits[:]
            assert cam.get_images(2).shape == (2, 64, 256)
            assert len(fake.waits) == 3

    def test_flush(self, flir, subtests):
        """A flush discards what an input trigger delivered; a software trigger has nothing."""
        (cam, fake) = flir

        with subtests.test("a software-triggered camera has no frames to flush"):
            cam.flush()
            assert not fake.waits

        with subtests.test("a free-running camera cycles two frames"):
            cam._trigger_is_software = False
            fake.expose(3)
            cam.flush()
            assert len(fake.waits) == 2 and len(fake.frames) == 1
            fake.frames.clear()

        cam.set_input_trigger(True)
        wait_ms = int(np.ceil(1e3 / 400 / 0.95))

        with subtests.test("triggered frames are discarded until a frame time passes empty"):
            fake.expose(3)
            del fake.waits[:]
            cam.flush()
            assert fake.waits == [wait_ms] * 4 and not fake.frames
            fake.expose(1)
            assert self._levels(cam.get_image()) == fake.exposed

        with subtests.test("a camera which keeps delivering is flushed for the timeout only"):
            fake.endless = True
            del fake.waits[:]
            cam.flush(timeout_s=0.05)
            assert len(fake.waits) > 1
