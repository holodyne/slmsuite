"""
Unit tests for slmsuite.holography.toolbox module.
"""

import logging

import numpy as np
import pytest
from scipy.spatial import distance

from slmsuite.holography import toolbox
from slmsuite.holography.toolbox import *
from slmsuite.holography.toolbox import phase
from slmsuite.misc.xp import as_numpy


@pytest.fixture
def normalized_grid():
    """A grid of typical SLM coordinates, in wavelengths."""
    x = np.linspace(-500, 500, 256)
    return tuple(np.meshgrid(x, x))


def test_convert_vector(slm, camera, fourierslm_calibrated, subtests, caplog):
    """Test convert_vector's unit conversions."""
    vec = np.array([[0.1], [-0.2]])
    hw = {"hardware": slm}
    knm_shape = (256, 512)
    (height, width) = slm.shape

    with subtests.test("an unrecognized unit raises"):
        with pytest.raises(ValueError, match="not recognized"):
            convert_vector((0, 0), from_units="bogus", to_units="norm")
        with pytest.raises(ValueError, match="not recognized"):
            convert_vector((0, 0), from_units="norm", to_units="bogus")

    with subtests.test("every unit is its own identity"):
        for unit in toolbox.BLAZE_UNITS:
            np.testing.assert_allclose(convert_vector(vec, unit, unit), vec, err_msg=unit)

    with subtests.test("input is cleaned into (2, N) columns"):
        for inp in [(1, 2), [1, 2], np.array([1.0, 2.0]), np.array([[1.0, 2.0]])]:
            np.testing.assert_allclose(convert_vector(inp), [[1.0], [2.0]])
        batch = np.array([[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]])
        np.testing.assert_allclose(convert_vector(batch, "norm", "mrad"), batch * 1000)

    with subtests.test("norm, kxy and rad are one unit under three names"):
        for a, b in [("norm", "kxy"), ("kxy", "rad"), ("rad", "norm")]:
            np.testing.assert_allclose(convert_vector(vec, a, b), vec)

    with subtests.test("angle units are exact multiples of the paraxial radian"):
        np.testing.assert_allclose(convert_vector(vec, "norm", "mrad"), vec * 1000)
        np.testing.assert_allclose(convert_vector(vec, "norm", "deg"), vec * 180 / np.pi)
        np.testing.assert_allclose(convert_vector(vec * 1000, "mrad", "deg"), vec * 180 / np.pi)

    # The blaze this vector describes, against which the grating units are measured.
    ramp = as_numpy(phase.blaze(slm, (vec[0, 0], vec[1, 0])))
    cycles = np.array(
        [
            [(ramp[0, -1] - ramp[0, 0]) / (width - 1)],
            [(ramp[-1, 0] - ramp[0, 0]) / (height - 1)],
        ]
    ) / (2 * np.pi)

    with subtests.test("freq is the blaze's phase cycles per pixel"):
        # An SLM stores its grid in float32, hence the tolerance here and below.
        np.testing.assert_allclose(convert_vector(vec, "norm", "freq", **hw), cycles, rtol=1e-6)

    with subtests.test("lpmm is the blaze's phase cycles per millimeter"):
        per_mm = cycles * 1000 / toolbox.format_2vectors(slm.pitch_um)
        np.testing.assert_allclose(convert_vector(vec, "norm", "lpmm", **hw), per_mm, rtol=1e-6)

    shape_xy = np.array([[knm_shape[1]], [knm_shape[0]]], dtype=float)

    with subtests.test("knm is the freq grating's DFT bin, offset to the shape's center"):
        freq = convert_vector(vec, "norm", "freq", **hw)
        np.testing.assert_allclose(
            convert_vector(vec, "norm", ("knm", knm_shape), **hw), freq * shape_xy + shape_xy / 2
        )

    with subtests.test("an unblazed beam sits at the knm origin, shape/2"):
        np.testing.assert_allclose(
            convert_vector((0, 0), "norm", ("knm", knm_shape), **hw), shape_xy / 2
        )
        np.testing.assert_allclose(
            convert_vector((0, 0), "norm", "knm", **hw), [[width / 2], [height / 2]]
        )

    with subtests.test("zernike gives the tilt weights that rebuild the blaze"):
        coeff = convert_vector(vec, "norm", "zernike", **hw)
        tilt = phase.zernike_sum(
            slm, indices=(2, 1), weights=(coeff[0, 0], coeff[1, 0]), use_mask=False
        )
        np.testing.assert_allclose(as_numpy(tilt), ramp, rtol=1e-5, atol=1e-3)

    with subtests.test("every unit inverts back to norm"):
        for unit in [
            "kxy",
            "rad",
            "mrad",
            "deg",
            "freq",
            "lpmm",
            "zernike",
            "knm",
            ("knm", knm_shape),
        ]:
            roundtrip = convert_vector(convert_vector(vec, "norm", unit, **hw), unit, "norm", **hw)
            np.testing.assert_allclose(roundtrip, vec, err_msg=str(unit))

    with subtests.test("('knm', shape) units convert between two grids"):
        (here, other) = (("knm", knm_shape), ("knm", (128, 1024)))
        other_xy = np.array([[1024], [128]], dtype=float)
        knm = convert_vector(vec, "norm", here, **hw)
        np.testing.assert_allclose(
            convert_vector(knm, here, other, **hw),
            (knm - shape_xy / 2) / shape_xy * other_xy + other_xy / 2,
        )
        np.testing.assert_allclose(convert_vector(knm, here, here), knm)

    with subtests.test("anything but a unit name or ('knm', shape) raises"):
        for bad in (None, 5, knm_shape, np.array(knm_shape), ("ij", knm_shape)):
            with pytest.raises(ValueError, match="not recognized"):
                convert_vector(vec, "norm", bad, **hw)

    with subtests.test("shape= warns and names the knm grid"):
        with pytest.warns(UserWarning, match="deprecated"):
            knm = convert_vector(vec, "norm", "knm", shape=knm_shape, **hw)
        np.testing.assert_allclose(knm, convert_vector(vec, "norm", ("knm", knm_shape), **hw))

    with subtests.test("mag_um is the camera distance in um divided by the magnification"):
        fs = fourierslm_calibrated
        (mag, fs.mag) = (fs.mag, 4.0)
        try:
            v = np.array([[0.01], [-0.02]])
            experiment = convert_vector(v, "norm", "mag_um", hardware=fs)
            np.testing.assert_allclose(
                experiment, convert_vector(v, "norm", "um", hardware=fs) / 4.0
            )
            np.testing.assert_allclose(convert_vector(experiment, "mag_um", "norm", hardware=fs), v)
        finally:
            fs.mag = mag

    with subtests.test("mag_um keeps a beam's rayleigh range pi w^2 / wavelength"):
        fs = fourierslm_calibrated
        (mag, fs.mag) = (fs.mag, 4.0)
        try:
            w = 40.0
            beam = np.array([[w], [0.0], [np.pi * w**2 / fs.slm.wav_um]])
            experiment = convert_vector(beam, "um", "mag_um", hardware=fs)
            assert experiment[2, 0] == pytest.approx(np.pi * experiment[0, 0] ** 2 / fs.slm.wav_um)
            np.testing.assert_allclose(
                convert_vector(experiment, "mag_um", "um", hardware=fs), beam
            )
        finally:
            fs.mag = mag

    with subtests.test("the z component carries focal power, untouched by the xy scaling"):
        vec_3d = np.array([[0.1], [-0.2], [0.5]])
        np.testing.assert_allclose(
            convert_vector(vec_3d, "norm", "mrad"), [[100.0], [-200.0], [0.5]]
        )
        assert convert_vector(np.hstack((vec_3d, vec_3d)), "norm", "mrad").shape == (3, 2)

    with subtests.test("a unit needing an SLM warns and returns nan without one"):
        for unit in ["freq", "lpmm", "knm", "zernike"]:
            with caplog.at_level(logging.WARNING, logger="slmsuite"):
                caplog.clear()
                result = convert_vector(vec, from_units=unit, to_units="norm")
            assert any(r.levelno == logging.WARNING for r in caplog.records), unit
            assert np.all(np.isnan(result)), unit

    with subtests.test("a camera unit warns and returns nan without a CameraSLM"):
        for unit in ["ij", "um"]:
            with caplog.at_level(logging.WARNING, logger="slmsuite"):
                caplog.clear()
                result = convert_vector(vec, from_units=unit, to_units="norm")
            assert any("CameraSLM" in r.getMessage() for r in caplog.records), unit
            assert np.all(np.isnan(result)), unit

    camera.set_binning(2)
    camera.set_woi((10, 100, 20, 80))
    ij = np.array([[5.0], [7.0]])

    with subtests.test("ij and ijraw differ by the camera's own sensor affine"):
        raw = convert_vector(ij, "ij", "ijraw", hardware=camera)
        np.testing.assert_allclose(raw, camera._get_ijcam_to_ijraw() @ ij)
        np.testing.assert_allclose(convert_vector(raw, "ijraw", "ij", hardware=camera), ij)

    with subtests.test("ijraw depth scales by the isotropic binning"):
        ij_3d = np.array([[5.0], [7.0], [0.5]])
        raw_3d = convert_vector(ij_3d, "ij", "ijraw", hardware=camera)
        scale = np.sqrt(np.abs(camera._get_ijcam_to_ijraw().det()))
        np.testing.assert_allclose(raw_3d[2, 0], ij_3d[2, 0] * scale)
        np.testing.assert_allclose(convert_vector(raw_3d, "ijraw", "ij", hardware=camera), ij_3d)

    with subtests.test("ijraw reaches the blaze units through a FourierSLM"):
        v = np.array([[0.01], [-0.02]])
        ij_cal = convert_vector(v, "norm", "ij", hardware=fourierslm_calibrated)
        np.testing.assert_allclose(
            convert_vector(v, "norm", "ijraw", hardware=fourierslm_calibrated),
            fourierslm_calibrated.cam._get_ijcam_to_ijraw() @ ij_cal,
        )

    with subtests.test("a bare Camera cannot reach a blaze unit"):
        with caplog.at_level(logging.WARNING, logger="slmsuite"):
            caplog.clear()
            result = convert_vector(ij, "ijraw", "norm", hardware=camera)
        assert any(r.levelno == logging.WARNING for r in caplog.records)
        assert np.all(np.isnan(result))

    with subtests.test("convert_blaze_vector is a deprecated alias"):
        with pytest.warns(UserWarning, match="convert_blaze_vector"):
            result = toolbox.convert_blaze_vector((0.1, -0.2))
        np.testing.assert_allclose(result, [[0.1], [-0.2]])


def test_convert_radius(slm, subtests):
    """Test convert_radius' scalar radius conversions."""
    units = ["mrad", "deg", "freq", "lpmm", "zernike"]

    with subtests.test("angle units scale the radius by their definition"):
        assert convert_radius(0.05, "norm", "norm") == pytest.approx(0.05)
        assert convert_radius(0.0, "norm", "mrad") == pytest.approx(0.0)
        assert convert_radius(0.1, "norm", "mrad") == pytest.approx(100.0)
        assert convert_radius(0.1, "norm", "deg") == pytest.approx(0.1 * 180 / np.pi)

    with subtests.test("the radius is the length convert_vector gives that displacement"):
        for unit in units:
            origin = convert_vector((0, 0), "norm", unit, hardware=slm)
            offset = convert_vector((0.1, 0), "norm", unit, hardware=slm)
            assert convert_radius(0.1, "norm", unit, hardware=slm) == pytest.approx(
                float(np.linalg.norm(offset - origin))
            ), unit

    with subtests.test("every unit inverts back to norm"):
        for unit in units:
            radius = convert_radius(0.05, "norm", unit, hardware=slm)
            assert convert_radius(radius, unit, "norm", hardware=slm) == pytest.approx(0.05), unit

    with subtests.test("rectangular pixels: each form of an anisotropic conversion"):
        from slmsuite.hardware.slms.simulated import SimulatedSLM

        rect = SimulatedSLM((64, 64), pitch_um=(8, 16), wav_um=1.0)
        expected = 1e-3 * np.array([8, 16]) * 64
        assert convert_radius(1e-3, "kxy", ("knm", (64, 64)), rect) == pytest.approx(
            np.sqrt(np.prod(expected))
        )
        np.testing.assert_allclose(
            convert_radius(1e-3, "kxy", ("knm", (64, 64)), rect, form="grid"), expected
        )
        np.testing.assert_allclose(
            convert_radius(1e-3, "kxy", ("knm", (64, 64)), rect, form="eigenvalue"),
            expected[::-1],
        )

    with subtests.test("shape= warns and names the knm grid"):
        with pytest.warns(UserWarning, match="deprecated"):
            radius = convert_radius(1e-3, "kxy", "knm", rect, shape=(64, 64), form="grid")
        np.testing.assert_allclose(radius, expected)

    with subtests.test("an (x, y) radius scales each axis"):
        np.testing.assert_allclose(
            convert_radius((0.1, 0.2), "norm", "mrad", form="grid"), (100.0, 200.0)
        )

    with subtests.test("an unknown form raises"):
        with pytest.raises(ValueError, match="form"):
            convert_radius(0.1, "norm", "mrad", form="nonsense")

    with subtests.test("the convert_blaze_radius alias names the renamed convert_radius"):
        with pytest.warns(UserWarning) as record:
            convert_blaze_radius(0.1, "norm", "mrad", slm=slm)
        assert any("convert_radius(slm=)" in str(w.message) for w in record)


def test_convert_affine(subtests):
    """Test convert_affine, the map convert_vector applies, on a rotated and sheared system."""
    from slmsuite.hardware.cameras.simulated import SimulatedCamera
    from slmsuite.hardware.cameraslms import FourierSLM
    from slmsuite.hardware.slms.simulated import SimulatedSLM

    slm = SimulatedSLM((128, 128), pitch_um=(8, 16), wav_um=1.0)
    fs = FourierSLM(SimulatedCamera(slm, resolution=(256, 256), pitch_um=(5, 10)), slm)
    fs.fourier_calibrate_analytic(
        *fs.fourier_calibration_build(
            100, units="mm", theta=np.radians(20), shear_angle=(np.radians(8), np.radians(-5))
        )
    )
    fs.cam.set_binning(2)

    with subtests.test("M is the Jacobian of convert_vector and b its value at the origin"):
        for units in (
            ("kxy", "ij"),
            ("ij", ("knm", (64, 128))),
            ("norm", "zernike"),
            ("kxy", "um"),
        ):
            (M, b) = convert_affine(*units, fs)
            origin = convert_vector((0, 0), *units, hardware=fs)[:2]
            for axis, step in enumerate(((1e-6, 0), (0, 1e-6))):
                jacobian = (convert_vector(step, *units, hardware=fs)[:2] - origin) / 1e-6
                np.testing.assert_allclose(M[:, [axis]], jacobian, rtol=1e-6, atol=1e-9)
            np.testing.assert_allclose(b, origin)

    with subtests.test("a unit that needs missing hardware gives nan"):
        (M, b) = convert_affine("kxy", "ij")
        assert np.all(np.isnan(M)) and np.all(np.isnan(b))
        assert np.isnan(convert_radius(1, "kxy", "ij"))


def test_imprint(slm, subtests, benchmark):
    """Test imprint's in-place write of a function into a windowed region."""
    (H, W) = (40, 60)
    grid = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    win = [10, 20, 5, 15]  # (x, w, y, h): upper-left (10, 5), size 20x15
    sl = (slice(5, 20), slice(10, 30))
    sub = (grid[0][sl], grid[1][sl])
    vector = (0.1, -0.05)

    with subtests.test("benchmark"):
        bench_grid = np.meshgrid(np.arange(512, dtype=float), np.arange(512, dtype=float))
        benchmark(
            imprint,
            np.zeros((512, 512)),
            [50, 400, 50, 400],
            phase.blaze,
            grid=bench_grid,
            vector=vector,
        )

    with subtests.test("replace fills exactly the window and nothing else"):
        mat = np.zeros((H, W))
        assert imprint(mat, win, 7.0) is mat
        np.testing.assert_array_equal(mat[sl], 7.0)
        mat[sl] = 0
        np.testing.assert_array_equal(mat, 0)

    with subtests.test("a callable is evaluated on the windowed sub-grid"):
        mat = np.full((H, W), 99.0)
        imprint(mat, win, phase.blaze, grid=grid, vector=vector)
        np.testing.assert_allclose(mat[sl], phase.blaze(sub, vector))
        mat[sl] = 99.0
        np.testing.assert_array_equal(mat, 99.0)

    with subtests.test("add accumulates onto the existing values"):
        mat = np.ones((H, W))
        imprint(mat, win, 3.0, imprint_operation="add")
        np.testing.assert_array_equal(mat[sl], 4.0)
        mat = np.ones((H, W))
        imprint(mat, win, phase.blaze, grid=grid, vector=vector, imprint_operation="add")
        np.testing.assert_allclose(mat[sl], 1.0 + phase.blaze(sub, vector))

    with subtests.test("transform and shift act on the cropped sub-grid alone"):
        mat = np.zeros((H, W))
        imprint(mat, win, phase.blaze, grid=grid, vector=vector, transform=np.pi / 4, shift=True)
        np.testing.assert_allclose(
            mat[sl], phase.blaze(transform_grid(sub, np.pi / 4, True), vector)
        )

    with subtests.test("an SLM stands in for its own grid"):
        mat = np.zeros(slm.shape)
        imprint(mat, win, phase.blaze, grid=slm, vector=vector)
        np.testing.assert_allclose(
            mat[sl], as_numpy(phase.blaze((slm.grid[0][sl], slm.grid[1][sl]), vector))
        )

    with subtests.test("centered puts (x, y) at the middle of the window"):
        mat = np.zeros((H, W))
        imprint(mat, [20, 6, 10, 4], 1.0, centered=True)
        np.testing.assert_array_equal(mat[8:12, 17:23], 1.0)
        assert np.sum(mat) == 6 * 4

    with subtests.test("a boolean mask imprints exactly its True pixels"):
        mat = np.zeros((H, W))
        mask = np.zeros((H, W), dtype=bool)
        mask[0, 0] = mask[H - 1, W - 1] = True
        imprint(mat, mask, 42.0)
        np.testing.assert_array_equal(mat[mask], 42.0)
        assert np.sum(mat) == 2 * 42.0

    with subtests.test("a mask with two or four rows is a mask, not an index list"):
        for rows in (2, 4):
            mat = np.zeros((rows, W))
            mask = np.zeros((rows, W), dtype=bool)
            mask[1, 2] = True
            imprint(mat, mask, 1.0)
            np.testing.assert_array_equal(mat, mask)

    with subtests.test("a (y_ind, x_ind) pair imprints exactly those pixels"):
        mat = np.zeros((H, W))
        imprint(mat, (np.array([0, 1, 2]), np.array([5, 5, 5])), 10.0)
        np.testing.assert_array_equal(mat[0:3, 5], 10.0)
        assert np.sum(mat) == 3 * 10.0

    with subtests.test("clip keeps only the in-bounds corner of the window"):
        mat = np.zeros((H, W))
        imprint(mat, [W - 5, 20, H - 5, 20], 1.0, clip=True)
        np.testing.assert_array_equal(mat[H - 5 :, W - 5 :], 1.0)
        assert np.sum(mat) == 5 * 5

    with subtests.test("clip=False rejects a window that leaves the matrix"):
        for kwargs in ({}, {"circular": True}):
            mat = np.zeros((H, W))
            with pytest.raises(ValueError, match="extends past"):
                imprint(mat, [1, 10, 1, 10], 1.0, centered=True, clip=False, **kwargs)
            np.testing.assert_array_equal(mat, 0)

    with subtests.test("a matrix beyond 2D is rejected, not silently skipped"):
        # The window slices the leading axes, so a stack would otherwise imprint nothing.
        for clip in (True, False):
            mat = np.zeros((3, H, W))
            with pytest.raises(
                ValueError, match=r"Imprint window extends past|Expected shape with 2 dimensions"
            ):
                imprint(mat, [2, 5, 3, 4], 1.0, clip=clip)
            np.testing.assert_array_equal(mat, 0)

    with subtests.test("an unusable operation or missing grid raises"):
        with pytest.raises(ValueError, match="Unrecognized"):
            imprint(np.zeros((H, W)), win, 1.0, imprint_operation="multiply")
        with pytest.raises(ValueError, match="grid cannot be None"):
            imprint(np.zeros((H, W)), win, phase.blaze, grid=None)


def test_format_vectors(subtests):
    """Test format_vectors' cleaning of vectors into (M, N) columns."""
    with subtests.test("a lone 2-vector becomes a (2, 1) column"):
        for inp in [(1, 2), [1, 2], np.array([1, 2]), np.array([[1, 2]])]:
            np.testing.assert_array_equal(format_vectors(inp), [[1], [2]])

    with subtests.test("an (M, N) array passes through untouched"):
        arr = np.array([[1, 2, 3], [4, 5, 6]])
        np.testing.assert_array_equal(format_vectors(arr), arr)
        arr3 = np.array([[1, 2], [3, 4], [5, 6]])
        np.testing.assert_array_equal(format_vectors(arr3, expected_dimension=3), arr3)

    with subtests.test("handle_dimension decides the fate of a surplus dimension"):
        vec3 = np.array([[1], [2], [3]])
        np.testing.assert_array_equal(format_vectors(vec3, 2, "crop"), [[1], [2]])
        np.testing.assert_array_equal(format_vectors(vec3, 2, "pass"), vec3)
        with pytest.raises(ValueError, match="Expected 2-vectors"):
            format_vectors(vec3, 2, "error")

    with subtests.test("malformed input raises"):
        with pytest.raises(ValueError, match="Expected 3-vectors"):
            format_vectors(np.array([[1, 2]]), expected_dimension=3)
        with pytest.raises(ValueError, match="not recognized"):
            format_vectors(np.array([1, 2]), handle_dimension="bad")
        with pytest.raises((ValueError, TypeError)):
            format_vectors(5)


def test_format_2vectors(subtests):
    """Test format_2vectors, the two-dimensional wrapper of format_vectors."""
    with subtests.test("a 2-vector becomes a (2, 1) column"):
        np.testing.assert_array_equal(format_2vectors((5, 10)), [[5], [10]])

    with subtests.test("a surplus third dimension is cropped away"):
        np.testing.assert_array_equal(format_2vectors(np.array([[1], [2], [3]])), [[1], [2]])


def test_build_affine(subtests):
    """Test build_affine's analytic Fourier calibration."""
    with subtests.test("f_eff scales, theta rotates counterclockwise, and offset is b"):
        theta = np.pi / 6
        (M, b) = build_affine(100.0, units="ij", theta=theta, offset=(3, 4))
        np.testing.assert_allclose(M @ [1, 0], 100 * np.array([np.cos(theta), np.sin(theta)]))
        np.testing.assert_allclose(M @ [0, 1], 100 * np.array([-np.sin(theta), np.cos(theta)]))
        np.testing.assert_array_equal(b, [[3], [4]])

    with subtests.test("length units convert through each axis's pixel pitch"):
        (M, _) = build_affine(2.0, units="mm", cam_pitch_um=(5.0, 4.0))
        np.testing.assert_allclose(M, np.diag([400.0, 500.0]))

    with subtests.test("norm units convert through the wavelength"):
        (M, _) = build_affine(1e4, units="norm", cam_pitch_um=5.0, wav_um=0.5)
        np.testing.assert_allclose(M, np.diag([1000.0, 1000.0]))

    with subtests.test("shear sets the determinant to fx fy (1 - tan(a) tan(b))"):
        (M, _) = build_affine((2.0, 3.0), units="ij", shear_angle=(0.2, 0.3))
        assert np.linalg.det(M) == pytest.approx(6 * (1 - np.tan(0.2) * np.tan(0.3)))

    with subtests.test("a unit missing its pitch or wavelength, or an unknown unit, raises"):
        for kwargs in (
            {"units": "norm", "cam_pitch_um": 5.0},
            {"units": "norm", "wav_um": 0.5},
            {"units": "mm"},
            {"units": "bogus", "cam_pitch_um": 5.0},
        ):
            with pytest.raises(
                ValueError, match=r"is required for unit|not recognized as a length"
            ):
                build_affine(1.0, **kwargs)


def test_fit_3pt(subtests):
    """Test fit_3pt's affine fit through three points."""
    cases = {
        "the identity": ((0, 0), (1, 0), (0, 1), np.eye(2), [[0], [0]]),
        "a translation": ((10, 20), (11, 20), (10, 21), np.eye(2), [[10], [20]]),
        "a doubling": ((0, 0), (2, 0), (0, 2), 2 * np.eye(2), [[0], [0]]),
        "a quarter turn": ((0, 0), (0, 1), (-1, 0), [[0, -1], [1, 0]], [[0], [0]]),
    }
    for name, (y0, y1, y2, M, b) in cases.items():
        with subtests.test(f"{name} is recovered exactly"):
            affine = fit_3pt(y0, y1, y2, N=None)
            np.testing.assert_allclose(affine["M"], M, atol=1e-14)
            np.testing.assert_allclose(affine["b"], b, atol=1e-14)

    with subtests.test("the fit maps each index back onto its point"):
        points = [((0, 0), (3, 7)), ((1, 0), (5, 8)), ((0, 1), (4, 10))]
        affine = fit_3pt(*[y for (_, y) in points], N=None)
        for x, y in points:
            np.testing.assert_allclose(
                affine["M"] @ format_2vectors(x) + affine["b"], format_2vectors(y), atol=1e-14
            )

    with subtests.test("non-unit indices rescale the basis vectors"):
        affine = fit_3pt((0, 0), (4, 0), (0, 6), N=None, x0=(0, 0), x1=(2, 0), x2=(0, 3))
        np.testing.assert_allclose(affine["M"], 2 * np.eye(2), atol=1e-14)

    with subtests.test("x1=None reads y1 and y2 as basis vectors, not positions"):
        (origin, dv1, dv2) = (np.array([10, 20]), np.array([1, 0]), np.array([0, 1]))
        positions = fit_3pt(origin, origin + dv1, origin + dv2, N=None)
        differences = fit_3pt(origin, dv1, dv2, N=None, x1=None, x2=None)
        np.testing.assert_allclose(positions["M"], differences["M"], atol=1e-14)
        np.testing.assert_allclose(positions["b"], differences["b"], atol=1e-14)

    with subtests.test("a positive N evaluates the fit on that lattice of indices"):
        grid = fit_3pt((0, 0), (1, 0), (0, 1), N=(3, 3))
        assert grid.shape == (2, 9)
        assert set(map(tuple, grid.T)) == {(i, j) for i in range(3) for j in range(3)}
        assert fit_3pt((0, 0), (1, 0), (0, 1), N=4).shape == (2, 16)

    with subtests.test("an ndarray N supplies the indices directly"):
        indices = np.array([[0, 1, 2], [0, 0, 0]])
        np.testing.assert_allclose(
            fit_3pt((5, 10), (6, 10), (5, 11), N=indices),
            indices + [[5], [10]],  # noqa: RUF005 (ndarray broadcast, not concatenation)
            atol=1e-14,
        )

    with subtests.test("a non-positive N returns the affine instead of a lattice"):
        for n in (0, -1, None):
            assert set(fit_3pt((0, 0), (1, 0), (0, 1), N=n)) == {"M", "b"}

    with subtests.test("orientation_check drops the last two lattice points"):
        full = fit_3pt((0, 0), (1, 0), (0, 1), N=(3, 3))
        trimmed = fit_3pt((0, 0), (1, 0), (0, 1), N=(3, 3), orientation_check=True)
        np.testing.assert_allclose(trimmed, full[:, :-2])

    with subtests.test("colinear indices raise"):
        with pytest.raises(ValueError, match="colinear"):
            fit_3pt((0, 0), (1, 0), (2, 0), x0=(0, 0), x1=(1, 0), x2=(2, 0))

    with subtests.test("colinear indices raise despite floating point roundoff"):
        with pytest.raises(ValueError, match="colinear"):
            fit_3pt((0, 0), (1, 2), (3, 4), x0=(0, 0), x1=(0.1, 0.2), x2=(0.3, 0.6))


def test_smallest_distance(subtests):
    """Test smallest_distance's closest-pair search."""
    pair = np.array([[0, 3], [0, 4]])
    cases = {
        "a lone point has no pair": (np.array([[5], [3]]), "chebyshev", np.inf),
        "an empty set has no pair": (np.empty((2, 0)), "chebyshev", np.inf),
        "chebyshev is the largest coordinate difference": (pair, "chebyshev", 4.0),
        "euclidean is the straight-line distance": (pair, "euclidean", 5.0),
        "cityblock sums the coordinate differences": (pair, "cityblock", 7.0),
        "the closest pair wins, not the first": (
            np.array([[0, 10, 11, 50], [0, 10, 11, 50]]),
            "chebyshev",
            1.0,
        ),
        "duplicated points are zero apart": (np.array([[1, 2, 1], [3, 4, 3]]), "chebyshev", 0.0),
        "negative coordinates are signed": (np.array([[-5, -3], [10, 10]]), "chebyshev", 2.0),
        "evenly spaced collinear points give the spacing": (
            np.array([[0, 2, 4, 6, 8], [0, 0, 0, 0, 0]]),
            "chebyshev",
            2.0,
        ),
        "unevenly spaced collinear points give the tightest gap": (
            np.array([[0, 1, 5, 20], [0, 0, 0, 0]]),
            "chebyshev",
            1.0,
        ),
    }
    for name, (vectors, metric, expected) in cases.items():
        with subtests.test(name):
            assert smallest_distance(vectors, metric=metric) == pytest.approx(expected)

    with subtests.test("the brute-force callable path agrees with the string path"):
        vectors = np.random.default_rng(7).uniform(0, 100, size=(2, 50))
        assert smallest_distance(
            vectors, metric=lambda a, b: np.sqrt(np.sum((a - b) ** 2))
        ) == pytest.approx(smallest_distance(vectors, metric="euclidean"), rel=1e-10)

    with subtests.test("divide and conquer matches brute force across random layouts"):
        # A merge fault only shows for layouts whose closest pair straddles the split, so
        # the trials are randomized rather than seeded once.
        metrics = ["euclidean", "chebyshev", "cityblock"]
        for trial in range(200):
            rng = np.random.default_rng(trial)
            n = int(rng.integers(400, 800))  # >= 2*min_div, so divide and conquer runs
            metric = metrics[trial % len(metrics)]
            layout = trial % 4
            if layout == 0:
                vectors = rng.uniform(0, 5000, size=(2, n))
            elif layout == 1:
                vectors = rng.uniform(0, 30, size=(2, n))
            elif layout == 2:
                centers = rng.uniform(0, 1000, size=(int(rng.integers(2, 6)), 2))
                vectors = (
                    centers[rng.integers(0, len(centers), n)] + rng.normal(0, 0.5, size=(n, 2))
                ).T
            else:
                vectors = np.vstack((np.sort(rng.uniform(0, 1000, n)), rng.uniform(0, 5, n)))
            expected = distance.pdist(vectors.T, metric=metric).min()
            assert smallest_distance(vectors, metric=metric) == pytest.approx(
                expected, rel=1e-9, abs=1e-9
            ), f"trial {trial}: n={n}, metric={metric}, layout={layout}"

    with subtests.test("a non-Minkowski metric is exact on a set large enough to divide"):
        rng = np.random.default_rng(3)
        vectors = np.vstack((np.sort(rng.uniform(0, 1000, 600)), rng.uniform(0, 5, 600)))
        for metric in ("sqeuclidean", "cosine"):
            assert smallest_distance(vectors, metric=metric) == pytest.approx(
                distance.pdist(vectors.T, metric=metric).min(), rel=1e-9, abs=1e-15
            ), metric

    with subtests.test("a closest pair straddling the split line is still found"):
        for trial in range(80):
            rng = np.random.default_rng(5000 + trial)
            n = 500
            xs = np.linspace(0, 1000, n) + rng.uniform(-0.1, 0.1, n)
            ys = np.linspace(0, 1000, n)[rng.permutation(n)]
            mid = n // 2
            xmid = 0.5 * (xs[mid] + xs[mid + 1])
            (xs[mid], xs[mid + 1]) = (xmid - 5e-5, xmid + 5e-5)
            ys[mid] = ys[mid + 1] = 500.0
            vectors = np.vstack((xs, ys))
            expected = distance.pdist(vectors.T, metric="euclidean").min()
            assert smallest_distance(vectors, metric="euclidean") == pytest.approx(
                expected, rel=1e-9, abs=1e-12
            ), f"trial {trial}"


def test_lloyds_algorithm(subtests):
    """Test lloyds_algorithm's relaxation of seeds toward even spacing."""
    shape = (100, 100)
    grid = np.meshgrid(range(shape[1]), range(shape[0]))

    with subtests.test("zero iterations returns the seeds untouched"):
        seeds = np.array([[20, 50, 80], [20, 50, 80]])
        np.testing.assert_allclose(lloyds_algorithm(grid, seeds, iterations=0), seeds)

    with subtests.test("two seeds relax onto the centroids of the two halves"):
        result = lloyds_algorithm(grid, np.array([[10, 90], [50, 50]]), iterations=50)
        np.testing.assert_allclose(np.sort(result[0]), [25, 75], atol=1e-6)
        np.testing.assert_allclose(result[1], [50, 50], atol=1e-6)

    with subtests.test("four seeds relax onto the centroids of the quadrants"):
        seeds = np.array([[20, 60, 30, 70], [30, 20, 70, 80]], dtype=float)
        result = lloyds_algorithm(grid, seeds, iterations=50)
        np.testing.assert_allclose(np.sort(result[0]), [25, 25, 75, 75], atol=1e-6)
        np.testing.assert_allclose(np.sort(result[1]), [25, 25, 75, 75], atol=1e-6)

    with subtests.test("points stay inside the grid, however the grid is given"):
        rng = np.random.default_rng(42)
        rect = (50, 200)
        for space, (h, w) in [
            (grid, shape),
            (shape, shape),
            (np.meshgrid(range(rect[1]), range(rect[0])), rect),
        ]:
            seeds = np.vstack((rng.uniform(5, w - 5, 12), rng.uniform(5, h - 5, 12)))
            result = lloyds_algorithm(space, seeds, iterations=20)
            assert result.shape == (2, 12)
            assert np.all(result[0] >= 0) and np.all(result[0] <= w)
            assert np.all(result[1] >= 0) and np.all(result[1] <= h)

    with subtests.test("a shape of numpy integers is a shape"):
        seeds = np.array([[10, 90], [50, 50]])
        np.testing.assert_allclose(
            lloyds_algorithm((np.int64(100), np.int64(100)), seeds, iterations=5),
            lloyds_algorithm(shape, seeds, iterations=5),
        )


def test_lloyds_points(subtests):
    """Test lloyds_points, which seeds lloyds_algorithm at random."""
    shape = (100, 100)

    with subtests.test("n_points distinct points come back, from either form of grid"):
        for space in (shape, np.meshgrid(range(shape[1]), range(shape[0]))):
            result = lloyds_points(space, 7, iterations=5, seed=42)
            assert result.shape == (2, 7)
            assert smallest_distance(result) > 0

    with subtests.test("a lone point relaxes onto the center of the grid"):
        result = lloyds_points(shape, 1, iterations=50, seed=22)
        np.testing.assert_allclose(result.ravel(), [50, 50], atol=1)


def test_assign_vectors(subtests):
    """Test assign_vectors' nearest-option assignment."""
    diagonal = np.array([[0, 10, 20], [0, 10, 20]])
    cases = {
        "exact matches map onto themselves": (diagonal, diagonal, [0, 1, 2]),
        "each vector takes its nearest option": (np.array([[1, 11], [1, 11]]), diagonal, [0, 1]),
        "a distant cluster still takes the nearest": (
            np.array([[1, 2, 3], [1, 2, 3]]),
            np.array([[0, 100], [0, 100]]),
            [0, 0, 0],
        ),
        "a tie goes to the lower index": (np.array([[0], [0]]), np.array([[-1, 1], [0, 0]]), [0]),
        "options may be reused and outnumbered": (
            np.array([[5, 15, 25, 35], [5, 15, 25, 35]]),
            diagonal,
            [0, 1, 2, 2],
        ),
    }
    for name, (vectors, options, expected) in cases.items():
        with subtests.test(name):
            np.testing.assert_array_equal(assign_vectors(vectors, options), expected)


def test_format_shape(subtests):
    """Test format_shape's validation of a shape tuple."""
    with subtests.test("array-likes become an (h, w) tuple"):
        for inp in [(10, 20), [10, 20], np.array([10, 20])]:
            assert format_shape(inp) == (10, 20)

    with subtests.test("a column or row of two entries is a shape"):
        assert format_shape(np.array([[10], [20]])) == (10, 20)
        assert format_shape(np.array([[10, 20]])) == (10, 20)

    with subtests.test("expected_dimension=None accepts any rank"):
        assert format_shape((2, 3, 4), expected_dimension=None) == (2, 3, 4)

    with subtests.test("the wrong number of dimensions raises"):
        with pytest.raises(ValueError, match="dimensions"):
            format_shape((1, 2, 3), expected_dimension=2)

    with subtests.test("a dimension that is not a positive integer raises"):
        for inp in [(0, 5), (5, -1), (1.5, 2.5)]:
            with pytest.raises(ValueError, match="positive integer"):
                format_shape(inp)


def test_pad(subtests):
    """Test pad's centered zero-padding."""
    mat = np.arange(12).reshape(3, 4)

    with subtests.test("the data lands centered in a field of zeros"):
        expected = np.zeros((7, 10))
        expected[2:5, 3:7] = mat
        np.testing.assert_array_equal(pad(mat, (7, 10)), expected)

    with subtests.test("an odd padding puts the extra row and column last"):
        expected = np.zeros((3, 4))
        expected[0:2, 0:3] = 1
        np.testing.assert_array_equal(pad(np.ones((2, 3)), (3, 4)), expected)

    with subtests.test("None or the same shape returns the matrix"):
        np.testing.assert_array_equal(pad(mat, None), mat)
        np.testing.assert_array_equal(pad(mat, mat.shape), mat)

    with subtests.test("padding to a smaller shape raises"):
        with pytest.raises(ValueError, match="too large"):
            pad(mat, (2, 2))


def test_unpad(subtests):
    """Test unpad's centered crop, the inverse of pad."""
    mat = np.arange(12).reshape(3, 4)

    with subtests.test("unpadding recovers exactly what pad wrapped"):
        for target in [(8, 12), (9, 11), (5, 10), (3, 4)]:
            np.testing.assert_array_equal(unpad(pad(mat, target), mat.shape), mat)

    with subtests.test("a shape argument returns the slicing indices instead"):
        assert unpad((7, 10), (3, 4)) == (2, 5, 3, 7)
        assert unpad((7, 10), None) == (0, 7, 0, 10)

    with subtests.test("None returns the matrix"):
        np.testing.assert_array_equal(unpad(mat, None), mat)

    with subtests.test("unpadding to a larger shape raises"):
        with pytest.raises(ValueError, match="too small"):
            unpad(mat, (10, 10))


def test_window_slice(subtests):
    """Test window_slice's parsing of the several window formats."""
    cases = {
        "None is the whole array": (
            (None, {}),
            (slice(None), slice(None)),
        ),
        "(x, w, y, h) is an upper-left corner plus an extent": (
            ([10, 20, 5, 15], {}),
            (slice(5, 20), slice(10, 30)),
        ),
        "a unit window is a single pixel": (
            ([7, 1, 4, 1], {}),
            (slice(4, 5), slice(7, 8)),
        ),
        "centered puts (x, y) at the middle of the window": (
            ([10, 20, 5, 15], {"centered": True}),
            (slice(-2, 13), slice(0, 20)),
        ),
        "shape clips the far edge": (
            ([0, 20, 0, 20], {"shape": (10, 10)}),
            (slice(0, 10), slice(0, 10)),
        ),
        "shape clips a negative start up to zero": (
            ([-5, 10, -5, 10], {"shape": (20, 20)}),
            (slice(0, 5), slice(0, 5)),
        ),
    }
    for name, ((window, kwargs), expected) in cases.items():
        with subtests.test(name):
            assert window_slice(window, **kwargs) == expected

    with subtests.test("a (y_ind, x_ind) pair indexes exactly those pixels"):
        (y_ind, x_ind) = (np.array([1, 2, 3]), np.array([5, 5, 5]))
        mat = np.zeros((10, 10))
        mat[window_slice((y_ind, x_ind))] = 1
        np.testing.assert_array_equal(np.nonzero(mat), (y_ind, x_ind))

    with subtests.test("a boolean mask is its own window"):
        mask = np.zeros((5, 5), dtype=bool)
        mask[2, 3] = True
        assert window_slice(mask) is mask

    with subtests.test("a mask with two or four rows is still its own window"):
        for rows in (2, 4):
            mask = np.zeros((rows, 6), dtype=bool)
            mask[1, 2] = True
            assert window_slice(mask) is mask

    with subtests.test("circular inscribes an ellipse, dropping the window's corners"):
        mat = np.zeros((10, 10))
        mat[window_slice([0, 5, 0, 5], shape=(10, 10), circular=True)] = 1
        expected = np.zeros((10, 10))
        expected[0:5, 0:5] = 1
        expected[[0, 0, 4, 4], [0, 4, 0, 4]] = 0
        np.testing.assert_array_equal(mat, expected)


def test_window_extent(subtests):
    """Test window_extent's bounding rectangle around a window."""
    rect = np.zeros((10, 10), dtype=bool)
    rect[2:5, 3:7] = True
    pixel = np.zeros((10, 10), dtype=bool)
    pixel[5, 7] = True
    ell = np.zeros((10, 10), dtype=bool)
    ell[1:5, 2:4] = True
    ell[3:6, 2:7] = True
    square = np.zeros((20, 20), dtype=bool)
    square[5:10, 5:10] = True

    cases = {
        "a rectangle is its own extent": ((rect, {}), (3, 4, 2, 3)),
        "a single pixel has unit extent": ((pixel, {}), (7, 1, 5, 1)),
        "a full mask spans the whole array": ((np.ones((8, 6), dtype=bool), {}), (0, 6, 0, 8)),
        "an L-shape gives its bounding box": ((ell, {}), (2, 5, 1, 5)),
        "an (x, w, y, h) window comes back unchanged": (((3, 4, 2, 5), {}), (3, 4, 2, 5)),
        "padding_frac grows the extent proportionally": (
            (square, {"padding_frac": 0.5}),
            (4, 7, 4, 7),
        ),
        "padding_pix grows the extent by whole pixels": (
            (square, {"padding_pix": 3}),
            (2, 11, 2, 11),
        ),
    }
    for name, ((window, kwargs), expected) in cases.items():
        with subtests.test(name):
            assert window_extent(window, **kwargs) == expected

    with subtests.test("a mask with two or four rows gives its bounding box"):
        for rows in (2, 4):
            mask = np.zeros((rows, 6), dtype=bool)
            mask[1, 2:5] = True
            assert window_extent(mask) == (2, 3, 1, 1)

    with subtests.test("the extent of a rectangular mask slices back to that mask"):
        mask = np.zeros((12, 15), dtype=bool)
        mask[1:4, 2:8] = True
        recovered = np.zeros_like(mask)
        recovered[window_slice(window_extent(mask))] = True
        np.testing.assert_array_equal(recovered, mask)


def test_transform_grid(subtests):
    """Test transform_grid's affine transformation of a coordinate basis."""
    axis = np.linspace(0.0, 1.0, 5)
    (x_grid, y_grid) = np.meshgrid(axis, axis)
    grid = (x_grid, y_grid)

    with subtests.test("no transform and no shift returns a copy of the grid"):
        (x_out, y_out) = transform_grid(grid)
        np.testing.assert_allclose(x_out, x_grid)
        np.testing.assert_allclose(y_out, y_grid)
        assert x_out is not x_grid and y_out is not y_grid

    with subtests.test("shift adds its offset"):
        (x_out, y_out) = transform_grid(grid, shift=(0.5, -0.3))
        np.testing.assert_allclose(x_out, x_grid + 0.5)
        np.testing.assert_allclose(y_out, y_grid - 0.3)

    with subtests.test("shift=True centers the grid on zero"):
        (x_out, y_out) = transform_grid(grid, shift=True)
        np.testing.assert_allclose(np.mean(x_out), 0.0, atol=1e-14)
        np.testing.assert_allclose(np.mean(y_out), 0.0, atol=1e-14)

    with subtests.test("a scalar transform rotates counterclockwise"):
        for angle, (x_expected, y_expected) in [
            (np.pi / 2, (-y_grid, x_grid)),
            (np.pi, (-x_grid, -y_grid)),
        ]:
            (x_out, y_out) = transform_grid(grid, transform=angle)
            np.testing.assert_allclose(x_out, x_expected, atol=1e-13)
            np.testing.assert_allclose(y_out, y_expected, atol=1e-13)

    with subtests.test("a matrix transform is applied row by row"):
        (x_out, y_out) = transform_grid(grid, transform=np.array([[2.0, 0.0], [0.0, 3.0]]))
        np.testing.assert_allclose(x_out, 2.0 * x_grid)
        np.testing.assert_allclose(y_out, 3.0 * y_grid)

    with subtests.test("fwd rotates before it shifts"):
        (x_out, y_out) = transform_grid(grid, transform=np.pi / 2, shift=(1.0, 0.0))
        np.testing.assert_allclose(x_out, -y_grid + 1.0, atol=1e-14)
        np.testing.assert_allclose(y_out, x_grid, atol=1e-14)

    with subtests.test("rev undoes fwd"):
        (angle, shift) = (np.pi / 3, (0.2, -0.3))
        forward = transform_grid(grid, transform=angle, shift=shift)
        (x_out, y_out) = transform_grid(forward, transform=angle, shift=shift, direction="rev")
        np.testing.assert_allclose(x_out, x_grid, atol=1e-13)
        np.testing.assert_allclose(y_out, y_grid, atol=1e-13)


def test_voronoi_windows(subtests):
    """Test voronoi_windows' partition of a grid into cells around each vector."""
    shape = (40, 40)
    vectors = np.array([[10, 30, 10, 30], [10, 10, 30, 30]])
    windows = voronoi_windows(shape, vectors)

    with subtests.test("the windows tile the grid, one boolean cell per vector"):
        assert len(windows) == len(vectors.T)
        counts = np.zeros(shape, dtype=int)
        for window in windows:
            assert window.shape == shape and window.dtype == bool
            counts += window
        np.testing.assert_array_equal(counts, 1)

    with subtests.test("a cell holds the pixels nearest its own vector"):
        (x_grid, y_grid) = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        radii = np.stack([np.hypot(x_grid - x, y_grid - y) for (x, y) in vectors.T])
        nearest = np.argmin(radii, axis=0)
        radii.sort(axis=0)
        # cv2's polygon fill dilates a cell slightly, so the shared borders are excluded.
        interior = (radii[1] - radii[0]) > 2
        for i, window in enumerate(windows):
            assert np.all(window[interior & (nearest == i)]), i

    with subtests.test("radius crops each cell without evicting its vector"):
        cropped = voronoi_windows(shape, vectors, radius=5)
        for i, (window, crop) in enumerate(zip(windows, cropped)):
            assert np.sum(crop) <= np.sum(window)
            assert crop[vectors[1, i], vectors[0, i]]

    with subtests.test("a lone vector owns every pixel"):
        lone = voronoi_windows(shape, np.array([[20], [20]]))
        assert len(lone) == 1 and np.all(lone[0])

    with subtests.test("a shape of numpy integers is a shape"):
        numpy_shape = (np.int64(shape[0]), np.int64(shape[1]))
        for window, expected in zip(voronoi_windows(numpy_shape, vectors), windows):
            np.testing.assert_array_equal(window, expected)


def _mask_and_grid_gpu():
    """An off-center host grid and mask on 16x16 pixels, with their device copies."""
    import cupy as cp

    x = np.linspace(-40, 60, 16)
    grid = np.meshgrid(x, x)
    mask = np.zeros((16, 16), dtype=bool)
    mask[3:5, 4:9] = True
    return (grid, tuple(cp.asarray(g) for g in grid), mask, cp.asarray(mask))


@pytest.mark.gpu
def test_imprint_gpu(has_cupy, subtests):
    """GPU variant of imprint() on cupy masks, grids, and canvases."""
    import cupy as cp

    (grid, grid_cp, mask, mask_cp) = _mask_and_grid_gpu()

    with subtests.test("a device mask imprints onto a host canvas"):
        for g in (grid, grid_cp):
            host = imprint(np.zeros((16, 16)), mask_cp, phase.blaze, grid=g, vector=(0.01, 0))
            expected = imprint(np.zeros((16, 16)), mask, phase.blaze, grid=grid, vector=(0.01, 0))
            np.testing.assert_allclose(host, expected)

    with subtests.test("shift=True evaluates the centered sub-grid on a device canvas"):
        canvas = cp.zeros((16, 16))
        imprint(canvas, [0, 8, 0, 8], phase.blaze, grid=grid_cp, shift=True, vector=(0.01, 0))
        expected = np.zeros((16, 16))
        sub = (grid[0][:8, :8], grid[1][:8, :8])
        expected[:8, :8] = phase.blaze(transform_grid(sub, shift=True), (0.01, 0))
        np.testing.assert_allclose(cp.asnumpy(canvas), expected)


@pytest.mark.gpu
def test_window_extent_gpu(has_cupy):
    """GPU variant of window_extent(): a device mask has the host mask's extent."""
    (_, _, mask, mask_cp) = _mask_and_grid_gpu()
    assert window_extent(mask_cp) == window_extent(mask)


@pytest.mark.gpu
def test_transform_grid_gpu(has_cupy):
    """GPU variant of transform_grid(): shift=True centers a device grid on the device."""
    import cupy as cp

    (grid, grid_cp, _, _) = _mask_and_grid_gpu()
    (x_out, y_out) = transform_grid(grid_cp, shift=True)
    assert isinstance(x_out, cp.ndarray)
    np.testing.assert_allclose(cp.asnumpy(x_out), grid[0] - np.mean(grid[0]))
    np.testing.assert_allclose(cp.asnumpy(y_out), grid[1] - np.mean(grid[1]))


class TestAperture:
    """Tests for the Aperture class."""

    def test_init(self, normalized_grid, subtests):
        with subtests.test("an invalid spec raises eagerly at construction"):
            with pytest.raises(ValueError, match="is not implemented"):
                Aperture(normalized_grid, "invalid")
            with pytest.raises(ValueError, match="not recognized"):
                Aperture(normalized_grid, object())

    def test_scale(self, normalized_grid, subtests):
        max_coord = np.nanmax(normalized_grid[0])
        rect_grid = np.meshgrid(np.linspace(-200, 200, 128), np.linspace(-500, 500, 128))

        with subtests.test("the spec sets the scale analytically"):
            for grid, spec, expected in (
                (normalized_grid, "circular", (1 / max_coord, 1 / max_coord)),
                (normalized_grid, "elliptical", (1 / max_coord, 1 / max_coord)),
                (normalized_grid, "cropped", (1 / (max_coord * np.sqrt(2)),) * 2),
                (normalized_grid, 0.005, (0.005, 0.005)),
                (normalized_grid, (0.01, 0.02), (0.01, 0.02)),
                (rect_grid, "elliptical", (1 / 200, 1 / 500)),
            ):
                assert Aperture(grid, spec).scale == pytest.approx(expected, rel=1e-6)

    def test_is_isotropic(self, normalized_grid, subtests):
        with subtests.test("is_isotropic tells circles from ellipses"):
            assert Aperture(normalized_grid, "circular").is_isotropic
            assert not Aperture(normalized_grid, (0.01, 0.02)).is_isotropic

    def test_crops(self, subtests):
        """Test Aperture.crops, the cheap precursor of Aperture.mask."""
        axis = np.linspace(-1.0, 1.0, 32)
        grid = np.meshgrid(axis, axis)

        with subtests.test("a centered 'cropped' aperture masks nothing"):
            aperture = Aperture(grid, "cropped")
            assert not aperture.crops
            assert np.all(aperture.mask)

        with subtests.test("an off-center 'cropped' aperture does crop"):
            aperture = Aperture(grid, "cropped", center=(0.3, 0.2))
            assert aperture.crops
            assert not np.all(aperture.mask)

        with subtests.test("crops is never False while the mask excludes pixels"):
            for spec in ("cropped", "circular", 2.0):
                for center in (None, (0.0, 0.0), (0.3, 0.0)):
                    aperture = Aperture(grid, spec, center=center)
                    if not np.all(aperture.mask):
                        assert aperture.crops, (spec, center)

    def test_mask(self, normalized_grid, subtests):
        max_coord = np.nanmax(normalized_grid[0])

        with subtests.test("mask applies center"):
            (xg, yg) = normalized_grid
            c = (0.25 * np.nanmax(xg), -0.25 * np.nanmax(yg))
            ap = Aperture(normalized_grid, "circular", center=c)
            (sx, sy) = ap.scale
            expected = ((xg - c[0]) * sx) ** 2 + ((yg - c[1]) * sy) ** 2 <= 1
            assert np.array_equal(np.asarray(ap.mask), expected)
            assert not np.array_equal(
                np.asarray(ap.mask), np.asarray(Aperture(normalized_grid, "circular").mask)
            )

        with subtests.test("mask is consistent with transform"):
            ap = Aperture(normalized_grid, "circular", center=(0.1 * max_coord, 0.0))
            (u, v) = ap.transform()
            assert np.array_equal(np.asarray(ap.mask), np.asarray(u**2 + v**2 <= 1))

    def test_resolve(self, normalized_grid, subtests):
        with subtests.test("None resolves to cropped for raw grids"):
            resolved = Aperture.resolve(normalized_grid, None).scale
            assert resolved == pytest.approx(Aperture(normalized_grid, "cropped").scale)

        with subtests.test("resolve returns a passed Aperture unchanged if grid matches"):
            ap = Aperture(normalized_grid, "circular")
            assert Aperture.resolve(normalized_grid, ap) is ap

        with subtests.test("resolve re-binds a passed Aperture if grid does not match"):
            ap = Aperture(normalized_grid, "circular")
            other_grid = (normalized_grid[0] * 2, normalized_grid[1] * 2)
            ap_other = Aperture.resolve(other_grid, ap)
            assert ap_other is not ap
            assert ap_other._grid is other_grid
            assert ap_other.spec == ap.spec
            assert ap_other.center == ap.center

        with subtests.test("SLM-like object's aperture is the source of truth"):

            class FakeSLM:
                def __init__(self, grid):
                    self.x_grid, self.y_grid = grid
                    self.aperture = Aperture(grid, (0.01, 0.02))

            assert Aperture.resolve(FakeSLM(normalized_grid), None).scale == (0.01, 0.02)

        with subtests.test("CameraSLM-like object delegates to slm.aperture"):

            class FakeCameraSLM:
                def __init__(self, grid):
                    self.x_grid, self.y_grid = grid
                    self.slm = type(
                        "FakeSLM",
                        (),
                        {
                            "aperture": Aperture(grid, (0.03, 0.04)),
                            "x_grid": grid[0],
                            "y_grid": grid[1],
                        },
                    )()
                    self.cam = True

            assert Aperture.resolve(FakeCameraSLM(normalized_grid), None).scale == (0.03, 0.04)

        with subtests.test("resolve takes only the spec for an explicit aperture on an SLM"):
            # An SLM owns its centering through slm.grid, so a passed center must be dropped.
            class FakeSLM:
                def __init__(self, grid):
                    self.x_grid, self.y_grid = grid
                    self.aperture = Aperture(grid, "circular", center=(1.0, 2.0))

            passed = Aperture(normalized_grid, (0.01, 0.02), center=(3.0, 4.0))
            resolved = Aperture.resolve(FakeSLM(normalized_grid), passed)
            assert resolved.spec == passed.spec
            assert resolved.center is None


class TestPixel:
    """Tests for the Pixel class."""

    def test_init(self, subtests):
        with subtests.test("a pair is the linear fill per axis"):
            np.testing.assert_allclose(Pixel(10, fill=(0.9, 0.8)).fill, (0.9, 0.8))

        with subtests.test("a scalar is the area fill, the square root on a square pixel"):
            np.testing.assert_allclose(Pixel(10, fill=0.81).fill, (0.9, 0.9))
            np.testing.assert_allclose(Pixel(10, fill=np.array(0.81)).fill, (0.9, 0.9))

        with subtests.test("a scalar on a rectangular pixel is one gap width on both axes"):
            pixel = Pixel((15, 10), fill=0.9)
            assert np.prod(pixel.fill) == pytest.approx(0.9)
            gap = (1 - pixel.fill) * pixel.pitch
            assert gap[0] == pytest.approx(gap[1])
            assert pixel.fill[0] > pixel.fill[1]

        with subtests.test("a gap takes precedence over the fill"):
            np.testing.assert_allclose(Pixel((20, 10), fill=0.5, gap=1).fill, (0.95, 0.9))
            np.testing.assert_allclose(Pixel((20, 10), gap=(2, 3)).fill, (0.9, 0.7))

        with subtests.test("a fill or reflectance out of range raises"):
            for kwargs in ({"fill": 0}, {"fill": 1.1}, {"gap": 10}, {"fill": (0.5, 1.5)}):
                with pytest.raises(ValueError, match="fill"):
                    Pixel(10, **kwargs)
            for reflectance in (-0.1, 1.1):
                with pytest.raises(ValueError, match="Reflectance"):
                    Pixel(10, reflectance=reflectance)

        with subtests.test("a tilt or incidence out of range raises"):
            with pytest.raises(ValueError, match="Tilt"):
                Pixel(10, tilt=(1.2, 1.2))
            with pytest.raises(ValueError, match="Incidence"):
                Pixel(10, incidence=(0.8, 0.8))

    def test_amplitude(self, subtests):
        pitch = np.array([15.0, 10.0])

        with subtests.test("a full pixel at the frequency of a P pixel period is sinc(1/P)"):
            pixel = Pixel(pitch)
            for P in (2, 3, 4, 8):
                assert pixel.amplitude([1 / (P * pitch[0]), 0]) == pytest.approx(np.sinc(1 / P))
                assert pixel.amplitude([0, 1 / (P * pitch[1])]) == pytest.approx(np.sinc(1 / P))

        with subtests.test("a full pixel is dark at every higher order of a flat pattern"):
            orders = np.array([[1, 0, 2, -3], [0, 1, -1, 2]])
            np.testing.assert_allclose(
                Pixel(pitch).amplitude(orders / pitch[:, None]), 0, atol=1e-12
            )

        with subtests.test("the peak is sqrt(reflectance) times the area fill"):
            pixel = Pixel(pitch, fill=(0.9, 0.8), reflectance=0.64)
            assert pixel.amplitude([0, 0]) == pytest.approx(0.8 * 0.72)

        with subtests.test("the pattern is the product of a sinc of the active width per axis"):
            pixel = Pixel(pitch, fill=(0.9, 0.8))
            kxy = np.array([[0.013, -0.04], [0.021, 0.07]])
            expected = 0.72 * np.sinc(0.9 * 15 * kxy[0]) * np.sinc(0.8 * 10 * kxy[1])
            np.testing.assert_allclose(pixel.amplitude(kxy), expected)

        with subtests.test("the output has the shape of one component of kxy"):
            assert Pixel(pitch).amplitude(np.zeros((2, 3, 5))).shape == (3, 5)

        with subtests.test(
            "a tilted pixel at normal incidence peaks at the sine of twice the tilt"
        ):
            pixel = Pixel(pitch, fill=(0.9, 0.8), tilt=(0.1, 0))
            assert pixel.amplitude([np.sin(0.2), 0]) == pytest.approx(0.72)
            assert pixel.amplitude([0, 0]) == pytest.approx(
                0.72 * np.sinc(0.9 * 15 * 2 * np.tan(0.1))
            )

        with subtests.test("a tilted pixel peaks on the specular reflection off its surface"):
            (tilt, incident) = (np.radians(12), np.radians(-34.07))
            diagonal = np.ones(2) / np.sqrt(2)
            pixel = Pixel(pitch, tilt=tilt * diagonal, incidence=np.sin(incident) * diagonal)
            specular = (np.sin(incident + 2 * tilt) - np.sin(incident)) * diagonal
            assert pixel.amplitude(specular) == pytest.approx(1)
            assert pixel.amplitude(specular + 0.01) < 0.99

        with subtests.test("a tilted pixel is dark where the outgoing beam is evanescent"):
            pixel = Pixel(pitch, tilt=(0.1, 0), incidence=(0.5, 0))
            np.testing.assert_array_equal(pixel.amplitude([[0.5, 0.6], [0, 0.9]]), 0)
            assert pixel.amplitude([0.4, 0]) != 0

        with subtests.test("frequencies are measured from the order"):
            kxy = np.array([[0.013, -0.04], [0.021, 0.07]])
            for kwargs in ({"fill": (0.9, 0.8)}, {"tilt": (0.2, 0.1), "incidence": (-0.3, 0)}):
                np.testing.assert_allclose(
                    Pixel(pitch, order=(3, -2), **kwargs).amplitude(kxy),
                    Pixel(pitch, **kwargs).amplitude(kxy + np.array([[3], [-2]]) / pitch[:, None]),
                )

        with subtests.test("the incidence leaves a flat pixel as it is"):
            kxy = np.array([[0.013, -0.04], [0.021, 0.07]])
            np.testing.assert_array_equal(
                Pixel(pitch, incidence=(0.3, 0.2)).amplitude(kxy), Pixel(pitch).amplitude(kxy)
            )

    def test_power(self, subtests):
        pitch = np.array([15.0, 10.0])
        pixel = Pixel(pitch, fill=(0.9, 0.8), reflectance=0.7)

        with subtests.test("power is the squared amplitude"):
            kxy = np.array([[0.013, -0.04], [0.021, 0.07]])
            np.testing.assert_allclose(pixel.power(kxy), pixel.amplitude(kxy) ** 2)

        with subtests.test("all Nyquist zones together hold reflectance times the area fill"):
            orders = np.arange(-2000, 2001)
            for frequency in ((0, 0), (0.3, -0.2)):
                kxy = np.array(frequency)[:, None, None] + np.array(np.meshgrid(orders, orders))
                total = np.sum(pixel.power(kxy / pitch[:, None, None]))
                assert total == pytest.approx(0.7 * 0.72, rel=1e-3)

        with subtests.test("the power of a complex element pattern is real"):

            class Complex(Pixel):
                def amplitude(self, kxy):
                    return 1j * super().amplitude(kxy)

            kxy = np.array([[0.013], [0.021]])
            power = Complex(pitch, fill=(0.9, 0.8), reflectance=0.7).power(kxy)
            assert np.isrealobj(power)
            np.testing.assert_allclose(power, pixel.power(kxy))

    def test_amplitude_gpu(self, has_cupy):
        if not has_cupy:
            pytest.skip("cupy not available")
        import cupy as cp

        pixel = Pixel((15, 10), fill=(0.9, 0.8), reflectance=0.7)
        kxy = np.array([[0.013, -0.04], [0.021, 0.07]])
        out = pixel.amplitude(cp.asarray(kxy))
        assert isinstance(out, cp.ndarray)
        np.testing.assert_allclose(cp.asnumpy(out), pixel.amplitude(kxy))

    def test_resolve(self, subtests):
        class FakeSLM:
            pitch = np.array([15.0, 10.0])
            wav_um = 0.5

        class FakeCameraSLM:
            slm = FakeSLM()

        with subtests.test("None is not modeled"):
            assert Pixel.resolve(FakeSLM(), None) is None

        with subtests.test("a number or pair is the fill, on the pitch of the SLM"):
            pixel = Pixel.resolve(FakeSLM(), 0.9)
            np.testing.assert_allclose(pixel.pitch, FakeSLM.pitch)
            assert np.prod(pixel.fill) == pytest.approx(0.9)
            np.testing.assert_allclose(Pixel.resolve(FakeSLM(), (0.9, 0.8)).fill, (0.9, 0.8))

        with subtests.test("a dict holds the constructor arguments, with the gap in microns"):
            pixel = Pixel.resolve(FakeSLM(), {"gap_um": 0.5, "reflectance": 0.7})
            np.testing.assert_allclose(pixel.fill, (1 - 1 / 15, 0.9))
            assert pixel.reflectance == 0.7

        with subtests.test("a CameraSLM resolves through its SLM"):
            np.testing.assert_allclose(Pixel.resolve(FakeCameraSLM(), 1).pitch, FakeSLM.pitch)

        with subtests.test("a Pixel is copied onto the pitch of the SLM, keeping its subclass"):

            class Custom(Pixel):
                def amplitude(self, kxy):
                    return 0.5 * super().amplitude(kxy)

            passed = Custom(8, fill=(0.9, 0.8), reflectance=0.7)
            resolved = Pixel.resolve(FakeSLM(), passed)
            assert type(resolved) is Custom and resolved is not passed
            assert resolved.power(np.zeros(2)) == pytest.approx(0.25 * 0.7 * 0.72**2)
            np.testing.assert_allclose(resolved.pitch, FakeSLM.pitch)
            np.testing.assert_allclose(passed.pitch, (8, 8))
            np.testing.assert_allclose(resolved.fill, (0.9, 0.8))
            assert resolved.amplitude([0, 0]) == pytest.approx(0.5 * np.sqrt(0.7) * 0.72)

    def test_pickle(self):
        class FakeSLM:
            pitch = np.array([15.0, 10.0])
            wav_um = 0.5

        pixel = Pixel(FakeSLM.pitch, fill=0.9, reflectance=0.7)
        restored = Pixel.resolve(FakeSLM(), pixel.pickle())
        np.testing.assert_allclose(restored.fill, pixel.fill)
        assert restored.reflectance == pixel.reflectance


class TestBinarize:
    """Tests for the binary amplitude encoding of a field."""

    def test_binarize(self, subtests):
        x = np.arange(4096)
        carrier = 2 * np.pi * x / 16.37

        def first_order(mask):
            return np.mean(mask * np.exp(-1j * carrier))

        with subtests.test("a uniform field is on where the cosine of its phase is positive"):
            mask = toolbox.binarize(carrier)
            assert mask.dtype == np.uint8
            np.testing.assert_array_equal(mask, np.cos(carrier) > 0)
            assert abs(first_order(mask)) ** 2 == pytest.approx(1 / np.pi**2, rel=3e-2)

        with subtests.test("the first order follows the amplitude and the phase"):
            full = first_order(toolbox.binarize(carrier))
            for amplitude, phase in ((0.3, 0), (0.7, 1.0), (1, -2.0)):
                order = first_order(toolbox.binarize(carrier + phase, np.full(x.shape, amplitude)))
                assert abs(order / full) == pytest.approx(amplitude, abs=0.06)
                assert np.angle(order / full) == pytest.approx(phase, abs=0.1)

        with subtests.test("zero amplitude is off, and an amplitude past one is full"):
            assert not np.any(toolbox.binarize(carrier, np.zeros(x.shape)))
            np.testing.assert_array_equal(
                toolbox.binarize(carrier, np.full(x.shape, 1.2)), toolbox.binarize(carrier)
            )

    def test_binarize_amplitude(self, subtests):
        """An amplitude alone is diffused into a mask."""
        with subtests.test("the fraction of elements which are on follows the amplitude"):
            for amplitude in (0.1, 0.5, 0.83):
                mask = toolbox.binarize(amplitude=np.full((128, 128), amplitude))
                assert mask.dtype == np.uint8 and set(np.unique(mask)) <= {0, 1}
                assert mask.mean() == pytest.approx(amplitude, abs=0.01)

        with subtests.test("the local fraction follows a ramp"):
            ramp = np.tile(np.linspace(0, 1, 256), (64, 1))
            blocks = toolbox.binarize(amplitude=ramp).reshape(64, 8, 32).mean(axis=(0, 2))
            np.testing.assert_allclose(blocks, ramp.reshape(64, 8, 32).mean(axis=(0, 2)), atol=0.02)

        with subtests.test("zero is off, one is on, and values beyond are clipped"):
            assert not np.any(toolbox.binarize(amplitude=np.full((16, 16), -0.5)))
            assert np.all(toolbox.binarize(amplitude=np.full((16, 16), 1.5)))
