r"""
Helper functions for manipulating phase patterns.
"""

import warnings

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.spatial import Voronoi, distance, voronoi_plot_2d

from slmsuite._logging import make_logger
from slmsuite._plotting import _slmsuite_plt_show
from slmsuite.holography.toolbox._aperture import Aperture as Aperture
from slmsuite.holography.toolbox._pixel import Pixel as Pixel
from slmsuite.misc.math import INTEGER_TYPES, REAL_TYPES
from slmsuite.misc.xp import as_backend, as_numpy, get_array_module

logger = make_logger(__name__)


# Unit definitions.


LENGTH_FACTORS = {
    "m": 1e6,
    "cm": 1e4,
    "mm": 1e3,
    "um": 1,
    "nm": 1e-3,
}
LENGTH_LABELS = {k: k for k in LENGTH_FACTORS}
LENGTH_LABELS["um"] = r"$\mu$m"

# Camera pixel units need only a Camera affine (no pixel pitch).
CAMERA_PIXEL_UNITS = ["ij", "ijraw"]
CAMERA_UNITS = list(CAMERA_PIXEL_UNITS)

BLAZE_LABELS = {
    "rad": (r"$\theta_x$ [rad]", r"$\theta_y$ [rad]"),
    "mrad": (r"$\theta_x$ [mrad]", r"$\theta_y$ [mrad]"),
    "deg": (r"$\theta_x$ [$^\circ$]", r"$\theta_y$ [$^\circ$]"),
    "norm": (r"$k_x/k$", r"$k_y/k$"),
    "kxy": (r"$k_x/k$", r"$k_y/k$"),
    "knm": (r"$k_n$ [pix]", r"$k_m$ [pix]"),
    "freq": (r"$f_x$ [1/pix]", r"$f_y$ [1/pix]"),
    "lpmm": (r"$k_x/2\pi$ [1/mm]", r"$k_y/2\pi$ [1/mm]"),
    "zernike": (r"$x = Z_2 = Z_1^1$ [Zernike rad]", r"$y = Z_1 = Z_1^{-1}$ [Zernike rad]"),
    "ij": (r"Camera $i$ [pix]", r"Camera $j$ [pix]"),
    "ijraw": (r"Sensor $i$ [raw pix]", r"Sensor $j$ [raw pix]"),
}
for prefix, name in zip(["", "mag_"], ["Camera", "Experiment"]):
    for k in LENGTH_FACTORS:
        u = LENGTH_LABELS[k]
        BLAZE_LABELS[prefix + k] = (f"{name} $x$ [{u}]", f"{name} $y$ [{u}]")
        CAMERA_UNITS.append(prefix + k)

BLAZE_UNITS = list(BLAZE_LABELS.keys())


# Unit helper functions.


def convert_blaze_vector(*args, **kwargs):
    """
    Alias for :meth:`~slmsuite.holography.toolbox.convert_vector()`
    for backwards compatibility.
    """
    warnings.warn(
        "The backwards-compatible alias convert_blaze_vector will be deprecated "
        "in favor of convert_vector in a future release."
    )

    if "slm" in kwargs:
        kwargs["hardware"] = kwargs.pop("slm")
        warnings.warn("convert_vector(slm=) was renamed convert_vector(hardware=).")

    return convert_vector(*args, **kwargs)


def convert_blaze_radius(*args, **kwargs):
    """
    Alias for :meth:`~slmsuite.holography.toolbox.convert_radius()`
    for backwards compatibility.
    """
    warnings.warn(
        "The backwards-compatible alias convert_blaze_radius will be deprecated "
        "in favor of convert_radius in a future release."
    )

    if "slm" in kwargs:
        kwargs["hardware"] = kwargs.pop("slm")
        warnings.warn("convert_radius(slm=) was renamed convert_radius(hardware=).")

    return convert_radius(*args, **kwargs)


def convert_vector(vector, from_units="norm", to_units="norm", hardware=None, shape=None):
    r"""
    Helper function for vector unit conversions in the :math:`k`-space of the SLM.

    Currently supported units:

    -  ``"rad"``, ``"mrad"``, ``"deg"``
        Angle at which light is blazed in various units.
        The small angle approximation is assumed.

    -  ``"norm"``, ``"kxy"``
        Blaze :math:`k_x` normalized to wavenumber :math:`k = 2\pi/\lambda`, i.e. :math:`\frac{k_x}{k}`.
        Equivalent to radians ``"rad"`` in the small angle approximation.
        **This is the default** :mod:`slmsuite` **unit.**

    -  ``"knm"``
        Computational blaze units: integer points on the grid of a (potentially padded)
        Fourier transform of the SLM, centered at ``shape/2`` unlike all of the other
        units. See :class:`~slmsuite.holography.algorithms.Hologram`.
        The grid is named with the unit as ``("knm", shape)``; ``"knm"`` alone is the
        SLM's own ``shape``.

    -  ``"freq"``
        Pixel frequency of a grating producing the blaze.
        e.g. 1/16 is a grating with a period of 16 pixels.
        Under these units, the edge of :math:`k`-space is at :math:`\pm 0.5`,
        which makes it useful to program in fractions of the SLM's space.

    -  ``"lpmm"``
        Line pairs per mm or lines per mm of a grating producing the blaze.
        This unit is commonly used to define static diffraction gratings used in spectrometers.

    -  ``"zernike"``
        The phase coefficients **in radians** of the tilt zernike terms
        :math:`x = Z_2 = Z_1^1` and
        :math:`y = Z_1 = Z_1^{-1}` necessary to produce a given blaze.
        The coefficients of these terms are used as weights multiplied directly with
        the normalized Zernike functions :meth:`~slmsuite.holography.toolbox.phase.zernike_sum()`.
        For instance, a weight coefficient of :math:`\pi` would
        produce a wavefront offset of :math:`\pm\pi` across the unit disk.

        These functions are defined within the unit disk, and canonically have amplitude
        of :math:`\pm 1` at the edges.
        The size of the disk when scaled onto the SLM is pulled from the SLM's
        :attr:`~slmsuite.hardware.slms.slm.SLM.aperture` (see
        :attr:`~slmsuite.hardware.slms.slm.SLM.zernike_scaling` and
        :meth:`~slmsuite.hardware.slms.slm.SLM.fit_aperture()`).
        Requires a :class:`~slmsuite.hardware.slms.slm.SLM` or
        :class:`~slmsuite.hardware.cameraslms.FourierSLM` to be passed to ``hardware``.

    -  ``"ij"``
        Camera sensor pixel units, the coordinates of the image array returned by
        :meth:`~slmsuite.hardware.cameras.camera.Camera.get_image()` using numpy ``img[y, x]`` convention.
        When a WOI or binning is applied, the origin is shifted and units are scaled accordingly.
        Requires a :class:`~slmsuite.hardware.cameraslms.FourierSLM` to be passed to ``hardware``,
        unless converting only between camera units (see ``"ijraw"``), in which case a
        :class:`~slmsuite.hardware.cameras.camera.Camera` suffices.
        See :meth:`~slmsuite.hardware.cameraslms.FourierSLM.kxyslm_to_ijcam`
        and :meth:`~slmsuite.hardware.cameraslms.FourierSLM.ijcam_to_kxyslm`.

    -  ``"ijraw"``
        Raw camera sensor pixel units: the **unbinned, un-WOI'd, untransformed** coordinate
        system of the physical sensor, as opposed to ``"ij"`` which lives in the WOI-,
        binning-, and orientation-applied frame of the returned image.  Requires a
        :class:`~slmsuite.hardware.cameras.camera.Camera`
        (or :class:`~slmsuite.hardware.cameraslms.FourierSLM`) to be passed to ``hardware``.
        The mapping to ``"ij"`` is the camera's current window, binning, and orientation.

    -  ``"m"``, ``"cm"``, ``"mm"``, ``"um"``, ``"nm"``
        Camera position in metric length units, relative to the origin of the camera (potentially with WOI applied).
        When a WOI or binning is applied, the origin is shifted and units are scaled accordingly.
        Requires a :class:`~slmsuite.hardware.cameraslms.FourierSLM` to be passed to ``hardware``,
        along with knowledge of the camera pixel size ``pitch_um``.

    -  ``"mag_m"``, ``"mag_cm"``, ``"mag_mm"``, ``"mag_um"``, ``"mag_nm"``
        Scales the corresponding metric length unit according to the value stored in
        :attr:`~slmsuite.hardware.cameraslms.CameraSLM.mag` to match the true
        dimensions of the experiment plane, as opposed to the camera plane.
        Requires a :class:`~slmsuite.hardware.cameraslms.FourierSLM` to be passed to ``hardware``,
        along with knowledge of the camera pixel size ``pitch_um``.

    .. rubric:: 3D Vectors

    If an array of 3D vectors is given, then the depth (:math:`z`) direction is handled
    differently than the field (:math:`xy`).
    Most units use the **normalized focal power** :math:`\frac{\lambda}{f}` on the SLM
    necessary to produce a spot at the defined depth relative to the focal plane.
    There are a few units where this differs:

    -  ``"zernike"``
        The phase coefficient of the :math:`2(x^2 + y^2) - 1 = Z_4 = Z_2^0`
        zernike focus term necessary to focus at the given depth. On an elliptical
        aperture, whose focus term is astigmatic, depth uses the geometric mean of the
        aperture scale.

    -  ``"ij"``
        True cartesian distance relative to the **camera plane** in camera pixels.
        :math:`x` and :math:`y` convert per axis; depth uses the geometric mean of the
        camera pitch.

    -  ``"ijraw"``
        True cartesian distance relative to the **camera plane** in raw (unbinned) sensor
        pixels. This differs from ``"ij"`` by the binning, per axis for :math:`x` and
        :math:`y` and by the geometric mean for depth.

    -  ``"m"``, ``"cm"``, ``"mm"``, ``"um"``, ``"nm"``
        True cartesian distance relative to the **camera plane** in metric units.

    -  ``"mag_m"``, ``"mag_cm"``, ``"mag_mm"``, ``"mag_um"``, ``"mag_nm"``
        True cartesian distance relative to the **experiment plane** in metric units.
        Importantly, :math:`x` and :math:`y` are divided by
        :attr:`~slmsuite.hardware.cameraslms.CameraSLM.mag`,
        while :math:`z` is divided by its square, the longitudinal magnification
        between planes of equal refractive index.

    Some of these units will not make sense in a system with anisotropic focusing, for
    instance due to cylindrical lenses in the optical train.

    Warning
    ~~~~~~~
    The units ``"freq"``, ``"knm"``, and ``"lpmm"`` depend on SLM pixel size,
    so an SLM should be passed to ``hardware``
    (otherwise returns an array of ``nan`` values).
    The unit ``"zernike"`` also requires an SLM.
    The units ``"ij"``, ``"um"``, ``"mag_um"``, and related refer to distance on the
    camera and require calibration data stored in a
    :class:`~slmsuite.hardware.cameraslms.FourierSLM`,
    so this must be passed to ``hardware``.
    The exception is conversions **only between camera units** (e.g. ``"ij"``,
    ``"ijraw"``, ``"um"``), which require no Fourier calibration; a bare
    :class:`~slmsuite.hardware.cameras.camera.Camera` may be passed to ``hardware`` in this
    case. The ``"mag_..."`` units still require a
    :class:`~slmsuite.hardware.cameraslms.FourierSLM` (for its ``mag``).

    Parameters
    ----------
    vector : array_like
        Vectors for which we want to convert units, from ``from_units`` to ``to_units``.
        Processed according to :meth:`format_2vectors()`.
        Can be shape ``(2, N)`` or ``(3, N)``.
    from_units, to_units : str OR ("knm", (int, int))
        Units which we are converting between. See the listed units above for options.
        ``("knm", shape)`` is ``"knm"`` on a computational space of shape ``(h, w)``.
        Defaults to ``"norm"``.
    hardware : :class:`~slmsuite.hardware.slms.slm.SLM` OR :class:`~slmsuite.hardware.cameras.camera.Camera` OR :class:`~slmsuite.hardware.cameraslms.FourierSLM` OR None
        Relevant hardware to pull calibration data from in the case of
        ``"freq"``, ``"knm"``, ``"lpmm"``, or ``"zernike"``.
        If :class:`~slmsuite.hardware.cameraslms.FourierSLM`, the unit ``"ij"`` and other
        length units can be processed too.
        If a bare :class:`~slmsuite.hardware.cameras.camera.Camera`, conversions only
        between camera units (e.g. ``"ij"`` and ``"ijraw"``) are supported.
    shape : (int, int) OR None
        Deprecated. Pass ``("knm", shape)`` as the unit.

    Returns
    -------
    vector_converted : numpy.ndarray
        Result of the unit conversion, in the cleaned format of :meth:`format_2vectors()`.
    """
    if shape is not None:
        warnings.warn("convert_vector(shape=) is deprecated; pass ('knm', shape) as the unit.")

    # Parse each unit into its name and, for "knm", its grid.
    units = []
    for unit in (from_units, to_units):
        grid = shape
        if isinstance(unit, (tuple, list)) and len(unit) == 2 and unit[0] == "knm":
            (unit, grid) = unit
        if not isinstance(unit, str) or unit not in BLAZE_UNITS:
            raise ValueError(
                f"Unit '{unit}' not recognized as a valid unit. "
                f"Options: {BLAZE_UNITS} or ('knm', shape)."
            )
        units.append((unit, None if grid is None or unit != "knm" else format_shape(grid)))
    ((from_units, from_shape), (to_units, to_shape)) = units

    # Parse vectors.
    vector_parsed = format_vectors(vector, expected_dimension=2, handle_dimension="pass").astype(
        float
    )

    if from_units == to_units and from_shape == to_shape:
        return vector_parsed

    vector_xy = vector_parsed[:2, :]
    if vector_parsed.shape[0] > 2:
        vector_z = vector_parsed[[2], :]
    else:
        vector_z = None

    # Determine which hardware was passed, duck typed to avoid a circular import.
    if hasattr(hardware, "slm") and hasattr(hardware, "cam"):  # CameraSLM
        cameraslm, slm, cam = hardware, hardware.slm, hardware.cam
    elif hasattr(hardware, "_get_ijcam_to_ijraw"):  # bare Camera
        cameraslm, slm, cam = None, None, hardware
    elif hasattr(hardware, "set_phase"):  # bare SLM
        cameraslm, slm, cam = None, hardware, None
    else:  # None / unknown
        cameraslm, slm, cam = None, None, None

    # Camera-only conversions skip the kxy round-trip and need no CameraSLM.
    camera_only = from_units in CAMERA_UNITS and to_units in CAMERA_UNITS

    if from_units in CAMERA_UNITS or to_units in CAMERA_UNITS:
        if cam is None:
            logger.warning(
                "A Camera or CameraSLM must be passed as hardware for conversion '%s' to '%s'",
                from_units,
                to_units,
            )
            return np.full_like(vector_parsed, np.nan)

        if not camera_only and (cameraslm is None or "fourier" not in cameraslm.calibrations):
            logger.warning(
                "A Fourier-calibrated CameraSLM must be passed as hardware "
                "for conversion '%s' to '%s'",
                from_units,
                to_units,
            )
            return np.full_like(vector_parsed, np.nan)

        # "mag_..." units require the CameraSLM magnification.
        if ("mag_" in from_units or "mag_" in to_units) and cameraslm is None:
            logger.warning(
                "A CameraSLM must be passed as hardware for 'mag_...' conversion '%s' to '%s'",
                from_units,
                to_units,
            )
            return np.full_like(vector_parsed, np.nan)

        cam_pitch_um = cam.pitch_um

        if cam_pitch_um is None:
            # Only length (non-pixel) camera units need the pixel pitch.
            if (from_units in CAMERA_UNITS and from_units not in CAMERA_PIXEL_UNITS) or (
                to_units in CAMERA_UNITS and to_units not in CAMERA_PIXEL_UNITS
            ):
                logger.warning(
                    "Camera must have filled attribute pitch_um for conversion '%s' to '%s'",
                    from_units,
                    to_units,
                )
                return np.full_like(vector_parsed, np.nan)
        else:
            cam_pitch_um = format_2vectors(cam_pitch_um)
            # Depth in camera units is in geometric-mean pixels, ambiguous for rectangular ones.
            cam_depth_pitch_um = float(np.sqrt(np.prod(cam_pitch_um)))

    # Generate conversion factors for various units.
    if from_units == "freq" or to_units == "freq":
        if slm is None:
            logger.warning("slm is required for unit 'freq'")
            pitch_um = np.nan
            wav_um = np.nan
        else:
            pitch_um = format_2vectors(slm.pitch_um)
            wav_um = slm.wav_um

    if from_units == "lpmm" or to_units == "lpmm":
        if slm is None:
            logger.warning("slm is required for units 'lpmm'")
            wav_um = np.nan
        else:
            wav_um = slm.wav_um

    if from_units == "knm" or to_units == "knm":
        if slm is None:
            logger.warning("slm is required for unit 'knm'")
            pitch = np.nan
        else:
            pitch = format_2vectors(slm.pitch)

        # Each side's grid as (w, h), the SLM's own unless a shape is given.
        default = (np.nan, np.nan) if slm is None else slm.shape
        (from_wh, to_wh) = (
            format_2vectors(np.flip(np.array(default if s is None else s, dtype=float)))
            for s in (from_shape, to_shape)
        )

    if from_units == "zernike" or to_units == "zernike":
        if slm is None:
            logger.warning("slm is required for unit 'zernike'")
            zernike_scale = np.nan
        else:
            zernike_scale = format_2vectors(2 * np.pi * np.reciprocal(slm.aperture.scale))
        # Focus scales with the square of the aperture; the geometric mean for an ellipse.
        zernike_depth_scale = float(np.prod(zernike_scale))

    if "ijraw" in (from_units, to_units):
        # Camera affine for "ijraw" xy; depth uses the geometric mean of the binning.
        ijcam_to_ijraw = cam._get_ijcam_to_ijraw()
        ijraw_z_scale = float(np.sqrt(np.prod(cam.binning)))

    # XY

    # Convert the xy input to its domain intermediate ("kxy" or "ijcam" pixels).
    if from_units == "norm" or from_units == "kxy" or from_units == "rad":
        rad = vector_xy
    elif from_units == "mrad":
        rad = vector_xy / 1000
    elif from_units == "deg":
        rad = vector_xy * np.pi / 180
    elif from_units == "knm":
        rad = (vector_xy - from_wh / 2.0) / (pitch * from_wh)
    elif from_units == "freq":
        rad = vector_xy * wav_um / pitch_um
    elif from_units == "lpmm":
        rad = vector_xy * wav_um / 1000
    elif from_units == "zernike":
        rad = vector_xy / zernike_scale
    elif from_units == "ij":
        ij = vector_xy
    elif from_units == "ijraw":
        ij = ijcam_to_ijraw.inv @ vector_xy
    elif from_units in CAMERA_UNITS:
        unit = from_units.split("_")[-1]
        if "mag_" in from_units:
            vector_xy = vector_xy * cameraslm.mag
        ij = vector_xy * LENGTH_FACTORS[unit] / cam_pitch_um

    # Bridge the "ijcam" pixel and "kxy" domains, only when crossing between them.
    if from_units in CAMERA_UNITS and to_units not in CAMERA_UNITS:
        rad = cameraslm.ijcam_to_kxyslm(ij)
    elif to_units in CAMERA_UNITS and from_units not in CAMERA_UNITS:
        ij = cameraslm.kxyslm_to_ijcam(rad)

    # Convert the domain intermediate to the desired xy output units.
    if to_units == "norm" or to_units == "kxy" or to_units == "rad":
        vector_xy = rad
    elif to_units == "mrad":
        vector_xy = rad * 1000
    elif to_units == "deg":
        vector_xy = rad * 180 / np.pi
    elif to_units == "knm":
        vector_xy = rad * (pitch * to_wh) + to_wh / 2.0
    elif to_units == "freq":
        vector_xy = rad * pitch_um / wav_um
    elif to_units == "lpmm":
        vector_xy = rad * 1000 / wav_um
    elif to_units == "zernike":
        vector_xy = rad * zernike_scale
    elif to_units == "ij":
        vector_xy = ij
    elif to_units == "ijraw":
        vector_xy = ijcam_to_ijraw @ ij
    elif to_units in CAMERA_UNITS:
        unit = to_units.split("_")[-1]
        vector_xy = ij * cam_pitch_um / LENGTH_FACTORS[unit]
        if "mag_" in to_units:
            vector_xy = vector_xy / cameraslm.mag

    # Z

    if vector_z is not None:
        # Convert the z input to its domain intermediate ("focal power" or "ijcam" depth).
        if from_units == "ij":
            z_ij = vector_z
        elif from_units == "ijraw":
            z_ij = vector_z / ijraw_z_scale
        elif from_units in CAMERA_UNITS:
            unit = from_units.split("_")[-1]
            z_ij = vector_z * LENGTH_FACTORS[unit] / cam_depth_pitch_um
            if "mag_" in from_units:
                z_ij = z_ij * cameraslm.mag**2
        elif from_units == "zernike":
            focal_power = vector_z * ((8 * np.pi) / zernike_depth_scale)
        else:
            focal_power = vector_z

        # Bridge the "ijcam" depth and "focal power" domains, only when crossing between them.
        if from_units in CAMERA_UNITS and to_units not in CAMERA_UNITS:
            focal_power = cameraslm._ijcam_to_kxyslm_depth(z_ij)
        elif to_units in CAMERA_UNITS and from_units not in CAMERA_UNITS:
            z_ij = cameraslm._kxyslm_to_ijcam_depth(focal_power)

        # Convert the domain intermediate to the desired z output units.
        if to_units == "ij":
            vector_z = z_ij
        elif to_units == "ijraw":
            vector_z = z_ij * ijraw_z_scale
        elif to_units in CAMERA_UNITS:
            unit = to_units.split("_")[-1]
            vector_z = z_ij * cam_depth_pitch_um / LENGTH_FACTORS[unit]
            if "mag_" in to_units:
                vector_z = vector_z / cameraslm.mag**2
        elif to_units == "zernike":
            vector_z = focal_power * (zernike_depth_scale / (8 * np.pi))
        else:
            vector_z = focal_power

        return np.vstack((vector_xy, vector_z))
    else:
        return vector_xy


def print_blaze_conversions(vector, from_units="norm", **kwargs):
    """
    Helper function to understand unit conversions.
    Prints all the supported unit conversions for a given vector.
    See :meth:`convert_vector()`.

    Parameters
    ----------
    vector : array_like
        Vector to convert. See :meth:`format_2vectors()` for format.
    from_units : str
        Units of ``vector``, i.e. units to convert from.
    **kwargs
        Passed to :meth:`convert_vector()`.
    """
    for unit in BLAZE_UNITS:
        result = convert_vector(vector, from_units=from_units, to_units=unit, **kwargs)

        print(f"'{unit}' : {result.T[0, :]}")


def convert_affine(from_units="norm", to_units="norm", hardware=None):
    r"""
    The affine map :math:`\vec{y} = M \vec{x} + \vec{b}` that :meth:`convert_vector`
    applies to lateral vectors between two units.

    Every conversion is affine, so :math:`M` and :math:`\vec{b}` are recovered exactly by
    converting the origin and the two unit vectors.

    Parameters
    ----------
    from_units, to_units : str OR ("knm", (int, int))
        Passed to :meth:`convert_vector`.
    hardware : :class:`~slmsuite.hardware.slms.slm.SLM` OR :class:`~slmsuite.hardware.cameraslms.FourierSLM` OR None
        Passed to :meth:`convert_vector`.

    Returns
    -------
    (numpy.ndarray, numpy.ndarray)
        ``M`` of shape ``(2, 2)`` and ``b`` of shape ``(2, 1)``, as
        :meth:`~slmsuite.hardware.cameraslms.FourierSLM.fourier_calibrate_analytic` takes
        them. ``nan`` when the conversion is unavailable.
    """
    probe = convert_vector(
        np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), from_units, to_units, hardware=hardware
    )
    return (probe[:2, 1:] - probe[:2, [0]], probe[:2, [0]])


def convert_radius(
    radius, from_units="norm", to_units="norm", hardware=None, shape=None, form="scalar"
):
    r"""
    Converts a radius between units, accounting for anisotropic conversions.

    The radius is treated as the ellipse :math:`A = M \, \mathrm{diag}(r_x, r_y)`, where
    :math:`M` is the linear part of :meth:`convert_affine` between the two units.
    Rectangular pixels or a rotated or sheared Fourier calibration make :math:`A`
    anisotropic; ``form`` selects how it is reported.

    Parameters
    ----------
    radius : float OR (float, float)
        The radius to convert, isotropic or along ``(x, y)`` of ``from_units``.
    from_units, to_units : str OR ("knm", (int, int))
        Passed to :meth:`convert_vector`.
    hardware : :class:`~slmsuite.hardware.slms.slm.SLM` OR :class:`~slmsuite.hardware.cameraslms.FourierSLM` OR None
        Passed to :meth:`convert_vector`.
    shape : (int, int) OR None
        Deprecated; see :meth:`convert_vector`.
    form : {"scalar", "grid", "eigenvalue"}
        -  ``"scalar"``
            The area-preserving radius :math:`\sqrt{|\det A|}`.

        -  ``"grid"``
            The ``(x, y)`` extent along the axes of ``to_units``: the row norms of
            :math:`A`, which are both the half-widths of the ellipse's bounding box and
            its marginal radii.

        -  ``"eigenvalue"``
            The principal radii of the ellipse: the singular values of :math:`A`, in
            descending order and not in axis order.

    Returns
    -------
    float OR numpy.ndarray
        A float for ``"scalar"`` and shape ``(2,)`` for ``"grid"`` and ``"eigenvalue"``.
        ``nan`` when the conversion is unavailable.
    """
    if shape is not None:
        warnings.warn("convert_radius(shape=) is deprecated; pass ('knm', shape) as the unit.")
        (from_units, to_units) = (
            ("knm", shape) if isinstance(unit, str) and unit == "knm" else unit
            for unit in (from_units, to_units)
        )

    (M, _) = convert_affine(from_units, to_units, hardware)
    A = M * np.ravel(radius)
    finite = np.all(np.isfinite(A))

    if form == "scalar":
        return float(np.sqrt(np.abs(np.linalg.det(A)))) if finite else np.nan
    elif form == "grid":
        return np.linalg.norm(A, axis=1)
    elif form == "eigenvalue":
        return np.linalg.svd(A, compute_uv=False) if finite else np.full(2, np.nan)
    raise ValueError(f"form '{form}' not recognized; use 'scalar', 'grid' or 'eigenvalue'.")


# Windows creation functions. Windows are views into 2D arrays.


def window_slice(window, shape=None, centered=False, circular=False):
    """
    Parses the slices that describe the window's view into the larger 2D array.

    Parameters
    ----------
    window : (int, int, int, int) OR (array_like, array_like) OR array_like OR None
        A number of formats are accepted:

        - List in ``(x, w, y, h)`` format, where ``w`` and ``h`` are the width and height of
          the region and  ``(x,y)`` is the upper-left coordinate.

            - If ``centered``, then ``(x,y)`` is instead the center of the region to imprint.
            - If ``circular``, then an elliptical region circumscribed by the rectangular region is returned.

        - Tuple containing arrays of identical length corresponding to y and x indices of points in the window.
          ``centered`` and ``circular`` are ignored.
        - Boolean array of same ``shape`` as ``matrix``; the window is defined where ``True`` pixels are.
          ``centered`` and ``circular`` are ignored.
        - If ``None``, the window is the full slice of the 2D array.

    shape : (int, int) OR None
        The (height, width) of the array that the window is a view into.
        If not ``None``, indices beyond those allowed by ``shape`` will be clipped.
    centered : bool
        See ``window``. The window is indexed like an FFT, so ``(x,y)`` lands at
        offset ``w // 2``; an even-width window is not symmetric about it.
    circular : bool
        See ``window``.

    Returns
    -------
    slice_ : (slice, slice) OR (array_like, array_like) OR (array_like)
        The slice for the window.
    """
    if shape is not None:
        shape = format_shape(shape)

    # Case 0: No window, so return the full slice.
    if window is None:
        slice_ = (slice(None), slice(None))
    # Case 3: Boolean mask. Tested before cases 1 and 2, as a 2- or 4-row mask has their length.
    elif _is_mask(window):
        slice_ = window
    # Case 1: (x, w, y, h) format
    elif len(window) == 4:
        # Windows are indexed like an FFT: the center sits at offset w // 2.
        (dx, dy) = (int(window[1]) // 2, int(window[3]) // 2)

        xi = int(window[0]) - (dx if centered else 0)
        xf = xi + int(window[1])
        yi = int(window[2]) - (dy if centered else 0)
        yf = yi + int(window[3])

        xc = xi + dx
        yc = yi + dy

        if shape is not None:
            [xi, xf] = np.clip([xi, xf], 0, shape[1])
            [yi, yf] = np.clip([yi, yf], 0, shape[0])

        if circular:  # If a circular window is desired, compute this.
            x_list = np.arange(xi, xf)
            y_list = np.arange(yi, yf)
            x_grid, y_grid = np.meshgrid(x_list, y_list)

            rr_grid = (window[3] ** 2) * np.square(x_grid.astype(float) - xc) + (
                window[1] ** 2
            ) * np.square(y_grid.astype(float) - yc)

            mask_grid = rr_grid <= (window[1] ** 2) * (window[3] ** 2) / 4.0

            # Pass things back through window_slice to crop the circle, should the user
            # have given values that are out of bounds.
            return window_slice((y_grid[mask_grid], x_grid[mask_grid]), shape=shape)
        else:  # Otherwise, return square slices in the python style.
            slice_ = (slice(yi, yf), slice(xi, xf))
    # Case 2: (y_ind, x_ind) format
    elif len(window) == 2:
        # Prepare the lists
        y_ind = np.ravel(window[0])
        x_ind = np.ravel(window[1])
        if shape is not None:
            x_ind = np.clip(x_ind, 0, shape[1] - 1)
            y_ind = np.clip(y_ind, 0, shape[0] - 1)
        slice_ = (y_ind, x_ind)
    # Case 4: Any other 2D array passes through as an index array.
    elif np.ndim(window) == 2:
        slice_ = window
    else:
        raise ValueError("Unrecognized format for `window`.")

    return slice_


def _is_mask(window):
    """Whether ``window`` is a 2D boolean mask, on any backend."""
    return getattr(window, "dtype", None) == bool and getattr(window, "ndim", 0) == 2  # noqa: E721 (numpy dtype, not a type)


def window_extent(window, padding_frac=0, padding_pix=0):
    """
    Find a rectangle that covers the active region of the 2D boolean mask ``window``.

    Parameters
    ----------
    window : numpy.ndarray<bool> OR (int, int, int, int) OR (array_like, array_like)
        Boolean mask of shape ``(height, width)``, a rectangle ``(x, w, y, h)``,
        or ``(y_indices, x_indices)`` lists of active pixels.
    padding_frac : float
        If this default window has width ``w`` and height ``h``,
        ``padding_frac`` proportionally changes these dimensions all sides.
        For instance, ``padding_frac=.5`` would modify the dimensions to be
        ``w = 1.5w`` and ``h = 1.5h`` and adjust the position of the window
        accordingly to keep it centered on the same region.
    padding_pix : float
        Additional padding to add, in pixels.
        This is applied after ``padding_frac``.

    Returns
    -------
    window_extent : (int, int, int, int)
        A rectangle centered on the active region of ``window``
        in the format ``(x, w, y, h)`` where
        ``(x, y)`` is the upper left coordinate, and
        ``(w, h)`` define the extent.
        For a boolean mask, this result is clipped to be within ``shape`` of the window.
    """
    limits = []
    is_mask = _is_mask(window)
    if is_mask:
        window = as_numpy(window)

    # For each axis...
    for a in [0, 1]:
        if len(window) == 4 and not is_mask:  # Handle the (x, w, y, h) case
            b = 2 * a
            limit = np.array([window[b], window[b] + window[b + 1]])
        elif len(window) == 2 and not is_mask:  # Handle two list case: window = (y_ind, x_ind)
            limit = np.array([np.amin(window[1 - a]), np.amax(window[1 - a]) + 1])
        elif np.ndim(window) == 2:  # Handle the boolean array case
            collapsed = np.where(np.any(window, axis=a))  # Collapse the other axis
            limit = np.array([np.amin(collapsed), np.amax(collapsed) + 1])
        else:
            raise ValueError("Unrecognized format for `window`.")

        # Add padding if desired.
        padding_ = int((np.floor(np.diff(limit) * padding_frac / 2) + padding_pix).item())
        limit += np.array([-padding_, padding_])

        # Clip the padding to shape.
        if isinstance(window, np.ndarray) and np.ndim(window) == 2:
            limit = np.clip(limit, 0, window.shape[1 - a])

        limits.append(tuple(limit))

    # Return desired format.
    return (limits[0][0], limits[0][1] - limits[0][0], limits[1][0], limits[1][1] - limits[1][0])


def voronoi_windows(grid, vectors, radius=None, plot=False):
    r"""
    Returns boolean array windows corresponding to the Voronoi cells for a set of vectors.
    These boolean array windows are in the style of :meth:`~slmsuite.holography.toolbox.imprint()`.
    The ith window corresponds to the Voronoi cell centered around the ith vector.

    Note
    ~~~~
    The :meth:`cv2.fillConvexPoly()` function used to fill each window dilates
    slightly outside the window bounds. To avoid pixels belonging to multiple windows
    simultaneously, we crop away previously-assigned pixels from new windows while these are
    being iteratively generated. As a result, windows earlier in the list will be slightly
    larger than windows later in the list.

    Parameters
    ----------
    grid : (array_like, array_like) OR :class:`~slmsuite.hardware.slms.slm.SLM` OR (int, int)
        Meshgrids of normalized :math:`\frac{x}{\lambda}` coordinates
        corresponding to SLM pixels, in ``(x_grid, y_grid)`` form.
        These are precalculated and stored in any :class:`~slmsuite.hardware.slms.slm.SLM`, so
        such a class can be passed instead of the grids directly.
        If an ``(int, int)`` is passed, this is assumed to be the shape of the device, and
        ``vectors`` are **assumed to be in pixel units instead of normalized units**.
    vectors : array_like
        Points to Voronoi-ify.
        Cleaned with :meth:`~slmsuite.holography.toolbox.format_2vectors()`.
    radius : float
        Cells on the edge of the set of cells might be very large. This parameter bounds
        the cells with a boolean and to the aperture of the given ``radius``.
    plot : int OR bool
        Whether to plot the resulting Voronoi diagram with
        :meth:`scipy.spatial.voronoi_plot_2d()`, at ``1`` and above.

    Returns
    -------
    list of numpy.ndarray
        The resulting windows.
    """
    vectors = format_2vectors(vectors)

    if (
        isinstance(grid, (list, tuple))
        and isinstance(grid[0], INTEGER_TYPES)
        and isinstance(grid[1], INTEGER_TYPES)
    ):
        shape = grid
    else:
        (x_grid, y_grid) = _process_grid(grid)

        shape = x_grid.shape

        x_list = x_grid[0, :]
        y_list = y_grid[:, 0]

        vectors = np.vstack(
            (
                np.interp(vectors[0, :], x_list, np.arange(shape[1])),
                np.interp(vectors[1, :], y_list, np.arange(shape[0])),
            )
        )

    # Half shape data.
    hsx = shape[1] / 2
    hsy = shape[0] / 2

    # Add additional points in a diamond outside the shape of interest to cause all
    # windows of interest to be finite.
    vectors_voronoi = np.concatenate(
        (
            vectors.T,
            np.array([[hsx, -3 * hsy], [hsx, 5 * hsy], [-3 * hsx, hsy], [5 * hsx, hsy]]),
        )
    )

    vor = Voronoi(vectors_voronoi, furthest_site=False)

    if plot >= 1:
        sx = shape[1]
        sy = shape[0]

        # Use the built-in scipy function to plot a visualization of the windows.
        voronoi_plot_2d(vor)

        # Plot a bounding box corresponding to the grid.
        plt.plot(np.array([0, sx, sx, 0, 0]), np.array([0, 0, sy, sy, 0]), "r")

        # Format and show the plot.
        plt.xlim(-0.05 * sx, 1.05 * sx)
        plt.ylim(1.05 * sy, -0.05 * sy)
        plt.gca().set_aspect("equal")
        plt.title("Voronoi Cells")
        _slmsuite_plt_show(name="voronoi_windows")

    # Gather data from scipy Voronoi and return as a list of boolean windows.
    N = np.shape(vectors)[1]
    filled_regions = []
    already_filled = np.zeros(shape, dtype=np.uint8)

    for x in range(N):
        point = tuple(np.rint(vor.points[x]).astype(np.int32))
        region = vor.regions[vor.point_region[x]]
        pts = np.rint(vor.vertices[region]).astype(np.int32)

        canvas1 = np.zeros(shape, dtype=np.uint8)
        cv2.fillConvexPoly(canvas1, pts, 255, cv2.LINE_4)

        # Crop the window to with a given radius, if desired.
        if radius is not None and radius > 0:
            canvas2 = np.zeros(shape, dtype=np.uint8)
            cv2.circle(canvas2, point, int(np.ceil(radius)), 255, -1)

            filled_regions.append((canvas1 > 0) & (canvas2 > 0) & np.logical_not(already_filled))
        else:
            filled_regions.append((canvas1 > 0) & np.logical_not(already_filled))

        already_filled |= filled_regions[-1]

    return filled_regions


# Phase pattern collation and manipulation. Uses windows.


def imprint(
    matrix,
    window,
    function,
    grid=None,
    imprint_operation="replace",
    centered=False,
    circular=False,
    clip=True,
    transform=0,
    shift=(0, 0),
    **kwargs,
):
    r"""
    Imprints a region (defined by ``window``) of a ``matrix`` with a ``function`` in-place.
    This ``function`` must be in the style of :mod:`~slmsuite.holography.toolbox.phase`
    phase helper functions, which expect a ``grid`` parameter to define the coordinate basis
    (see :meth:`~slmsuite.holography.toolbox.phase.blaze()` or
    :meth:`~slmsuite.holography.toolbox.phase.lens()`).

    For instance, we can imprint a blaze on a 200 by 200 pixel region
    of the SLM with:

    .. highlight:: python
    .. code-block:: python

        canvas = np.zeros(shape=slm.shape)  # Matrix to imprint onto.
        window = [200, 200, 200, 200]  # Region of the matrix to imprint [x, w, y, h].
        toolbox.imprint(
            canvas, window=window, function=toolbox.phase.blaze, grid=slm, vector=(0.001, 0.001)
        )

    See also :ref:`examples`.

    Parameters
    ----------
    matrix : numpy.ndarray
        The data to imprint a ``function`` onto.
        This operation occurs in-place (original array is modified).
    window
        Passed to :meth:`~slmsuite.holography.toolbox.window_slice()`.
        See :meth:`~slmsuite.holography.toolbox.window_slice()` for various options.
    function : function OR float
        A function in the style of :mod:`~slmsuite.holography.toolbox` helper functions,
        which accept ``grid`` as the first argument.

        Note
        ~~~~
        2D functions in :mod:`~slmsuite.holography.analysis.fitfunctions`
        are also of this style.

        Note
        ~~~~
        Also accepts floating point values, in which case the value is simply added.
    grid : (array_like, array_like) OR :class:`~slmsuite.hardware.slms.slm.SLM` OR None
        Meshgrids of normalized :math:`\frac{x}{\lambda}` coordinates
        corresponding to SLM pixels, in ``(x_grid, y_grid)`` form.
        These are precalculated and stored in any :class:`~slmsuite.hardware.slms.slm.SLM`, so
        such a class can be passed instead of the grids directly if a
        :mod:`~slmsuite.holography.toolbox` function is used.
        ``None`` can only be passed if a float is passed as ``function``.
    imprint_operation : {"replace" OR "add"}
        Decides how the ``function`` is imparted to the ``matrix``.

        - If ``"replace"``, then the values of ``matrix``
          inside ``window`` are replaced with ``function``.
        - If ``"add"``, then these are instead added together
          (useful, for instance, for adding global blazes).

    centered
        See :meth:`~slmsuite.holography.toolbox.window_slice()`.
    circular
        See :meth:`~slmsuite.holography.toolbox.window_slice()`.
    clip : bool
        Whether to clip the imprint region if it exceeds the size of ``matrix``.
        If ``False``, then an error is raised when the size is exceeded.
        If ``True``, then the out-of-range pixels are cropped from the window.
    transform : float or ((float, float), (float, float))
       Passed to :meth:`transform_grid`, operating on the cropped imprint grid.
       This is left as an option such that the user does not have to transform the
       entire ``grid`` to satisfy a tiny imprinted patch.
       See :meth:`transform_grid` for more details.
    shift : (float, float) OR None OR True
       Passed to :meth:`transform_grid`, operating on the cropped imprint grid.
       This is left as an option such that the user does not have to transform the
       entire ``grid`` to satisfy a tiny imprinted patch.
       If ``True``, the shift is minus the mean of the cropped grid.
       See :meth:`transform_grid` for more details.
    **kwargs :
        For passing additional arguments accepted by ``function``.

    Returns
    -------
    matrix : numpy.ndarray
        The modified image. Note that the matrix is modified in place, and this return
        is merely a copy of the user's pointer to the data.

    Raises
    ------
    ValueError
        If invalid ``window`` or ``imprint_operation`` are provided.
    """
    # Format the grid.
    if grid is not None:
        (x_grid, y_grid) = _process_grid(grid)

    # Get slices for the window in the matrix.
    shape = matrix.shape if clip else None
    slice_ = window_slice(window, shape=shape, centered=centered, circular=circular)

    if not clip and window is not None and isinstance(slice_, tuple):
        for index, limit in zip(slice_, matrix.shape):
            if isinstance(index, slice):
                out_of_range = index.start < 0 or index.stop > limit
            else:
                out_of_range = np.any(index < 0) or np.any(index >= limit)
            if out_of_range:
                raise ValueError(
                    f"Imprint window extends past the matrix of shape {matrix.shape}. "
                    "Pass clip=True to crop the window."
                )

    # Decide whether to treat function as a float.
    is_float = isinstance(function, REAL_TYPES)

    if not is_float and grid is None:
        raise ValueError("grid cannot be None if a function is given; None is a float-only option.")

    # Evaluate the function on the windowed grid. The grid and the canvas need not
    # share a backend (a GPU slm.grid is often imprinted onto a host matrix), so land
    # the result on the canvas' backend before writing it in.
    if not is_float:
        grid_slice = as_backend(slice_, get_array_module(x_grid)) if _is_mask(slice_) else slice_
        function = as_backend(
            function(
                transform_grid((x_grid[grid_slice], y_grid[grid_slice]), transform, shift), **kwargs
            ),
            get_array_module(matrix),
        )

    if _is_mask(slice_):
        slice_ = as_backend(slice_, get_array_module(matrix))

    # Modify the matrix.
    if imprint_operation == "replace":
        matrix[slice_] = function
    elif imprint_operation == "add":
        matrix[slice_] += function
    else:
        raise ValueError(f"Unrecognized imprint operation {imprint_operation}.")

    return matrix


# Binary encoding.


def binarize(phase=None, amplitude=None):
    r"""
    Encodes a field as a binary mask, which a one-bit SLM displays as it is.

    With a ``phase``, this is the binary amplitude hologram of
    `Lee <https://doi.org/10.1364/AO.18.003661>`_: an element is on where
    :math:`\cos\phi > \sqrt{1 - a^2}`. The field appears in the first order of whatever
    carrier grating ``phase`` includes (see
    :meth:`~slmsuite.holography.toolbox.phase.blaze`), holding at most
    :math:`1/\pi^2` of the power.

    With an ``amplitude`` alone, the mask is its Floyd-Steinberg error diffusion: the
    local fraction of elements which are on follows the amplitude, so an imaging
    system which does not resolve the elements images an intensity that follows its
    square.

    Parameters
    ----------
    phase : array_like OR None
        Phase :math:`\phi` of the field in radians, carrier included.
    amplitude : array_like OR None
        Amplitude :math:`a` of the field, clipped to :math:`[0, 1]`. ``None`` is
        uniform, at 1. Alone, it is of shape ``(h, w)``, and is rounded to 256 levels
        and diffused on the host.

    Returns
    -------
    numpy.ndarray OR cupy.ndarray
        ``uint8`` mask of the shape and backend of the input.
    """
    xp = get_array_module(amplitude if phase is None else phase)
    if phase is None:
        levels = np.rint(255 * np.clip(as_numpy(amplitude), 0, 1)).astype(np.uint8)
        return as_backend(np.array(Image.fromarray(levels).convert("1"), dtype=np.uint8), xp)
    if amplitude is None:
        return (xp.cos(phase) > 0).astype(xp.uint8)
    amplitude = xp.clip(xp.asarray(amplitude), 0, 1)
    return (xp.cos(phase) > xp.sqrt(1 - amplitude**2)).astype(xp.uint8)


# Vector helper functions.


def format_vectors(vectors, expected_dimension=2, handle_dimension="pass"):
    """
    Validates that an array of M-dimensional vectors is a ``numpy.ndarray`` of shape ``(M, N)``.
    Handles shaping and transposing if, for instance, tuples or row vectors are passed.

    Parameters
    ----------
    vectors : array_like
        M-vector or array of M-vectors to process. Desires shape of ``(M, N)``.
    expected_dimension : int
        Dimension of the system, i.e. ``M``.
    handle_dimension : {"error", "crop", "pass"}
        If an array of vectors with larger dimensionality than
        ``expected_dimension = M`` is provided, decides how to handle these:

        - ``"error"`` Raises an error if not ``(M, N)``.

        - ``"crop"`` Crops the higher dimensions and returns ``(M, N)``.

        - ``"pass"`` Returns ``(K, N)`` if ``K`` is greater than or equal to ``M``.

        If the array has smaller dimensionality than expected, an error is always raised.

    Returns
    -------
    vectors : numpy.ndarray
        Cleaned column vector(s). Shape of ``(M, N)``.

    Raises
    ------
    ValueError
        If the vector input was inappropriate.
    """
    # Parse expected_dimension
    expected_dimension = int(expected_dimension)

    # Parse handle_dimension
    options_dimension = ["error", "crop", "pass"]
    if handle_dimension not in options_dimension:
        raise ValueError(
            f"handle_dimension option '{handle_dimension}' not recognized. "
            f"Must be one of '{options_dimension}'."
        )

    # Convert to np.array and squeeze
    vectors = np.squeeze(vectors)

    # Handle the singleton cases.
    if len(vectors.shape) == 1:
        vectors = vectors[:, np.newaxis]
    elif len(vectors.shape) == 2 and vectors.shape[0] == 1:
        vectors = vectors.T

    # Make sure that we are an array of N M-vectors.
    if len(vectors.shape) != 2:
        raise ValueError(f"Wrong dimension {vectors.shape} for vectors.")

    if vectors.shape[0] == expected_dimension:
        pass
    elif vectors.shape[0] > expected_dimension:  # Handle unexpected case.
        if handle_dimension == "pass":
            pass
        elif handle_dimension == "crop":
            if vectors.shape[0] > expected_dimension:
                vectors = vectors[:expected_dimension, :]
            else:
                raise ValueError(
                    f"{vectors.shape[0]}-vectors too small to crop to {expected_dimension}-vectors."
                )
        elif handle_dimension == "error":
            raise ValueError(
                f"Expected {expected_dimension}-vectors. Found {vectors.shape[0]}-vectors."
            )
    else:
        raise ValueError(
            f"Expected {expected_dimension}-vectors. Found {vectors.shape[0]}-vectors."
        )

    return vectors


def format_2vectors(vectors):
    """
    Validates that an array of 2-dimensional vectors is a ``numpy.ndarray`` of shape ``(2, N)``.
    Handles shaping and transposing if, for instance, tuples or row vectors are passed.
    This is a wrapper of :meth:`format_vectors` for backwards compatibility.

    Parameters
    ----------
    vectors : array_like
        2-vector or array of 2-vectors to process. Desires shape of ``(2, N)``.
        Uses the ``"crop"`` keyword of :meth:`format_vectors`.

    Returns
    -------
    vectors : numpy.ndarray
        Cleaned column vector(s). Shape of ``(2, N)``.

    Raises
    ------
    ValueError
        If the vector input was inappropriate.
    """
    return format_vectors(vectors, expected_dimension=2, handle_dimension="crop")


def build_affine(
    f_eff,
    units="ij",
    theta=0,
    shear_angle=0,
    offset=(0, 0),
    cam_pitch_um=None,
    wav_um=None,
):
    r"""
    Builds an affine transformation :math:`\vec{y} = M \cdot \vec{x} + \vec{b}` mapping
    SLM Fourier space (``"kxy"``) to camera pixels from a known effective focal length.

    This is the analytic counterpart to a measured Fourier calibration; see
    :meth:`~slmsuite.hardware.cameraslms.FourierSLM.fourier_calibration_build` and
    :meth:`~slmsuite.hardware.cameras.simulated.SimulatedCamera.build_affine`, which
    both delegate here.

    Parameters
    ----------
    f_eff : float OR (float, float)
        Effective focal length of the optical train separating the Fourier-domain SLM
        from the camera. If a ``float`` is provided, ``f_eff`` is isotropic; otherwise it
        is defined along the SLM's :math:`x` and :math:`y` axes.
    units : str {"norm", "ij", "m", "cm", "mm", "um", "nm"}
        Units for the focal length ``f_eff``.

        -  ``"ij"``
            Focal length in units of camera pixels. The default.
        -  ``"norm"``
            Normalized focal length in wavelengths according to ``wav_um``.
            Requires ``wav_um`` and ``cam_pitch_um``.
        -  ``"m"``, ``"cm"``, ``"mm"``, ``"um"``, ``"nm"``
            Focal length in metric units. Requires ``cam_pitch_um``.

    theta : float
        Rotation angle (in radians, ccw) of the camera relative to the SLM orientation.
    shear_angle : float OR (float, float)
        Shearing angles (in radians) along the SLM's :math:`x` and :math:`y` axes.
        If a ``float`` is provided, shear is applied isotropically.
    offset : (float, float) OR None
        Lateral displacement (in pixel units) of the SLM's optical axis from the camera's
        origin. ``None`` is treated as ``(0, 0)``.
    cam_pitch_um : float OR (float, float) OR None
        Camera pixel pitch in microns. Required for all units except ``"ij"``.
    wav_um : float OR None
        Wavelength in microns. Required for ``"norm"`` units.

    Returns
    -------
    M : numpy.ndarray
        Affine matrix :math:`M`. Shape ``(2, 2)``.
    b : numpy.ndarray
        Affine vector :math:`b`. Shape ``(2, 1)``.
    """
    # Parse scalars.
    if isinstance(f_eff, REAL_TYPES):
        f_eff = [f_eff, f_eff]
    if isinstance(cam_pitch_um, REAL_TYPES):
        cam_pitch_um = [cam_pitch_um, cam_pitch_um]
    else:
        cam_pitch_um = np.ravel(cam_pitch_um)
    if isinstance(shear_angle, REAL_TYPES):
        shear_angle = [shear_angle, shear_angle]
    if offset is None:
        offset = (0, 0)

    f_eff = np.squeeze(f_eff).astype(float)
    shear_angle = np.squeeze(shear_angle)

    # Convert.
    if units == "ij":
        pass
    elif units == "norm":
        if wav_um is None:
            raise ValueError(f"wav_um is required for unit '{units}'")
        if cam_pitch_um is None or cam_pitch_um[0] is None:
            raise ValueError(f"cam_pitch_um is required for unit '{units}'")

        f_eff *= wav_um / np.squeeze(cam_pitch_um)
    elif units in LENGTH_FACTORS:
        if cam_pitch_um is None or cam_pitch_um[0] is None:
            raise ValueError(f"cam_pitch_um is required for unit '{units}'")

        f_eff *= LENGTH_FACTORS[units] / np.squeeze(cam_pitch_um)
    else:
        raise ValueError(f"Unit '{units}' not recognized as a length.")

    mag = np.array([[f_eff[0], 0], [0, f_eff[1]]])
    shear = np.array([[1, np.tan(shear_angle[0])], [np.tan(shear_angle[1]), 1]])
    rot = np.array([[np.cos(-theta), np.sin(-theta)], [-np.sin(-theta), np.cos(-theta)]])

    M = mag @ shear @ rot
    b = format_2vectors(offset)

    return M, b


def fit_3pt(y0, y1, y2, N=None, x0=(0, 0), x1=(1, 0), x2=(0, 1), orientation_check=False):
    r"""
    Fits three points to an affine transformation.

    .. math:: \vec{y} = M \cdot \vec{x} + \vec{b}

    At base, this function finds and optionally uses affine transformations:

    .. highlight:: python
    .. code-block:: python

        y0 = (1.0, 1.0)  # Origin
        y1 = (2.0, 2.0)  # First point in x direction
        y2 = (1.0, 2.0)  # first point in y direction

        # If N is None, return a dict with keys "M", and "b"
        affine_dict = fit_3pt(y0, y1, y2, N=None)

        # If N is provided, evaluates the transformation on indices with the given shape
        # In this case, the requested 5x5 indices results in an array with shape (2,25)
        vector_array = fit_3pt(y0, y1, y2, N=(5, 5))

    However, ``fit_3pt`` is more powerful than this, and can fit an affine
    transformation to semi-arbitrary sets of points with known indices
    in the coordinate system of the dependent variable :math:`\vec{x}`,
    as long as the passed indices ``x0``, ``x1``, ``x2`` are not collinear.

    .. highlight:: python
    .. code-block:: python

        # y11 is at x index (1,1), etc
        fit_3pt(y11, y34, y78, N=(5, 5), x0=(1, 1), x1=(3, 4), x2=(7, 8))

        # These indices don't have to be integers
        fit_3pt(a, b, c, N=(5, 5), x0=(np.pi, 1.5), x1=(20.5, np.sqrt(2)), x2=(7.7, 42.0))

    Optionally, basis vectors can be passed directly instead of adding these
    vectors to the origin, by making use of passing ``None`` for ``x1`` or ``x2``:

    .. highlight:: python
    .. code-block:: python

        origin = (1.0, 1.0)  # Origin
        dv1 = (1.0, 1.0)  # Basis vector in x direction
        dv2 = (1.0, 0.0)  # Basis vector in y direction

        # The following are equivalent:
        option1 = fit_3pt(origin, np.add(origin, dv1), np.add(origin, dv2), N=(5, 5))
        option2 = fit_3pt(origin, dv1, dv2, N=(5, 5), x1=None, x2=None)

    Parameters
    ----------
    y0, y1 : array_like
        See ``y2``.
    y2 : array_like
        2-vectors defining the affine transformation. These vectors correspond to
        positions which we will fit our transformation to. These vectors have
        corresponding indices ``x0``, ``x1``, ``x2``; see these variables for more
        information. With the default values for the indices, ``y0`` is base/origin
        and ``y1`` and ``y2`` are the positions of the first point in
        the ``x`` and ``y`` directions of index-space, respectively.
        Cleaned with :meth:`~slmsuite.holography.toolbox.format_2vectors()`.
    N : int OR (int, int) OR numpy.ndarray OR None
        Size of the grid of vectors to return ``(N1, N2)``.
        If a scalar is passed, then the grid is assumed square.
        If ``None`` or any non-positive integer is passed, then a dictionary
        with the affine transformation is instead returned.
        Defaults to ``None``.
    x0, x1 : array_like OR None
        See ``x2``.
    x2 : array_like OR None
        Should not be collinear.
        If ``x0`` is ``None``, defaults to the origin ``(0,0)``.
        If ``x1`` or ``x2`` are ``None``, ``y1`` or ``y2`` are interpreted as
        **differences** between ``(0,0)`` and ``(1,0)`` or ``(0,0)`` and ``(0,1)``,
        respectively, instead of as positions.
        Cleaned with :meth:`~slmsuite.holography.toolbox.format_2vectors()`.
    orientation_check : bool
        If ``True``, removes the last two points in the affine grid.
        If ``False``, does nothing.

    Returns
    -------
    numpy.ndarray OR dict
        2-vector or array of 2-vectors ``(2, N)`` in slm coordinates.
        If ``N`` is ``None`` or non-positive, then returns a dictionary with keys
        ``"M"`` and ``"b"`` (transformation matrix and shift, respectively).
    """
    # Parse vectors
    y0 = format_2vectors(y0)
    y1 = format_2vectors(y1)
    y2 = format_2vectors(y2)

    # Parse index vectors
    if x0 is None:
        x0 = (0, 0)
    x0 = format_2vectors(x0)

    if x1 is None:
        x1 = x0 + format_2vectors((1, 0))
    else:
        x1 = format_2vectors(x1)
        y1 = y1 - y0

    if x2 is None:
        x2 = x0 + format_2vectors((0, 1))
    else:
        x2 = format_2vectors(x2)
        y2 = y2 - y0

    dx1 = x1 - x0
    dx2 = x2 - x0

    # Invert the index matrix.
    cross = float(dx1[0, 0] * dx2[1, 0] - dx1[1, 0] * dx2[0, 0])
    if abs(cross) <= 1e-9 * float(np.linalg.norm(dx1) * np.linalg.norm(dx2)):
        raise ValueError("Indices must not be colinear.")

    J = np.linalg.inv(np.squeeze(np.array([[dx1[0], dx2[0]], [dx1[1], dx2[1]]])))

    # Construct the matrix.
    M = np.matmul(np.squeeze(np.array([[y1[0, 0], y2[0, 0]], [y1[1, 0], y2[1, 0]]])), J)
    b = y0 - np.matmul(M, x0)

    # Deal with N and make indices.
    indices = None
    affine_return = False

    if N is None:
        affine_return = True
    elif isinstance(N, INTEGER_TYPES):
        if N <= 0:
            affine_return = True
        else:
            N = (N, N)
    elif (
        not np.isscalar(N)
        and len(N) == 2
        and isinstance(N[0], INTEGER_TYPES)
        and isinstance(N[1], INTEGER_TYPES)
    ):
        if N[0] <= 0 or N[1] <= 0:
            affine_return = True
    elif isinstance(N, np.ndarray):
        indices = format_2vectors(N)
    else:
        raise ValueError(f"N={N} not recognized.")

    if affine_return:
        return {"M": M, "b": b}
    else:
        if indices is None:
            x_list = np.arange(N[0])
            y_list = np.arange(N[1])

            x_grid, y_grid = np.meshgrid(x_list, y_list)
            indices = np.vstack((x_grid.ravel(), y_grid.ravel()))
        if orientation_check:
            indices = indices[:, 0:-2]

        return np.array(np.matmul(M, indices) + b)


def smallest_distance(vectors, metric="chebyshev"):
    r"""
    Returns the smallest distance between pairs of points under a given ``metric``.

    Tip
    ~~~
    This function supports a :math:`\mathcal{O}(N\log(N))` divide and conquer algorithm
    and can handle large pointsets.
    An :math:`\mathcal{O}(N^2)` brute force approach is implemented as a backup.

    Caution
    ~~~~~~~
    Vectors using unsigned datatypes can lead to unexpected results when
    evaluating a distance metric. Be sure that your vectors are signed.

    Parameters
    ----------
    vectors : array_like
        Points to compare.
        Cleaned with :meth:`~slmsuite.holography.toolbox.format_2vectors()`.
    metric : str OR function
        Function to use to compare.
        Defaults to ``"chebyshev"`` which corresponds to
        :meth:`scipy.spatial.distance.chebyshev()`.
        The :math:`\mathcal{O}(N\log(N))` divide and conquer algorithm is only
        compatible with the Minkowski metrics (``"chebyshev"``, ``"cityblock"``,
        ``"euclidean"``, ``"minkowski"``), whose distance bounds the separation along
        one axis. Other strings allowed by :meth:`scipy.spatial.distance.pdist` and
        function arguments fall back to the brute force approach.

    Returns
    -------
    float
        Minimum distance between any pair of points under the given metric.
        If fewer than two points are given, then ``np.inf`` is returned.
    """

    def _divide_and_conquer_recursive(v, metric, axis=0, min_div=200):
        # Expects sorted v.
        N = v.shape[0]

        if min_div < N:
            M = int(N / 2)

            # Divide the problem recursively.
            d1 = _divide_and_conquer_recursive(v[:M, :], metric, axis)
            d2 = _divide_and_conquer_recursive(v[M:, :], metric, axis)

            # Conquer.
            d = min(d1, d2)

            # Leave if we don't need to merge.
            if d == 0 or (v[M - 1, axis] - v[M, axis]) > d:
                return d

            # Merge around average x0 across the partition boundary.
            x0 = (v[M - 1, axis] + v[M, axis]) / 2
            mask = np.abs(v[:, axis] - x0) < d
            subset = v[mask, :]

            return min(d, distance.pdist(subset, metric=metric).min())
        else:
            # Use pdist as a fast low-level distance calculator.
            return distance.pdist(v, metric=metric).min()

    vectors = format_2vectors(vectors)
    N = vectors.shape[1]

    if N <= 1:
        return np.inf

    if isinstance(metric, str):  # Divide and conquer.
        if metric not in distance._METRIC_ALIAS:
            raise RuntimeError(f"Distance metric '{metric}' not recognized by scipy.")

        axis = 0
        min_div = 200

        # pdist needs transpose.
        vectors = vectors.T

        if 2 * min_div > N or distance._METRIC_ALIAS[metric].canonical_name not in (
            "chebyshev",
            "cityblock",
            "euclidean",
            "minkowski",
        ):
            return distance.pdist(vectors, metric=metric).min()
        else:
            centroid = np.max(vectors, axis=axis, keepdims=True)

            # Slightly inefficient use of cdist.
            xorder = distance.cdist(vectors[:, [axis]], centroid[:, [axis]], metric=metric)

            I = np.argsort(np.squeeze(xorder))
            vsort = vectors[I, :]

            return _divide_and_conquer_recursive(vsort, metric, axis=axis, min_div=min_div)
    else:  # Fallback to brute force.
        minimum = np.inf

        for x in range(N - 1):
            for y in range(x + 1, N):
                result = metric(vectors[:, x], vectors[:, y])
                if result < minimum:
                    minimum = result

        return minimum


def lloyds_algorithm(grid, vectors, iterations=10, plot=False):
    r"""
    Implements `Lloyd's Algorithm <https://en.wikipedia.org/wiki/Lloyd's_algorithm>`_
    on a set of seed ``vectors`` to promote even vector spacing.
    Vectors are bound within the grid.

    Parameters
    ----------
    grid : (array_like, array_like) OR :class:`~slmsuite.hardware.slms.slm.SLM` OR (int, int)
        Extract the rectangular bounds from a grid, or from a shape.
        See :meth:`~slmsuite.holography.toolbox.voronoi_windows()`.
    vectors : array_like
        Initial seed points for Lloyd's Algorithm.
        See :meth:`~slmsuite.holography.toolbox.voronoi_windows()`.
    iterations : int
        Number of iterations to apply Lloyd's Algorithm.
    plot : int OR bool
        Whether to plot each iteration of the algorithm, at ``1`` and above.

    Returns
    -------
    numpy.ndarray
        The result of Lloyd's Algorithm.
    """
    result = np.copy(format_2vectors(vectors)).astype(float)

    # Parse grid
    if isinstance(grid, (tuple, list)) and all(isinstance(x, INTEGER_TYPES) for x in grid):
        shape = grid
    else:
        x_grid, _y_grid = _process_grid(grid)
        shape = x_grid.shape
    H, W = shape

    def polygon_centroid(polygon):
        x = polygon[:, 0]
        y = polygon[:, 1]
        x_shift = np.roll(x, -1)
        y_shift = np.roll(y, -1)

        cross = x * y_shift - x_shift * y
        area = 0.5 * np.sum(cross)

        if np.isclose(area, 0):
            return np.mean(polygon, axis=0)

        cx = np.sum((x + x_shift) * cross) / (6 * area)
        cy = np.sum((y + y_shift) * cross) / (6 * area)

        return np.array([cx, cy])

    def clip_polygon(polygon, edge_fn, intersect_fn):
        clipped = []
        prev = polygon[-1]

        for curr in polygon:
            if edge_fn(curr):
                if not edge_fn(prev):
                    clipped.append(intersect_fn(prev, curr))
                clipped.append(curr)
            elif edge_fn(prev):
                clipped.append(intersect_fn(prev, curr))
            prev = curr

        return clipped

    def clip_to_box(polygon):
        def intersect(p1, p2, edge):
            x1, y1 = p1
            x2, y2 = p2
            if edge == "left":
                x = 0
                y = y1 + (y2 - y1) * (0 - x1) / (x2 - x1)
            elif edge == "right":
                x = W
                y = y1 + (y2 - y1) * (W - x1) / (x2 - x1)
            elif edge == "bottom":
                y = 0
                x = x1 + (x2 - x1) * (0 - y1) / (y2 - y1)
            elif edge == "top":
                y = H
                x = x1 + (x2 - x1) * (H - y1) / (y2 - y1)
            return [x, y]

        for _edge, edge_fn, intersect_fn in [
            ("left", lambda p: p[0] >= 0, lambda p1, p2: intersect(p1, p2, "left")),
            ("right", lambda p: p[0] <= W, lambda p1, p2: intersect(p1, p2, "right")),
            ("bottom", lambda p: p[1] >= 0, lambda p1, p2: intersect(p1, p2, "bottom")),
            ("top", lambda p: p[1] <= H, lambda p1, p2: intersect(p1, p2, "top")),
        ]:
            polygon = clip_polygon(polygon, edge_fn, intersect_fn)
            if not polygon:
                break
        return np.array(polygon)

    for _ in range(iterations):
        # Add points outside the shape to ensure bounded Voronoi cells
        hsx = W / 2
        hsy = H / 2
        vectors_ext = np.concatenate(
            (
                result.T,
                np.array([[hsx, -3 * hsy], [hsx, 5 * hsy], [-3 * hsx, hsy], [5 * hsx, hsy]]),
            )
        )

        # Recomputing this each time isn't too inefficient.
        vor = Voronoi(vectors_ext)

        if plot >= 1:
            sx = shape[1]
            sy = shape[0]

            # Use the built-in scipy function to plot a visualization of the windows.
            voronoi_plot_2d(vor)

            # Plot a bounding box corresponding to the grid.
            plt.plot(np.array([0, sx, sx, 0, 0]), np.array([0, 0, sy, sy, 0]), "r")

            # Format and show the plot.
            plt.xlim(-0.05 * sx, 1.05 * sx)
            plt.ylim(1.05 * sy, -0.05 * sy)
            plt.gca().set_aspect("equal")
            plt.title("Voronoi Cells")
            _slmsuite_plt_show(name="lloyds_algorithm")

        for i in range(result.shape[1]):
            # Don't move points that don't make sense.
            region_index = vor.point_region[i]
            region = vor.regions[region_index]

            if -1 in region or len(region) == 0:
                continue

            polygon = vor.vertices[region]
            polygon = clip_to_box(polygon)
            if len(polygon) < 3:
                continue

            # Otherwise, update the point to the centroid of its cell.
            centroid = polygon_centroid(polygon)

            result[0, i] = centroid[0]
            result[1, i] = centroid[1]

    return result


def lloyds_points(grid, n_points, iterations=10, plot=False, seed=None):
    r"""
    Implements `Lloyd's Algorithm <https://en.wikipedia.org/wiki/Lloyd's_algorithm>`_
    without seed ``vectors``; instead, autogenerates the seed ``vectors`` randomly.
    See :meth:`~slmsuite.holography.toolbox.lloyds_algorithm()`.

    Parameters
    ----------
    grid : (array_like, array_like) OR :class:`~slmsuite.hardware.slms.slm.SLM` OR (int, int)
        See :meth:`~slmsuite.holography.toolbox.voronoi_windows()`.
    n_points : int
        Number of points to generate inside a space.
    iterations : int
        Number of iterations to apply Lloyd's Algorithm.
    plot : int OR bool
        Whether to plot each iteration of the algorithm, at ``1`` and above.
    seed : int OR numpy.random.Generator OR None
        Seed for the random initial points; see :func:`numpy.random.default_rng`.

    Returns
    -------
    numpy.ndarray
        The result of Lloyd's Algorithm.
    """
    if (
        isinstance(grid, (list, tuple))
        and isinstance(grid[0], INTEGER_TYPES)
        and isinstance(grid[1], INTEGER_TYPES)
    ):
        shape = grid
    else:
        (x_grid, y_grid) = _process_grid(grid)
        shape = x_grid.shape

    rng = np.random.default_rng(seed)
    vectors = np.vstack(
        (
            rng.integers(0, shape[1], n_points),
            rng.integers(0, shape[0], n_points),
        )
    )

    # Regenerate until no overlaps (improve for performance?)
    while smallest_distance(vectors) < 1:
        vectors = np.vstack(
            (
                rng.integers(0, shape[1], n_points),
                rng.integers(0, shape[0], n_points),
            )
        )

    grid2 = np.meshgrid(range(shape[1]), range(shape[0]))

    result = lloyds_algorithm(grid2, vectors, iterations, plot)

    if isinstance(grid, (list, tuple)):
        return result
    else:
        result = np.rint(result).astype(int)
        result[0] = np.clip(result[0], 0, shape[1] - 1)
        result[1] = np.clip(result[1], 0, shape[0] - 1)
        return np.vstack((x_grid[result[1], result[0]], y_grid[result[1], result[0]]))


def assign_vectors(vectors, assignment_options):
    r"""
    Assigns each vector in ``vectors`` to the closest counterpart ``assignment_options``.
    Uses Euclidean distance.

    Note
    ~~~~
    An :math:`\mathcal{O}(N^2)` brute force approach is currently implemented,
    though it is vectorized. This could be sped up significantly.

    Parameters
    ----------
    vectors : array_like
        Array of M-vectors of shape ``(M, vector_count)``
    assignment_options : array_like
        Array of M-vectors of shape ``(M, option_count)``

    Returns
    -------
    numpy.ndarray
        For each vector, the index of the closest ``assignment_options``.
        Of shape ``(vector_count,)``.
    """
    vectors = format_vectors(vectors)[:, np.newaxis, :]
    assignment_options = format_vectors(assignment_options)[:, :, np.newaxis]

    distance = np.sum(np.square(vectors - assignment_options), axis=0)

    return np.argmin(distance, axis=0)


# Grid functions.


def _process_grid(grid):
    r"""
    Functions in :mod:`.toolbox` make use of normalized meshgrids containing the normalized
    coordinate of each corresponding pixel. This helper function interprets what the user passes.

    Parameters
    ----------
    grid : (array_like, array_like) OR :class:`~slmsuite.hardware.slms.slm.SLM`
        Meshgrids of normalized :math:`\frac{x}{\lambda}` coordinates
        corresponding to SLM pixels, in ``(x_grid, y_grid)`` form.
        These are precalculated and stored in any :class:`~slmsuite.hardware.slms.slm.SLM`, so
        such a class can be passed instead of the grids directly.

    Returns
    -------
    (array_like, array_like)
        The grids in ``(x_grid, y_grid)`` form.
    """
    # Check if it's a cameraSLM, then default to the SLM.
    if hasattr(grid, "slm"):
        grid = grid.slm

    # See if grid is an object with grid fields.
    if hasattr(grid, "grid"):
        grid = grid.grid
    elif hasattr(grid, "x_grid") and hasattr(grid, "y_grid"):
        return (grid.x_grid, grid.y_grid)

    # Otherwise, assume it's a tuple
    if len(grid) != 2:
        raise ValueError("Expected a 2-tuple with x and y meshgrids.")
    if np.any(np.shape(grid[0]) != np.shape(grid[1])):
        raise ValueError("Expected a 2-tuple with x and y meshgrids.")

    return grid


def transform_grid(grid, transform=None, shift=None, direction="fwd"):
    r"""
    Returns a copy of a coordinate basis ``grid`` with a given ``shift`` and
    ``transformation``. These can be the :math:`\vec{b}` and :math:`M` of a standard
    affine transformation as used elsewhere in the package.
    Such grids are used as arguments for phase patterns, such as those in
    :mod:`slmsuite.holography.toolbox.phase`.

    Parameters
    ----------
    grid : (array_like, array_like) OR :class:`~slmsuite.hardware.slms.slm.SLM`
        Meshgrids of normalized :math:`\frac{x}{\lambda}` coordinates
        corresponding to SLM pixels, in ``(x_grid, y_grid)`` form.
        These are precalculated and stored in any :class:`~slmsuite.hardware.slms.slm.SLM`, so
        such a class can be passed instead of the grids directly.
    transform : float OR ((float, float), (float, float)) OR None
        If a scalar is passed, this is the angle to rotate the basis of the grid by.
        Defaults to zero if ``None``.
        If a 2x2 matrix is passed, transforms the :math:`x` and :math:`y` grids
        according to :math:`x' = M_{00}x + M_{01}y`,  :math:`y' = M_{10}x + M_{11}y`.
    shift : (float, float) OR None OR True
        Translational shift of the grid in normalized :math:`\frac{x}{\lambda}` coordinates
        ("fwd" direction). Defaults to no shift if ``None``.
        If ``True``, the shift is minus the mean of the untransformed grid, which
        centers the result only for ``direction="fwd"`` without a ``transform``.
    direction : str in ``{"fwd", "rev"}``
        Defines the direction of the transform: forward (``"fwd"``) transforms then shifts;
        reverse (``"rev"``) undoes the shift then applies the inverse transform.
        For standard affine transforms, forward (reverse) mode transforms ``"kxy"`` to ``"ij"``
        (``"ij"`` to ``"kxy"``).

    Returns
    -------
    grid : (array_like, array_like)
        The shifted grid. In the case where the transform is the identity, a copy is
        returned not the original grids.
    """
    # Parse grid.
    (x_grid, y_grid) = _process_grid(grid)

    if direction not in ("fwd", "rev"):
        raise ValueError(f"Expected direction to be 'fwd' or 'rev'. Received '{direction}'.")

    # Parse transform.
    if transform is None:
        transform = 0
    if not np.isscalar(transform):
        transform = np.squeeze(transform)
        if transform.shape != (2, 2):
            raise ValueError("Expected transform to be None, scalar, or a 2x2 matrix.")

    # Parse shift.
    if shift is None:
        shift = (0, 0)
    if shift is True:
        shift = (-float(x_grid.mean()), -float(y_grid.mean()))
    shift = np.squeeze(shift)

    # Return the transformed grids.
    if np.isscalar(transform) and transform == 0:  # The trivial case
        if direction == "fwd":
            return (
                x_grid.copy() if shift[0] == 0 else (x_grid + shift[0]),
                y_grid.copy() if shift[1] == 0 else (y_grid + shift[1]),
            )
        elif direction == "rev":
            return (
                x_grid.copy() if shift[0] == 0 else (x_grid - shift[0]),
                y_grid.copy() if shift[1] == 0 else (y_grid - shift[1]),
            )
    else:  # transform is not trivial.
        # Interpret angular transform as a matrix.
        if np.isscalar(transform):
            s = np.sin(transform)
            c = np.cos(transform)
            transform = np.array([[c, -s], [s, c]])

        # Use the matrix to transform the grid.
        if direction == "fwd":
            return (
                transform[0, 0] * x_grid + transform[0, 1] * y_grid + shift[0],
                transform[1, 0] * x_grid + transform[1, 1] * y_grid + shift[1],
            )
        elif direction == "rev":
            transform = np.linalg.inv(transform)
            return (
                transform[0, 0] * (x_grid - shift[0]) + transform[0, 1] * (y_grid - shift[1]),
                transform[1, 0] * (x_grid - shift[0]) + transform[1, 1] * (y_grid - shift[1]),
            )


# Shape and padding functions.


def format_shape(shape, expected_dimension=2):
    """
    Helper function to format a shape tuple.

    Parameters
    ----------
    shape : (int, int) OR tuple of int
        The shape to format.
    expected_dimension : int OR None
        The expected number of dimensions. Ignored if ``None``.

    Returns
    -------
    tuple
        The formatted shape.
    """
    shape = tuple(np.squeeze(shape))

    if expected_dimension is not None and len(shape) != expected_dimension:
        raise ValueError(f"Expected shape with {expected_dimension} dimensions, got {len(shape)}")

    for dim in shape:
        if not isinstance(dim, INTEGER_TYPES) or dim <= 0:
            raise ValueError(f"Expected positive integer dimensions, got {shape}")

    return tuple([int(d) for d in shape])


def pad(matrix, shape):
    """
    Helper function to pad data with zeros. The padding is centered.
    This is used to get higher resolution in the :math:`k`-space upon Fourier transform.

    Parameters
    ----------
    matrix : numpy.ndarray
        Data to pad.
    shape : (int, int) OR None
        The desired shape of the ``matrix`` in :mod:`numpy` ``(h, w)`` form.
        If ``None``, the ``matrix`` is returned unpadded.

    Returns
    -------
    numpy.ndarray
        Padded ``matrix``.
    """
    if shape is None:
        return matrix

    shape = format_shape(shape)

    deltashape = (
        (shape[0] - matrix.shape[0]) / 2.0,
        (shape[1] - matrix.shape[1]) / 2.0,
    )

    if not (deltashape[0] >= 0 and deltashape[1] >= 0):
        raise ValueError(f"Shape {tuple(matrix.shape)} is too large to pad to shape {shape}")

    pad_b = int(np.floor(deltashape[0]))
    pad_t = int(np.ceil(deltashape[0]))
    pad_l = int(np.floor(deltashape[1]))
    pad_r = int(np.ceil(deltashape[1]))

    padded = np.pad(matrix, [(pad_b, pad_t), (pad_l, pad_r)], mode="constant", constant_values=0)

    if not padded.shape == shape:
        raise RuntimeError("Padded result should have desired shape.")

    return padded


def unpad(matrix, shape):
    """
    Helper function to unpad data. The padding is assumed to be centered.
    This is used to get higher resolution in the :math:`k`-space upon Fourier transform.

    Parameters
    ----------
    matrix : numpy.ndarray OR (int, int)
        Data to unpad, if this is a matrix.
        If this is a shape in :mod:`numpy` ``(h, w)`` form,
        returns the four slicing integers used to unpad that shape ``[pad_b:pad_t, pad_l:pad_r]``.
    shape : (int, int) OR None
        The desired shape of the ``matrix`` in :mod:`numpy` ``(h, w)`` form.
        If ``None``, the ``matrix`` is returned unchanged.

    Returns
    -------
    numpy.ndarray OR (int, int, int, int)
        Either the unpadded ``matrix`` or the four slicing integers used to unpad such a matrix,
        depending on what is passed as ``matrix``.
    """
    mshape = np.shape(matrix)
    return_args = False
    if len(mshape) == 1 or np.prod(mshape) == 2:
        # Assume a shape was provided instead of a matrix.
        mshape = format_shape(matrix)
        return_args = True

    if shape is None:
        if return_args:
            return (0, mshape[0], 0, mshape[1])
        else:
            return matrix

    shape = format_shape(shape)

    deltashape = ((shape[0] - mshape[0]) / 2.0, (shape[1] - mshape[1]) / 2.0)

    if not (deltashape[0] <= 0 and deltashape[1] <= 0):
        raise ValueError(f"Shape {tuple(mshape)} is too small to unpad to shape {shape}")

    pad_b = int(np.floor(-deltashape[0]))
    pad_t = int(mshape[0] - np.ceil(-deltashape[0]))
    pad_l = int(np.floor(-deltashape[1]))
    pad_r = int(mshape[1] - np.ceil(-deltashape[1]))

    if return_args:
        return (pad_b, pad_t, pad_l, pad_r)

    unpadded = matrix[pad_b:pad_t, pad_l:pad_r]

    if not unpadded.shape == shape:
        raise RuntimeError("Unpadded result should have desired shape.")

    return unpadded


# Public API: names defined here or in private submodules (e.g. ``Aperture``), plus public
# submodules (``phase``), so that the documentation (autosummary with
# ``autosummary_ignore_module_all = False``) lists them.
__all__ = [  # noqa: PLE0604 (built from the public names of this module)
    *sorted(
        name
        for name, obj in list(globals().items())
        if not name.startswith("_")
        and (
            getattr(obj, "__module__", None) == __name__
            or getattr(obj, "__module__", "").startswith(__name__ + "._")
        )
    ),
    "phase",
]
