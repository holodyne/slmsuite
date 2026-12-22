import warnings

import cv2
import numpy as np

from slmsuite.holography import analysis, toolbox
from slmsuite.holography.algorithms import SpotHologram
from slmsuite.holography.algorithms._hologram import Hologram
from slmsuite.holography.analysis import Affine
from slmsuite.holography.toolbox import format_2vectors, format_shape, format_vectors
from slmsuite.misc.math import REAL_TYPES


class _FourierCalibration:
    """
    Hidden superclass with Fourier calibration methods
    (SLM angle-space to camera-space conversion).
    """

    ### Fourier Calibration ###

    def fourier_calibrate(
        self,
        array_shape=10,
        array_pitch=10,
        array_center=None,
        plot=0,
        autofocus=False,
        autoexpose=False,
        **kwargs,
    ):
        """
        Project and fit a SLM computational Fourier space ``"knm"`` grid onto
        camera pixel space ``"ij"`` for affine fitting.

        An array produced by
        :meth:`~slmsuite.holography.algorithms.SpotHologram.make_rectangular_array()`
        is projected for analysis by
        :meth:`~slmsuite.holography.analysis.blob_array_detect()`.
        These arguments are in ``"knm"`` space because:

        - The ``"ij"`` space has not yet been calibrated.
        - The ``"kxy"`` space can lead to non-integer ``array_pitch`` in
          ``"knm"``-space. This is not ideal (see Tip).

        Important
        ~~~~~~~~~
        A binary amplitude hologram sends the array into two orders, images of each
        other through the undiffracted order, which no image in the focal plane tells
        apart. The calibration of an amplitude SLM is of one of the two: positions and
        feedback are consistent with it, while the sign of depth is a convention.

        Tip
        ~~~
        For best results, ``array_pitch`` should be integer data. Otherwise non-uniform
        rounding to the SLM's computational :math:`k`-space (``"knm"``-space) can result
        in non-uniform pitch and a bad fit. The user is warned if non-integer data is given.

        Parameters
        ----------
        array_shape, array_pitch
            Passed to :meth:`~slmsuite.holography.algorithms.SpotHologram.make_rectangular_array()`
            **in the** ``"knm"`` **basis.**
        array_center
            Passed to :meth:`~slmsuite.holography.algorithms.SpotHologram.make_rectangular_array()`
            **in the** ``"knm"`` **basis.**  ``array_center`` is not passed directly, and is
            processed as being relative to the center of ``"knm"`` space, the position
            of the 0th order. If ``None`` the array is centered, or, for an SLM with a
            :attr:`~slmsuite.hardware.slms.slm.SLM.gamma_amplitude`, placed clear of
            the undiffracted order.
        plot : int OR bool
            Whether to provide visual feedback, options are:

            - ``0``, ``False`` : No plots.
            - ``1``, ``True`` : Only the final fit plot, unless there is an error.
            - ``2`` : Plots on everything.
        autofocus : bool OR dict
            Brings the calibration grid into focus by adjusting
            the focus term of the SLM's wavefront calibration.
            If a dictionary is passed, the dictionary is passed to
            :meth:`~slmsuite.hardware.cameras.camera.Camera.autofocus()`.
        autoexpose : bool OR dict
            Whether or not to automatically set the camera exposure on the projected
            array. If a dictionary is passed, it is passed to
            :meth:`~slmsuite.hardware.cameras.camera.Camera.autoexpose()`.
        **kwargs : dict
            Passed to :meth:`.fourier_grid_project()`, which passes them to
            :meth:`~slmsuite.holography.algorithms.SpotHologram.optimize()`.

        Returns
        -------
        dict
            :attr:`calibrations["fourier"] <slmsuite.hardware.cameraslms.FourierSLM.calibrations>`
        """
        if "autoexposure" in kwargs:
            autoexpose = kwargs.pop("autoexposure")
            warnings.warn(
                "fourier_calibrate(autoexposure=) was renamed fourier_calibrate(autoexpose=)."
            )

        return self._fourier_calibrate_single(
            array_shape=array_shape,
            array_pitch=array_pitch,
            array_center=array_center,
            plot=plot,
            autofocus=autofocus,
            autoexpose=autoexpose,
            **kwargs,
        )

    def _fourier_calibrate_single(
        self,
        array_shape,
        array_pitch,
        array_center=None,
        plot=0,
        autofocus=False,
        autoexpose=False,
        orientation=None,
        method="autocorrelation",
        **kwargs,
    ):
        """Helper function for Fourier calibration."""
        # Parse variables
        if isinstance(array_shape, REAL_TYPES):
            array_shape = [int(array_shape), int(array_shape)]
        if isinstance(array_pitch, REAL_TYPES):
            array_pitch = [array_pitch, array_pitch]
        if np.any(np.array(array_pitch) <= 0):
            raise ValueError("array_pitch must be positive.")

        # An amplitude SLM leaves a bright undiffracted order, and mirrors the array
        # through it as a twin: keep the array clear of both.
        twin = self.slm.gamma_amplitude is not None
        if twin and array_center is None:
            array_center = (np.array(array_shape) + 3) * np.array(array_pitch) / 2

        def split_zeroth(image):
            """The centroid of the brightest pixels of ``image``, and ``image`` less them."""
            (rows, columns) = np.nonzero(image == image.max())
            (row, column, r) = (
                int(rows.mean()),
                int(columns.mean()),
                max(2, min(image.shape) // 100),
            )
            image = np.array(image)
            image[max(0, row - r) : row + r + 1, max(0, column - r) : column + r + 1] = 0
            return (format_2vectors((columns.mean(), rows.mean())), image)

        # Make and project a GS hologram across a normal grid of kvecs
        try:
            hologram = self.fourier_grid_project(
                array_shape=array_shape,
                array_pitch=array_pitch,
                array_center=array_center,
                **kwargs,
            )
        except Exception as e:
            # The exception is the report; the caller decides whether it is fatal.
            self.logger.info(
                "fourier_calibrate failed during array holography. Try the following:\n"
                "- Reducing the array_pitch or array_shape,\n"
                "- Checking SLM parameters."
            )
            raise e

        # The rounding of the values might cause the center to shift from the desired
        # value. To compensate for this, we find the true written center.
        # The first two points are ignored for balance against the parity check omission
        # of the last two points.
        array_center = np.mean(hologram.spot_kxy_rounded[:, 2:], axis=1)

        if plot >= 2:
            hologram.plot_farfield()
            hologram.plot_nearfield()

        self.cam.flush()

        # Optional step -- expose and focus the spots.
        if autoexpose or isinstance(autoexpose, dict):
            autoexpose_kwargs = dict(autoexpose) if isinstance(autoexpose, dict) else {}
            if twin:
                autoexpose_kwargs.setdefault("metric", lambda image: split_zeroth(image)[1].max())
            self.cam.autoexpose(**autoexpose_kwargs)

        if autofocus or isinstance(autofocus, dict):
            self.cam.autofocus(
                plot=plot,
                **{
                    "set_z": self.slm,
                    **(autofocus if isinstance(autofocus, dict) else {}),
                },
            )

        img = self.cam.get_image()
        if twin:
            zeroth = split_zeroth(img)[0]

        # Get orientation of projected array
        try:
            orientation = analysis.blob_array_detect(
                img, array_shape, orientation=orientation, method=method, plot=plot
            )
        except Exception as e:
            self.logger.error("fourier_calibrate failed during array detection and fitting.")
            raise e

        a = format_2vectors(array_center)
        M = np.array(orientation["M"])
        b = format_2vectors(orientation["b"])

        # blob_array_detect returns the calibration from ij to the space of the array, so
        # as a last step we must convert from the array to (centered) knm space, and then
        # one step further to kxy space. This is done by a simple scaling.
        scaling = self.slm.pitch * np.flip(np.squeeze(hologram.shape)) / np.squeeze(array_pitch)

        M = np.array(
            [
                [M[0, 0] * scaling[0], M[0, 1] * scaling[1]],
                [M[1, 0] * scaling[0], M[1, 1] * scaling[1]],
            ]
        )

        # The array and its twin fit equally well; the undiffracted order tells which
        # of the two the fit centered on.
        if twin and np.linalg.norm(b + M @ a - zeroth) < np.linalg.norm(b - M @ a - zeroth):
            M = -M

        kxyslm_to_ijcam = Affine(M, b, a)
        # kxyslm -> ijcam -> ijraw
        kxyslm_to_ijraw = self.cam._get_ijcam_to_ijraw() @ kxyslm_to_ijcam
        self.calibrations["fourier"] = kxyslm_to_ijraw.to_dict()
        self.calibrations["fourier"]["array"] = {
            "array_shape": array_shape,
            "array_pitch": array_pitch,
            "array_center": array_center,
            "autoexpose": autoexpose,
            "autofocus": autofocus,
        }
        self.calibrations["fourier"].update(self._get_calibration_metadata())
        self._check_fourier_anisotropy()

        return self.calibrations["fourier"]

    ### Fourier Calibration Helpers ###

    def fourier_grid_project(
        self, array_shape=10, array_pitch=10, array_center=None, spot_amp=None, **kwargs
    ):
        """
        Projects a Fourier space grid ``"knm"`` onto pixel space ``"ij"``.
        The chosen computational :math:`k`-space ``"knm"`` uses a computational shape generated by
        :meth:`~slmsuite.holography.algorithms.SpotHologram.get_padded_shape()`
        corresponding to the smallest square shape with power-of-two sidelength that is
        larger than the SLM's shape.

        Parameters
        ----------
        array_shape, array_pitch
            Passed to :meth:`~slmsuite.holography.algorithms.SpotHologram.make_rectangular_array()`
            **in the** ``"knm"`` **basis.**
        array_center
            Passed to :meth:`~slmsuite.holography.algorithms.SpotHologram.make_rectangular_array()`
            **in the** ``"knm"`` **basis.**  ``array_center`` is not passed directly, and is
            processed as being relative to the center of ``"knm"`` space, the position
            of the 0th order.
        spot_amp : array_like OR None
            Relative amplitude to ask of each spot.
        **kwargs
            Passed to :meth:`~slmsuite.holography.algorithms.SpotHologram.optimize()`.

        Returns
        -------
        ~slmsuite.holography.algorithms.SpotHologram
            Optimized hologram.
        """
        # Check that the pitch is an integer.
        if not np.all(np.isclose(array_pitch, np.rint(array_pitch))):
            self.logger.warning("array_pitch is non-integer")

        # Make the spot array
        shape = SpotHologram.get_padded_shape(self, padding_order=1, square_padding=True)
        hologram = SpotHologram.make_rectangular_array(
            shape,
            array_shape=array_shape,
            array_pitch=array_pitch,
            array_center=(
                None
                if array_center is None
                else (
                    format_2vectors(array_center)
                    + format_2vectors((shape[1] / 2.0, shape[0] / 2.0))
                )
            ),
            basis="knm",
            orientation_check=True,
            spot_amp=spot_amp,
            cameraslm=self,
            name="Fourier Grid",
        )

        # Default optimize settings.
        kwargs.setdefault("maxiter", 10)
        kwargs.setdefault("name", "Fourier Grid")

        # Warn the user in case they mistyped a default argument or something.
        for key in kwargs:
            if key not in [
                "method",
                "maxiter",
                "verbose",
                "callback",
                "feedback",
                "stat_groups",
                "name",
                "fixed_phase",
                "raw_stats",
                "blur_ij",
            ]:
                self.logger.warning(
                    "Unexpected argument '%s' passed to fourier_grid_project(). "
                    "This may be ignored.",
                    key,
                )

        # Optimize and project the hologram
        hologram.optimize(**kwargs)

        self.slm.set_phase(hologram.get_phase(), settle=True)

        return hologram

    def fourier_calibrate_analytic(self, M, b):
        r"""
        Sets the Fourier calibration to a user-supplied affine transformation.

        ``M`` and ``b`` define the mapping :math:`\vec{y} = M\vec{x} + \vec{b}`
        from SLM Fourier space (``"kxy"``) to **camera image** coordinates (``"ij"``),
        i.e. the WOI'd, binned, oriented frame that
        :meth:`~slmsuite.hardware.cameras.camera.Camera.get_image()` returns and that
        :meth:`kxyslm_to_ijcam` speaks. The calibration is stored internally in raw
        sensor coordinates, so it remains valid if the WOI, binning, or orientation
        later change; the conversion is done here.

        See :meth:`fourier_calibration_build` to construct ``M`` and ``b`` analytically
        from a known focal length.

        Parameters
        ----------
        M : array_like
            2x2 affine matrix mapping ``"kxy"`` to camera image pixels.
        b : array_like
            Length-2 translation vector (camera image pixel coordinates).

        Returns
        -------
        dict
            :attr:`~slmsuite.hardware.cameraslms.FourierSLM.calibrations` ``["fourier"]``
        """
        # Parse arguments.
        M = np.squeeze(M)
        if np.any(M.shape != (2, 2)):
            raise ValueError("Expected a 2x2 matrix for M.")
        a = format_2vectors([0, 0])
        b = format_2vectors(b)

        # kxyslm -> ijcam -> ijraw, as in _fourier_calibrate_single().
        kxyslm_to_ijraw = self.cam._get_ijcam_to_ijraw() @ Affine(M, b, a)
        self.calibrations["fourier"] = kxyslm_to_ijraw.to_dict()
        self.calibrations["fourier"].update(self._get_calibration_metadata())
        self._check_fourier_anisotropy()

        # Set the camera's virtual calibration if it is not already set. A simulated
        # camera renders its full raw sensor, so its affine is the raw one.
        if hasattr(self.cam, "set_affine") and getattr(self.cam, "M", None) is None:
            self.cam.set_affine(
                self.calibrations["fourier"]["M"], self.calibrations["fourier"]["b"]
            )

        return self.calibrations["fourier"]

    def fourier_calibration_build(
        self,
        f_eff,
        units="norm",
        theta=0,
        shear_angle=0,
        offset=None,
    ):
        """
        Builds analytic ``M`` and ``b`` from a known focal length, suitable for passing to
        :meth:`fourier_calibrate_analytic`.
        Delegates to :meth:`~slmsuite.holography.toolbox.build_affine`,
        defaulting ``offset`` to the camera center.

        Parameters
        ----------
        f_eff : float
            Effective focal length in ``units``.
        units : str
            Length units for ``f_eff``.
        theta : float
            Rotation angle in radians.
        shear_angle : float
            Shear angle in radians.
        offset : array_like or None
            Offset of the optical axis in camera image (``"ij"``) coordinates.
            Defaults to the center of the current image, i.e. of the WOI if one is set.

        Returns
        -------
        (M, b) : tuple of numpy.ndarray
            Affine parameters in the camera image (``"ij"``) frame,
            suitable for :meth:`fourier_calibrate_analytic`.
        """
        # Both this offset and cam.pitch_um (for M) are in the ``"ij"`` frame expected below.
        if offset is None:
            offset = np.flip(self.cam.shape) / 2
        return toolbox.build_affine(
            f_eff,
            units=units,
            theta=theta,
            shear_angle=shear_angle,
            offset=offset,
            cam_pitch_um=self.cam.pitch_um,
            wav_um=self.slm.wav_um,
        )

    ### Fourier Calibration User Results ###

    def _check_fourier_anisotropy(self):
        """Logs a calibration whose principal focal lengths differ by more than 5%."""
        if self.cam.pitch_um is None:
            return
        (M, _) = toolbox.convert_affine("kxy", "um", self)
        (f_max, f_min) = np.linalg.svd(M, compute_uv=False)
        if f_max > 1.05 * f_min:
            self.logger.warning(
                "The principal focal lengths differ by %.1f%%; scalar conversions use their "
                "geometric mean.",
                100 * (f_max / f_min - 1),
            )

    def _kxyslm_to_ijcam_depth(self, kxy_depth):
        """Camera depth, in geometric-mean pixels, of a normalized focal power."""
        if self.cam.pitch_um is None:
            return np.full_like(kxy_depth, np.nan, dtype=float)
        f_um = self.get_effective_focal_length("um")
        depth_pitch_um = float(np.sqrt(np.prod(self.cam.pitch_um)))
        return kxy_depth * (f_um * f_um / (self.slm.wav_um * depth_pitch_um))

    def _ijcam_to_kxyslm_depth(self, ij_depth):
        """Normalized focal power of a camera depth in geometric-mean pixels."""
        return ij_depth / self._kxyslm_to_ijcam_depth(1.0)

    def kxyslm_to_ijcam(self, kxy):
        r"""
        Converts SLM Fourier space (``"kxy"``) to camera pixel space (``"ij"``).

        For blaze vectors :math:`\vec{x}` and camera pixel indices :math:`\vec{y}`
        (with binning and WOI applied), computes:

        .. math:: \vec{y} = M \cdot \vec{x} + \vec{b}

        where :math:`M` and :math:`\vec{b}` are computed from stored calibrations.

        Important
        ~~~~~~~~~

        If the vectors are three-dimensional, the third depth dimension is treated according to:

        .. math:: y_z = f_\text{eff}^2 x_z

        where :math:`y_z` is the normalized depth of the spot relative to the focal plane and
        :math:`x_z` is equivalent to focal power, equivalent to
        the quadratic term of a simple thin :meth:`~slmsuite.holography.toolbox.phase.lens()`.
        The constant of proportionality makes use of the normalized effective focal length
        :math:`f_\text{eff}` of the imaging system between the SLM and camera.
        This information is encoded in the Fourier calibration, and revealed by
        :meth:`~slmsuite.hardware.cameraslms.FourierSLM.get_effective_focal_length()`.

        Important
        ~~~~~~~~~
        When a WOI or binning is applied to a camera, this conversion helper function uses the
        WOI/binned coordinate system, i.e. the coordinate system of the returned image.
        After all, the user is working with the returned image.
        Internally, the stored calibration is kept in terms of the **full**,
        **untransformed** camera coordinates.

        Parameters
        ----------
        kxy : array_like
            2D or 3D vector(s) in SLM Fourier space.
            Cleaned with :meth:`~slmsuite.holography.toolbox.format_vectors()`.

        Returns
        -------
        ij : numpy.ndarray
            2D or 3D vector(s) in camera pixel coordinates.

        Raises
        ------
        RuntimeError
            If the Fourier calibration does not exist.
        """
        self._check_fourier_calibration_stale()

        kxy = format_vectors(kxy, handle_dimension="pass")
        ij = self.fourier_affine * kxy[:2, :]

        # Handle z if needed.
        if kxy.shape[0] == 3:
            return np.vstack((ij, self._kxyslm_to_ijcam_depth(kxy[[2], :])))
        else:
            return ij

    @property
    def zeroth_order_ij(self):
        """
        The ``(x, y)`` position of the optical axis (the undiffracted zeroth order)
        in the current camera image, of shape ``(2, 1)``.

        Equivalent to ``kxyslm_to_ijcam([0, 0])`` and therefore in the same
        WOI/binned/oriented frame as :meth:`~slmsuite.hardware.cameras.camera.Camera.get_image()`.

        Caution
        ~~~~~~~
        This is **not** ``calibrations["fourier"]["b"]``, which is stored in raw sensor
        coordinates (see :attr:`fourier_affine`). The two agree only when the camera has
        no WOI, binning, or orientation transform.

        Raises
        ------
        RuntimeError
            If the Fourier calibration does not exist.
        """
        return self.kxyslm_to_ijcam([0, 0])

    @property
    def zeroth_order_ijraw(self):
        """
        The ``(x, y)`` position of the zeroth order in raw sensor pixels (``"ijraw"``),
        of shape ``(2, 1)``.

        Unlike :attr:`zeroth_order_ij`, it does not depend on the camera's WOI, binning, or
        orientation, so it stays valid across
        :meth:`~slmsuite.hardware.cameras.camera.Camera.set_woi` calls.

        Raises
        ------
        RuntimeError
            If the Fourier calibration does not exist.
        """
        return self.cam._get_ijcam_to_ijraw() @ self.zeroth_order_ij

    def ijcam_to_kxyslm(self, ij):
        r"""
        Converts camera pixel space (``"ij"``) to SLM Fourier space (``"kxy"``).

        For camera pixel indices :math:`\vec{y}` (with binning and WOI applied)
        and blaze vectors :math:`\vec{x}`, computes:

        .. math:: \vec{x} = M^{-1} \cdot (\vec{y} - \vec{b})

        where :math:`M` and :math:`\vec{b}` are computed from stored calibrations.

        Important
        ~~~~~~~~~

        If the vectors are three-dimensional, the third depth dimension is treated according to:

        .. math:: x_z = \frac{1}{f} = \frac{1}{f_\text{eff}^2}\frac{\Delta_{xy} y_z}{\lambda}

        where :math:`x_z`, equivalent to normalized focal power, is the focal term
        needed to focus a spot at :math:`y_z` pixel depth.
        Here, :math:`\frac{\Delta_{xy} y_z}{\lambda}` is the same depth in normalized units.
        Importantly, this is depth relative to the plane of the camera, which might
        differ from the relative depth in an experimental plane.
        Focal power is equivalent to
        the quadratic term of a simple thin :meth:`~slmsuite.holography.toolbox.phase.lens()`.
        The constant of proportionality makes use of the normalized effective focal length
        :math:`f_\text{eff}` of the imaging system between the SLM and camera.
        This information is encoded in the Fourier calibration, and revealed by
        :meth:`~slmsuite.hardware.cameraslms.FourierSLM.get_effective_focal_length()`.

        Important
        ~~~~~~~~~
        When a WOI or binning is applied to a camera, this conversion helper function uses the
        WOI/binned coordinate system, i.e. the coordinate system of the returned image.
        After all, the user is working with the returned image.
        Internally, the stored calibration is kept in terms of the **full**,
        **untransformed** camera coordinates.

        Parameters
        ----------
        ij : array_like
            2D or 3D vector(s) in camera pixel coordinates (WOI/binning/orientation applied).
            Cleaned with :meth:`~slmsuite.holography.toolbox.format_vectors()`.

        Returns
        -------
        kxy : numpy.ndarray
            2D or 3D vector(s) in SLM Fourier space.

        Raises
        ------
        RuntimeError
            If the Fourier calibration does not exist.
        """
        self._check_fourier_calibration_stale()

        ij = format_vectors(ij, handle_dimension="pass")
        kxy = self.fourier_affine.inv * ij[:2, :]

        # Handle z if needed.
        if ij.shape[0] == 3:
            return np.vstack((kxy, self._ijcam_to_kxyslm_depth(ij[[2], :])))
        else:
            return kxy

    def _check_fourier_calibration_stale(self):
        """
        Raises :exc:`RuntimeError` if no Fourier calibration exists.
        Warns if the wavefront calibration is newer than the Fourier calibration.
        """
        if "fourier" not in self.calibrations:
            raise RuntimeError("Fourier calibration must exist to be used.")

        try:
            if (
                "wavefront_superpixel" in self.calibrations
                and self.calibrations["wavefront_superpixel"]["__timestamp__"]
                > self.calibrations["fourier"]["__timestamp__"]
            ):
                wavefront_time = self.calibrations["wavefront_superpixel"]["__time__"]
                fourier_time = self.calibrations["fourier"]["__time__"]
                warn_str = (
                    f"The wavefront calibration is newer ({wavefront_time}) than the "
                    f"Fourier calibration ({fourier_time}). The Fourier calibration may be stale."
                )
                warnings.warn(warn_str)
                # Also pass this to the logger, but as a debug message to avoid spam.
                self.logger.debug(warn_str)
        except Exception:
            pass

    def _get_kxyslm_to_ijraw(self):
        """
        Gets the raw affine transformation from the Fourier calibration.

        Returns
        -------
        affine : Affine
        """
        return Affine(
            self.calibrations["fourier"]["M"],
            self.calibrations["fourier"]["b"],
            self.calibrations["fourier"]["a"],
        )

    @property
    def fourier_affine(self):
        """
        Affine transformation from SLM Fourier space (``"kxy"``) to camera pixel space (``"ij"``),
        accounting for the camera's current WOI, binning, and orientation.

        Returns
        -------
        affine : :class:`~slmsuite.holography.analysis.Affine`

        Raises
        ------
        RuntimeError
            If the Fourier calibration does not exist.
        """
        self._check_fourier_calibration_stale()

        return self.cam._get_ijraw_to_ijcam() @ self._get_kxyslm_to_ijraw()

    # Conversion functions to extract useful information from the Fourier calibration.

    def get_farfield_spot_size(self, slm_size=None, basis="kxy"):
        """
        Calculates the size of a spot produced by blazed patch of size ``slm_size`` on the SLM.
        If this patch is the size of the SLM, then we will find in the farfield (camera)
        domain, the size of a diffraction-limited spot for a fully-illuminated surface.
        As the ``slm_size`` of the patch on the SLM decreases, the diffraction limited
        spot size in the farfield domain will of course increase. This calculation
        is accomplished using the calibration produced by
        :meth:`~slmsuite.hardware.cameraslms.FourierSLM.fourier_calibrate()`
        and stored in
        :attr:`calibrations["fourier"] <slmsuite.hardware.cameraslms.FourierSLM.calibrations>`.

        Parameters
        ----------
        slm_size : (float, float) OR int OR float OR None
            Size of patch on the SLM in normalized units.
            A scalar is interpreted as the width and height of a square.
            If ``None``, defaults to the size whose spot matches the source's, of radius
            :meth:`~slmsuite.hardware.slms.slm.SLM.get_spot_radius_kxy()`.
        basis : str OR ("knm", (int, int))
            Units of the returned size, any unit of
            :meth:`~slmsuite.holography.toolbox.convert_vector()`;
            ``"kxy"`` for SLM :math:`k`-space, ``"ij"`` for camera pixels.

        Returns
        -------
        numpy.ndarray
            ``(x, y)`` size of the spot along the axes of ``basis``.

        Raises
        ------
        RuntimeError
            If ``basis`` is a camera unit and there is no Fourier calibration.
        ValueError
            If ``basis`` is not recognized.
        """
        if basis in toolbox.CAMERA_UNITS and "fourier" not in self.calibrations:
            raise RuntimeError("Fourier calibration must exist to be used.")

        if slm_size is None:
            size_kxy = self.slm.get_spot_radius_kxy()
        else:
            size_kxy = 1 / np.ravel(slm_size)

        return toolbox.convert_radius(size_kxy, "kxy", basis, self, form="grid")

    def get_effective_focal_length(self, units="norm"):
        """
        Uses the Fourier calibration to estimate the effective focal length of the
        optical train separating the Fourier-domain SLM from the camera. For an
        anisotropic calibration, as with cylindrical optics or shear, this is the
        geometric mean of the principal focal lengths.

        Tip
        ~~~
        This effective focal length between the SLM and camera is potentially different
        from the effective focal length between the SLM and experiment.

        Parameters
        ----------
        units : str {"ij", "norm", "m", "cm", "mm", "um", "nm"}
            Units for the focal length.

            -  ``"ij"``
                Focal length in units of camera pixels.

            -  ``"norm"``
                Normalized focal length in wavelengths.

            -  ``"m"``, ``"cm"``, ``"mm"``, ``"um"``, ``"nm"``
                Focal length in metric units.

        Returns
        -------
        float
            Effective focal length.
        """
        if "fourier" not in self.calibrations:
            raise RuntimeError("Fourier calibration must exist to be used.")

        (to_units, factor) = ("um", 1 / self.slm.wav_um) if units == "norm" else (units, 1)
        if to_units != "ij" and to_units not in toolbox.LENGTH_FACTORS:
            raise ValueError(f"Unit '{units}' not recognized as a length.")

        (M, _) = toolbox.convert_affine("kxy", to_units, self)
        return factor * float(np.sqrt(np.abs(np.linalg.det(M))))

    # Helper functions to plot the rectangles of the camera and SLM farfield onto each other.

    def get_farfield_extent(self, return_mask=False, inscribe=False, margin=0.0):
        """
        Find the extent of the SLM's farfield --- the first Nyquist zone, the region the
        SLM can actually diffract into --- **in the coordinates of the camera**:
        either the corners in ``ij`` units
        or as a boolean mask of the camera's shape.

        The farfield is a rectangle in ``"kxy"``, so it is a general *parallelogram* in
        ``"ij"`` whenever the Fourier calibration rotates or shears. Pass ``inscribe`` for
        an axis-aligned box that fits inside it.

        Parameters
        ----------
        return_mask : bool
            If ``False``, returns a ``(2, 5)`` array of the farfield corner coordinates
            in camera pixel space (closed polygon, first corner repeated).
            If ``True``, returns a boolean mask of shape ``cam.shape`` that is ``True``
            where the SLM farfield falls on the camera.
        inscribe : bool
            If ``True``, returns the largest axis-aligned box inscribed in the farfield
            instead of the farfield itself. The farfield's own bounding box is too
            generous under rotation or shear, so a lattice laid out against it spills
            points outside the addressable region; every point of the inscribed box is
            addressable.
        margin : float OR (float, float)
            Inset applied to each side of the inscribed box, in camera pixels. Pass half
            the width of whatever patch each point owns, so that the whole patch is
            addressable, not just its center. Requires ``inscribe``, as insetting a
            sheared parallelogram is not well defined.

        Returns
        -------
        numpy.ndarray

        Raises
        ------
        ValueError
            If ``margin`` is nonzero without ``inscribe``.
        """
        if not inscribe and np.any(np.array(margin) != 0):
            raise ValueError("margin requires inscribe=True.")

        ll = [-0.5, -0.5]
        lr = [0.5, -0.5]
        ur = [0.5, 0.5]
        ul = [-0.5, 0.5]

        corners_freq = toolbox.format_2vectors(np.vstack((ll, lr, ur, ul, ll)).T)
        corners_ij = self.kxyslm_to_ijcam(
            toolbox.convert_vector(corners_freq, from_units="freq", to_units="kxy", hardware=self)
        )

        if inscribe:
            # ``freq = A @ ij + b`` is affine, so a box of half-widths ``h`` about the
            # farfield center maps inside the farfield exactly when
            # ``abs(A) @ h <= 0.5`` --- worst case over the corners' sign choices.
            abs_A = np.abs(toolbox.convert_affine("ij", "freq", self)[0])

            # Scale the farfield's bounding box down by the largest feasible factor,
            # keeping its aspect ratio.
            center = np.mean(corners_ij[:, :4], axis=1, keepdims=True)
            half = np.ptp(corners_ij, axis=1).reshape(2, 1) / 2.0
            half = half * np.min(0.5 / np.maximum(abs_A @ half, 1e-12))

            margin = np.broadcast_to(np.reshape(margin, (-1, 1)), (2, 1)).astype(float)
            (low, high) = (center - half + margin, center + half - margin)

            corners_ij = np.array(
                [
                    [low[0, 0], high[0, 0], high[0, 0], low[0, 0], low[0, 0]],
                    [low[1, 0], low[1, 0], high[1, 0], high[1, 0], low[1, 0]],
                ]
            )

        if not return_mask:
            return corners_ij
        else:
            # Fill the shadow of the camera on the canvas.
            canvas = np.zeros(self.cam.shape, dtype=np.uint8)
            pts = np.rint(corners_ij.T).astype(np.int32)  # (N, 2) required by cv2
            cv2.fillConvexPoly(canvas, pts, 255, cv2.LINE_4)

            return canvas > 128

    def get_camera_extent(self, units="kxy", return_mask=False):
        """
        Find the extent of the camera **in the coordinates of the farfield**:
        either the corners in the specified farfield coordinate system
        or as a boolean mask in ``knm`` space.

        Parameters
        ----------
        units : str OR ("knm", (int, int)) OR Hologram
            Target coordinate system, any unit of
            :meth:`~slmsuite.holography.toolbox.convert_vector()`. A
            :class:`~slmsuite.holography.algorithms.Hologram` is ``"knm"`` on its grid.
        return_mask : bool
            If ``False``, returns a ``(2, 5)`` array of camera corner coordinates in ``units``
            (closed polygon, first corner repeated).
            If ``True``, requires ``units`` to name a ``"knm"`` grid; returns a boolean mask
            of that shape that is ``True`` where the camera falls on the farfield.

        Returns
        -------
        numpy.ndarray
        """
        cam_shape = self.cam.shape

        ll = [0, 0]
        lr = [cam_shape[1] - 1, 0]
        ur = [cam_shape[1] - 1, cam_shape[0] - 1]
        ul = [0, cam_shape[0] - 1]

        corners_kxy = self.ijcam_to_kxyslm(
            toolbox.format_2vectors(np.vstack((ll, lr, ur, ul, ll)).T)
        )

        if isinstance(units, Hologram):
            units = ("knm", units.shape)
        elif not isinstance(units, str) and not isinstance(units[0], str):
            warnings.warn(
                "get_camera_extent(units=shape) is deprecated; pass ('knm', shape) as the unit."
            )
            units = ("knm", units)

        corners = toolbox.convert_vector(corners_kxy, "kxy", units, hardware=self)

        if not return_mask:
            return corners
        if isinstance(units, str):
            raise ValueError("return_mask must be False unless units is ('knm', shape).")

        # Fill the shadow of the camera on the knm canvas.
        shape = self.slm.shape if units[1] is None else format_shape(units[1])
        canvas = np.zeros(shape, dtype=np.uint8)
        pts = np.rint(corners.T).astype(np.int32)  # (N, 2) required by cv2
        cv2.fillConvexPoly(canvas, pts, 255, cv2.LINE_4)

        return canvas > 128
