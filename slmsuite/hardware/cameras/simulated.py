"""
Simulated camera to image the simulated SLM.
"""

import warnings
from typing import ClassVar

import numpy as np

try:
    import cupy as cp
    from cupyx.scipy.ndimage import map_coordinates
except Exception:
    cp = np
    from scipy.ndimage import map_coordinates


from slmsuite.hardware.cameras.camera import Camera
from slmsuite.holography import toolbox
from slmsuite.holography.algorithms import Hologram
from slmsuite.misc.xp import as_numpy, get_array_module


class SimulatedCamera(Camera):
    """
    Simulated camera.

    Outputs simulated images (i.e., the far-field of an SLM interpolated to
    camera pixels based on the camera's location and orientation.
    Serves as a future testbed for simulation of other imaging artifacts, including non-affine
    aberrations (e.g. pincushion distortion) and imaging readout noise.

    Note
    ~~~~
    For fastest simulation, initialize :class:`SimulatedCamera` with a
    :class:`~slmsuite.hardware.slms.simulated.SimulatedSLM` *only*. Simulated camera images
    will directly sample the (quickly) computed SLM far-field (``"knm"``) via a one-to-one
    mapping instead of interpolating the SLM's far-field intensity at
    each camera pixel location (i.e. ``"knm"``->``"ij"`` basis change),
    which may also require additional padding (computed automatically upon initialization) for
    sufficient resolution.

    With ``plane="nearfield"``, the camera images the SLM in place of its farfield: the
    field leaving the SLM passes the :attr:`pupil` of the imaging system and lands on the
    camera through an affine transformation of the SLM's pixels.

    Attributes
    ----------
    plane : str
        ``"farfield"`` or ``"nearfield"``: the plane of the SLM which the camera sees.
    pupil : float OR None
        Radius of the aperture of a nearfield camera's imaging system in the ``"kxy"``
        basis, centered on the diffraction order which the optics follow. ``None``
        passes the whole first Nyquist zone.
    grid : (numpy.ndarray, numpy.ndarray)
        Pixel column/row number (``x_grid``, ``y_grid``) in the ``"ij"`` basis used for
        far-field interpolation.
    shape_padded : (int, int)
        Size of the FFT computational space required to faithfully reproduce the far-field at
        full camera resolution.
    gain : float
        Gain to emulate physical cameras while keeping the same values for exposure time.
        Set to match a hardware camera with :meth:`match_counts()`.
    noise : GaussianDetectorNoise OR dict OR None
        The detector noise added to each rendered frame. Either a
        :class:`GaussianDetectorNoise` (what :meth:`set_noise_from_background()` builds,
        and the only form that survives a save) or, for a custom model, a dictionary of
        single-argument functions returning the normalized noise amplitude for any
        normalized input pixel amplitude. Currently, ``'dark'`` and ``'read'``,
        representing exposure-dependent dark current/background noise and
        exposure-independent readout noise, respectively, are the only accepted keys.

        Example
        ~~~~~~~
        The following code adds a Gaussian background with 50% mean and 5% standard
        deviation (relative to the dynamic range at the default ``self.exposure_s = 1``) and
        a Poisson readout noise (independent of ``self.exposure_s``) with an average value
        of 20% of the camera's dynamic range.

        .. code-block:: python

            self.noise = {
                "dark": lambda img: np.random.normal(0.5 * img, 0.05 * img),
                "read": lambda img: np.random.poisson(0.2 * img),
            }

        Note
        ~~~~
        Callables cannot be written to an ``.h5``, so a noise assigned this way does not
        survive :meth:`save()`. Noise set through
        :meth:`set_noise_from_background()` does, as that model is two scalars.

    """

    _pickle: ClassVar[list] = [*Camera._pickle, "gain", "M", "b", "_noise_spec", "plane", "pupil"]
    _pickle_data: ClassVar[list] = [*Camera._pickle_data, "_aperture"]

    def __init__(
        self,
        slm,
        resolution=None,
        M=None,
        b=None,
        noise=None,
        pitch_um=None,
        gain=1,
        plane="farfield",
        pupil=None,
        **kwargs,
    ):
        """
        Initialize simulated camera.

        Parameters
        ----------
        slm : ~slmsuite.hardware.slms.simulated.SimulatedSLM
            Simulated SLM creating the image.
        resolution : (int, int)
            See :attr:`resolution`. If ``None``, defaults to the resolution of ``slm``.
        M, b : array_like
            Passed to :meth:`set_affine()`. Can be set later, but the camera cannot be
            used until then.
        noise : GaussianDetectorNoise OR dict OR None
            See :attr:`noise`.
        pitch_um : (float, float) OR None
            Pixel pitch in microns. If ``None``, certain calibrations and conversions
            are not available (e.g. :meth:`build_affine()` for certain units).
        gain : float
            Gain to emulate physical cameras while keeping the same values for exposure time.
        plane : str
            See :attr:`plane`.
        pupil : float OR None
            See :attr:`pupil`.
        **kwargs
            See :meth:`.Camera.__init__` for permissible options.
        """
        if plane not in ("farfield", "nearfield"):
            raise ValueError(f"Expected plane 'farfield' or 'nearfield'; got '{plane}'.")
        self.plane = plane
        self.pupil = pupil

        # Store a reference to the SLM: we need this to compute the far-field camera images.
        self._slm = slm

        # Backing store for the `noise` property, set before anything can read it.
        self._noise = self._noise_spec = None

        # Don't interpolate (slower) by default unless required.
        self._interpolate = False

        if resolution is None:
            resolution = slm.shape[::-1]

        # dtype and other parameters are set here in init.
        super().__init__(resolution, pitch_um=pitch_um, **kwargs)

        # Digital gain emulates exposure
        self.gain = gain

        # Add user-defined noise dictionary
        self.noise = noise

        # Hidden: efficiency of each camera pixel; an image of shape ``_shape`` or None.
        # Backing store for the `_aperture` property, which lands it on the render backend.
        self.__aperture = None

        # Placement in the SLM's k-space; None until set_affine() interpolates.
        self.M = self.b = None

        # Defaults to alignment with the SLM grid.
        self.set_affine(M, b)

    def close(self):
        pass

    @property
    def _aperture(self):
        """
        Efficiency of each camera pixel (apertures in the optical train, vignetting): an
        image of shape :attr:`_shape`, or ``None``. Held on the render backend, so that
        applying it costs a multiply rather than a host-to-device copy per frame.
        """
        return self.__aperture

    @_aperture.setter
    def _aperture(self, aperture):
        self.__aperture = None if aperture is None else cp.asarray(aperture)

    @property
    def noise(self):
        return self._noise

    @noise.setter
    def noise(self, noise):
        # A dictionary of callables cannot be written to an .h5; a GaussianDetectorNoise
        # is two floats and can. Disown the recorded scalars for any other noise, rather
        # than let them silently reappear on the reloaded camera.
        if isinstance(noise, GaussianDetectorNoise):
            self._noise_spec = {"dark": noise.dark, "read": noise.read}
        else:
            self._noise_spec = None
        self._noise = noise

    def _unpickle(self, data):
        """
        Restores pickled state data not restored by constructor. See
        :meth:`~slmsuite._pickling._Picklable._unpickle`.
        """
        super()._unpickle(data)

        self.gain = data.get("gain", 1)
        self._aperture = data.get("_aperture", None)

        # Noise handled separately to avoid callable in h5
        spec = data.get("_noise_spec", None)
        if spec is not None:
            self._set_noise(spec["dark"], spec["read"])

        # The pickled affine is already stated in this camera's delivered frame, unlike
        # a Fourier calibration's, which FourierSLM.load() must correct for a WOI.
        (M, b) = (data.get("M", None), data.get("b", None))
        if M is not None and b is not None:
            self.set_affine(M, b)

    def set_affine(self, M=None, b=None, **kwargs):
        """
        Set the camera's placement in the SLM's k-space. ``M`` and/or ``b``, if provided,
        are used to transform the :class:`SimulatedCamera`'s ``"ij"`` grid to a ``"knm"`` grid
        for interpolation against the :class:`~slmsuite.hardware.slms.simulated.SimulatedSLM`'s
        ``"knm"`` grid. Keyword arguments, if provided, are passed to :meth:`.build_affine()`
        to build ``M`` and ``b``.

        For a nearfield camera, ``M`` and ``b`` place the camera on the SLM in place of
        its k-space: they map SLM pixel indices ``(x, y)`` onto ``"ij"``.

        Parameters
        ----------
        M : array_like
            2 x 2 affine transform matrix to convert between SLM's :math:`k`-space and the
            simulated camera's pixel basis (``"ij"``). If ``None``, defaults to the
            identity matrix.
        b : array_like
            Lateral displacement (in pixels) of the camera center from the SLM's
            optical axis. If ``None``, defaults to ``(0,0)`` offset.
        **kwargs : dict, optional
            Various orientation parameters passed to :meth:`.build_affine()`
            to build ``M`` and ``b``, if not provided. See options documented in this
            method. ``f_eff`` is a required keyword.
        """
        # If kwargs are passed instead of M and b, use these to build M, b
        if M is None or b is None:
            f_eff = kwargs.pop("f_eff", None)
            if f_eff is not None:
                M, b = self.build_affine(f_eff, **kwargs)

        self._interpolate = not (M is None or b is None)
        self.M = self.b = None
        self.grid = np.meshgrid(
            np.arange(self._shape[1]),
            np.arange(self._shape[0]),
        )
        self.shape_padded = self._slm.shape
        self._supersample = (1, 1)
        self._knm_cam_super = None
        self._pixel_area = 1.0
        self._pixel_patterns = {}
        self._pixel_key = None

        if self._interpolate:
            self.M = M
            self.b = b

            # Affine transform the camera grid ("ij"->"kxy")
            self.grid = toolbox.transform_grid(self, M, b, direction="rev")

        if self._interpolate and self.plane == "nearfield":
            # The grid holds SLM pixel indices, which are the sampling coordinates.
            self.knm_cam = cp.array([self.grid[1], self.grid[0]])
            dknm = np.flip(np.linalg.inv(M), axis=0)
        elif self._interpolate:
            # Fourier space must be sufficiently padded to resolve the camera pixels.
            dkxy = np.sqrt(
                (self.grid[0][:2, :2] - self.grid[0][0, 0]) ** 2
                + (self.grid[1][:2, :2] - self.grid[1][0, 0]) ** 2
            )
            dkxy_min = dkxy.ravel()[1:].min()

            self.shape_padded = Hologram.get_padded_shape(self._slm, precision=dkxy_min)

            # Convert kxy -> knm (0,0 at corner): 1/dx -> Npx
            self.knm_cam = cp.array(
                [
                    self.shape_padded[0] * self._slm.pitch[1] * self.grid[1]
                    + self.shape_padded[0] / 2,
                    self.shape_padded[1] * self._slm.pitch[0] * self.grid[0]
                    + self.shape_padded[1] / 2,
                ]
            )

            if (
                cp.amax(cp.abs(self.knm_cam[0] - self.shape_padded[0] / 2))
                > self.shape_padded[0] / 2
                or cp.amax(cp.abs(self.knm_cam[1] - self.shape_padded[1] / 2))
                > self.shape_padded[1] / 2
            ):
                self.logger.warning(
                    "Camera extends beyond the accessible SLM k-space;"
                    " some pixels may not be targetable."
                )

            # Real pixels integrate over their footprint; sampling only their centers
            # would alias away spots smaller than a k-space cell. Columns of dknm are
            # the knm steps along ij.
            dknm = np.flip(np.linalg.inv(M), axis=0) * np.array(
                [
                    [self.shape_padded[0] * self._slm.pitch[1]],
                    [self.shape_padded[1] * self._slm.pitch[0]],
                ]
            )

        if self._interpolate:
            self._supersample = tuple(
                max(1, int(np.ceil(np.sqrt(np.sum(step**2))))) for step in np.flip(dknm.T, axis=0)
            )
            self._pixel_area = np.abs(np.linalg.det(dknm))

            if self._supersample != (1, 1):
                (sv, su) = self._supersample
                dknm = cp.array(dknm)
                offset = (
                    dknm[:, 1, None, None] * (((cp.arange(sv) + 0.5) / sv - 0.5)[None, :, None])
                    + dknm[:, 0, None, None] * (((cp.arange(su) + 0.5) / su - 0.5)[None, None, :])
                )
                self._knm_cam_super = cp.reshape(
                    self.knm_cam[:, :, None, :, None] + offset[:, None, :, None, :],
                    (2, self._shape[0] * sv, self._shape[1] * su),
                ).astype(cp.float32)

        display = cp.asarray(self._slm.display)
        phase = self._slm._display2phase(display)
        amp = cp.asarray(self._slm.source["amplitude_sim"])
        phase_sim = cp.asarray(self._slm.source["phase_sim"])

        # Suppress power of 2 warning from Hologram.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=Warning)

            self._hologram = Hologram(
                self.shape_padded,
                amp=amp,
                phase=phase - phase.min() + phase_sim,
                slm_shape=self._slm,
            )

    def build_affine(
        self,
        f_eff,
        units="norm",
        theta=0,
        shear_angle=0,
        offset=None,
    ):
        """
        Builds an affine transform defining the SLM to camera transformation as
        detailed in :meth:`~slmsuite.hardware.cameraslms.FourierSLM.kxyslm_to_ijcam`.

        Parameters
        ----------
        f_eff : float OR (float, float)
            Effective focal length of the
            optical train separating the Fourier-domain SLM from the camera. If a ``float`` is
            provided, ``f_eff`` is isotropic; otherwise, ``f_eff`` is defined along the SLM's
            :math:`x` and :math:`y` axes.
        units : str {"norm", "ij", "m", "cm", "mm", "um", "nm"}
            Units for the focal length ``f_eff``.

            -  ``"norm"``
                Normalized focal length in wavelengths according to the SLM's
                :attr:`~slmsuite.hardware.slms.slm.SLM.wav_um`.
                This is the default unit.
            -  ``"ij"``
                Focal length in units of camera pixels.
            -  ``"m"``, ``"cm"``, ``"mm"``, ``"um"``, ``"nm"``
                Focal length in metric units.

        theta : float
            Rotation angle (in radians, ccw) of the camera relative to the SLM orientation.
            Defaults to zero (i.e., aligned with the SLM).
        shear_angle : float OR (float, float)
            Shearing angles (in radians) along the SLM's :math:`x` and :math:`y` axes.
            If a ``float`` is provided, shear is applied isotropically.
            Defaults to zero (i.e., no shear).
        offset : (float, float) OR None
            Lateral displacement (in pixel units) of the SLM's optical axis
            from the camera's origin. If ``None``, defaults to be centered on the center
            of the camera.

        Returns
        -------
        numpy.ndarray
            Affine matrix :math:`M`. Shape ``(2, 2)``.
        numpy.ndarray
            Affine vector :math:`b`. Shape ``(1, 2)``.
        """
        if offset is None:
            offset = np.flip(self._shape) / 2

        return toolbox.build_affine(
            f_eff,
            units=units,
            theta=theta,
            shear_angle=shear_angle,
            offset=offset,
            cam_pitch_um=self._pitch_um,
            wav_um=self._slm.wav_um,
        )

    @staticmethod
    def info(verbose=True):
        """See :meth:`.Camera.info`. Returns a list with a single simulated camera entry."""
        info_list = ["SimulatedCamera"]
        if verbose:
            print(info_list)
        return info_list

    def flush(self, timeout_s=1):
        """
        See :meth:`.Camera.flush`.
        """

    def _get_exposure_hw(self):
        """See :meth:`.Camera._get_exposure_hw`."""
        return self.exposure_s

    def _set_exposure_hw(self, exposure_s):
        """See :meth:`.Camera._set_exposure_hw`."""
        self._exposure_s = exposure_s

    # Future: use WOI with Zoom FFT?

    def _render(self):
        """
        Propagates the SLM's current display to the camera plane, returning the
        far-field intensity sampled on this camera's pixels. Device-native.
        """
        if not hasattr(self, "_hologram"):
            raise RuntimeError(
                "Cannot display SimulatedCamera before affine transformation is defined."
            )

        # Update phase; calculate the far-field (keep on GPU if using cupy for follow-on interp)
        # FUTURE: in the case where sim is being used inside a GS loop, there could be
        # something clever here to use the existing Hologram's data.

        # Quantized phase
        amplitude = cp.asarray(self._slm.source["amplitude_sim"], dtype=self._hologram.dtype)
        display = cp.asarray(self._slm.display)
        if self._slm.gamma_amplitude is not None:
            levels = cp.asarray(self._slm.gamma_amplitude, dtype=self._hologram.dtype)
            amplitude = amplitude * levels[display]
        self._hologram.amp = amplitude
        phase = self._slm._display2phase(display, dtype=self._hologram.dtype)
        phase = (
            phase
            - phase.min()
            + cp.asarray(self._slm.source["phase_sim"], dtype=self._hologram.dtype)
        )

        self._hologram.reset_phase(phase)

        pixel = self._slm.pixel
        if self.plane == "nearfield":
            # The farfield under the pixel, cut by the pupil, transforms back into the image.
            ff = self._hologram.get_farfield(get=False)
            if pixel is not None:
                ff = ff * self._get_pixel_pattern(pixel, power=False)

            if self.pupil is not None:
                (ky, kx) = [
                    (cp.arange(n) - n // 2) / (n * p)
                    for (n, p) in zip(self.shape_padded, self._slm.pitch[::-1])
                ]
                ff = ff * (kx[None, :] ** 2 + ky[:, None] ** 2 <= self.pupil**2)

            img = cp.abs(cp.fft.ifftshift(cp.fft.ifft2(cp.fft.ifftshift(ff), norm="ortho"))) ** 2
            return self._sample(img, order=1, mode="constant")

        ff = self._hologram.get_farfield(get=False)
        intensity = cp.abs(ff) ** 2

        # A pixel model repeats the farfield in every Nyquist zone; without one, they are dark.
        mode = "constant" if pixel is None else "grid-wrap"
        img = self._sample(intensity, order=0, mode=mode)

        if pixel is not None:
            img = img * self._get_pixel_pattern(pixel)

        return img

    def _sample(self, intensity, order, mode):
        """
        An intensity on the padded grid, as this camera's pixels collect it: each the
        mean over its footprint times the footprint's area. Outside of the grid,
        ``mode`` applies, as :func:`scipy.ndimage.map_coordinates` takes it.
        """
        if not self._interpolate:
            return toolbox.unpad(intensity, self._shape)
        if self._knm_cam_super is None:
            img = map_coordinates(intensity, self.knm_cam, order=order, mode=mode)
        else:
            (sv, su) = self._supersample
            img = map_coordinates(intensity, self._knm_cam_super, order=order, mode=mode)
            img = img.reshape(self._shape[0], sv, self._shape[1], su).mean(axis=(1, 3))
        return img * self._pixel_area

    def _get_pixel_pattern(self, pixel, power=True):
        """
        The element pattern ``pixel`` on this camera's pixels, evaluated at the spatial
        frequency each pixel sees less the tilt of the simulated wavefront: its power or
        its amplitude. A nearfield camera takes it on the whole farfield grid.
        """
        blaze = self._slm._get_source_blaze(sim=True)
        key = (pixel, *blaze)
        if self._pixel_key != key:
            self._pixel_patterns = {}
            self._pixel_key = key
        if power not in self._pixel_patterns:
            if self._interpolate and self.plane == "farfield":
                kxy = cp.stack([cp.asarray(g) for g in self.grid])
            else:
                kxy = cp.meshgrid(
                    *[
                        (cp.arange(n) - n // 2) / (n * p)
                        for (n, p) in zip(self.shape_padded[::-1], self._slm.pitch)
                    ]
                )
                if self.plane == "farfield":
                    kxy = [toolbox.unpad(k, self._shape) for k in kxy]
                kxy = cp.stack(kxy)
            kxy = kxy - cp.asarray(blaze)[:, None, None]
            if power:
                self._pixel_patterns[power] = pixel.power(kxy).astype(cp.float32)
            else:
                self._pixel_patterns[power] = pixel.amplitude(kxy).astype(cp.complex64)

        return self._pixel_patterns[power]

    def render(self):
        """
        The noiseless farfield intensity on this camera's pixels, before the sensor
        response (:attr:`exposure_s`, :attr:`gain`, noise, clipping, and quantization)
        is applied. Each pixel integrates over its own footprint in :math:`k`-space.

        Unlike :meth:`get_image()`, the result is floating point and unclipped, so it is
        usable as a photometric reference, for instance as the diffraction-limited
        reference of :meth:`~slmsuite.holography.analysis.image_strehl()`. The underlying
        farfield carries unit total power, so the scale is arbitrary; use ratios such as
        peak-over-total. With a :attr:`~slmsuite.hardware.slms.slm.SLM.pixel` on the
        SLM, the farfield is tiled over every Nyquist zone and weighted by the pixel's
        element pattern, so the total falls with the fill factor and reflectance.
        The window, binning, and orientation are applied as
        :meth:`get_image()` applies them, so the two are pixel-for-pixel comparable.

        Returns
        -------
        numpy.ndarray
            Array of shape :attr:`shape`.
        """
        return as_numpy(self.transform(self._crop_to_woi(self._render())))

    def _apply_response(self, img):
        """
        Applies pixel efficiency, exposure, gain, and noise to the rendered optical
        field, on whichever backend ``img`` lives on.
        """
        xp = get_array_module(img)

        # Efficiency of each camera pixel (apertures in the optical train, vignetting).
        # Already on the render backend; see the _aperture property.
        if self._aperture is not None:
            img = img * self._aperture

        img = img * (self.exposure_s * self.gain)

        frame_bitresolution = 2**self.bitdepth

        # Basic noise sources.
        if self.noise is not None:
            if hasattr(self.noise, "apply"):
                img = self.noise.apply(img, self.exposure_s, frame_bitresolution)
            else:  # A user-supplied dictionary of numpy callables.
                ones = np.ones(img.shape, dtype=img.dtype) * frame_bitresolution
                for key in self.noise:
                    if key == "dark":
                        # Background/dark current - exposure dependent
                        dark = xp.asarray(self.noise["dark"](ones)) * self.exposure_s
                        img = img + dark
                    elif key == "read":
                        # Readout noise - exposure independent
                        read = xp.asarray(self.noise["read"](ones))
                        img = img + read
                    else:
                        raise RuntimeError(f"Unknown noise source {key} specified!")

        return img

    def _get_image_hw(self, timeout_s=0, quantize=True):
        """
        Calculates and returns a simulated farfield image.
        Uses cached values from :attr:`_hologram` to speed up calculation.

        The frame is left on whichever backend it was rendered on;
        :meth:`.Camera.get_image()` decides whether to copy it to the host.

        Parameters
        ----------
        timeout_s : float
            Unused parameter for standard interface.
        quantize : bool
            Whether to apply the readout: clipping at saturation and casting to
            :attr:`dtype`. :meth:`match_counts` passes ``False`` to measure the
            collected signal before the readout discards the part of it below one count.

        Returns
        -------
        numpy.ndarray OR cupy.ndarray
            Array of shape :attr:`shape`
        """
        img = self._apply_response(self._render())

        if not quantize:
            return img

        # Truncate to valid readout range [0, 2**bitdepth - 1]
        xp = get_array_module(img)
        return xp.clip(img, 0, 2**self.bitdepth - 1).astype(self.dtype)

    def match_counts(self, reference, background=None):
        """
        Sets :attr:`gain` such that the frame this camera renders *right now* totals the
        same counts as ``reference``. Use this to put a simulated camera on the same
        radiometric scale as the hardware camera it stands in for: display the same
        phase on the simulated SLM, then pass a hardware image taken at the same
        exposure. Without this, the far-field is normalized to unit total power and the
        simulated counts are arbitrary.

        Note
        ~~~~
        Call this after :attr:`exposure_s` is set, since exposure scales the counts.

        Parameters
        ----------
        reference : array_like
            An image from the camera being emulated.
        background : array_like OR None
            A blank (no signal) image from the same camera at the same exposure, whose
            total is subtracted from ``reference`` so that only signal is matched.

        Returns
        -------
        float
            The new :attr:`gain`.
        """
        target = float(np.sum(np.asarray(reference, dtype=float)))
        if background is not None:
            target -= float(np.sum(np.asarray(background, dtype=float)))

        if not target > 0:
            raise ValueError(
                "Expected reference to carry positive signal above background; "
                f"found a total of {target} counts."
            )

        # Render at unit gain without noise: the total is then the gain-independent,
        # unquantized signal that `gain` scales.
        # `_noise_spec` rides along, as setting `noise` disowns it.
        (gain, noise, spec) = (self.gain, self.noise, self._noise_spec)
        try:
            (self.gain, self.noise) = (1.0, None)
            # Deliver the frame as get_image() would, so that a windowed or binned
            # camera is matched over the pixels it actually reads out.
            frame = self._get_image_hw(0, quantize=False)
            total = float(self.transform(self._crop_to_woi(frame)).sum())
        finally:
            (self.gain, self.noise) = (gain, noise)
            self._noise_spec = spec

        if not total > 0:
            raise ValueError(
                "The simulated camera collects no light, so its gain cannot be matched "
                "to a reference. Is the far-field within the camera's field of view?"
            )

        self.gain = target / total

        return self.gain

    def set_noise_from_background(self, background, exposure_s=None):
        """
        Sets :attr:`noise` from a blank (no signal) image of the camera being emulated.
        The mean of ``background`` is attributed to the exposure-dependent ``'dark'``
        term and its standard deviation to the exposure-independent ``'read'`` term.

        Note
        ~~~~
        This is the Gaussian background plus Gaussian read term that
        :class:`SimulatedCamera` models. It is *not* photon shot noise, which scales
        with the signal and is not simulated here.

        Parameters
        ----------
        background : array_like
            A blank image from the camera being emulated.
        exposure_s : float OR None
            The exposure ``background`` was taken at. Defaults to :attr:`exposure_s`.

        Returns
        -------
        dict
            The new :attr:`noise`.
        """
        background = np.asarray(background, dtype=float)

        if exposure_s is None:
            exposure_s = self.exposure_s
        if not exposure_s > 0:
            raise ValueError(f"Expected a positive exposure; found {exposure_s}.")

        bitresolution = 2**self.bitdepth

        # 'dark' is scaled by exposure_s downstream, so divide it out here.
        dark = float(np.mean(background)) / (bitresolution * exposure_s)
        read = float(np.std(background)) / bitresolution

        return self._set_noise(dark, read)

    def _set_noise(self, dark, read):
        """
        Sets :attr:`noise` to the Gaussian background/read model from its two scalars,
        recording them in :attr:`_noise_spec` so that the model survives a
        :meth:`~slmsuite._pickling._Picklable.save()`. The callables themselves cannot
        be written to an ``.h5``; these two floats can.
        """
        self.noise = GaussianDetectorNoise(dark, read)

        return self.noise


class GaussianDetectorNoise:
    """
    Gaussian background and readout noise model for :class:`SimulatedCamera`.

    Attributes
    ----------
    dark : float
        Exposure-dependent dark current / fixed background pedestal rate, normalized to dynamic range.
    read : float
        Exposure-independent readout noise standard deviation, normalized to dynamic range.
    """

    def __init__(self, dark=0.0, read=0.0):
        self.dark = float(dark)
        self.read = float(read)

    def apply(self, img, exposure_s, frame_bitresolution):
        """
        Adds the dark and read terms to ``img``, on whichever backend it lives on.
        """
        xp = get_array_module(img)
        if self.dark != 0:
            # Background/dark current; exposure dependent.
            img = img + (self.dark * frame_bitresolution) * exposure_s
        if self.read != 0:
            # Readout noise; exposure independent.
            read = xp.random.normal(0, self.read * frame_bitresolution, size=img.shape)
            if img.dtype.kind == "f":
                # normal() hands back float64; do not widen the frame on the way through.
                read = read.astype(img.dtype, copy=False)
            img = img + read
        return img

    def __repr__(self):
        return f"GaussianDetectorNoise(dark={self.dark}, read={self.read})"
