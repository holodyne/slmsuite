from scipy.ndimage import map_coordinates

from slmsuite._logging import _Loggable
from slmsuite.holography.algorithms._header import *
from slmsuite.holography.algorithms._hologram import _HologramWeighting
from slmsuite.holography.algorithms._stats import _HologramStats

# Fraction of the brightest part of the whole image, inside the target, below which a
# pixel counts as unlit and does not set the scale of the amplitude.
_LIT_FRACTION = 0.1


class NearfieldHologram(_HologramWeighting, _Loggable):
    r"""
    Shapes the image of an SLM on a camera toward a target, by camera feedback on the
    amplitude of each SLM pixel.

    Where a :class:`Hologram` solves for a phase whose farfield is the target, the
    solution here is an :attr:`amplitude` in the plane of the target, which
    :meth:`~slmsuite.hardware.slms.slm.SLM.set_amplitude` displays. It is updated by
    the rules of the weighted Gerchberg-Saxton methods, and scaled so that the dimmest
    lit part of the whole SLM's image inside the bright half of the target reaches the
    target with unit amplitude.

    Attributes
    ----------
    cameraslm : slmsuite.hardware.cameraslms.NearfieldSLM
        The SLM and the camera which images it, with a nearfield calibration.
    target_ij : numpy.ndarray
        Target amplitude in the camera basis (``"ij"``), normalized.
    target : numpy.ndarray
        Target amplitude resampled onto the pixels of the SLM, normalized.
    amplitude : numpy.ndarray OR None
        Amplitude of each SLM pixel in :math:`[0, 1]`, which the optimization updates.
        ``None`` until the first optimization measures the whole SLM.
    img_ij : numpy.ndarray OR None
        Measured amplitude in the camera basis, or ``None`` if the display has changed
        since the last measurement.
    img_xy : numpy.ndarray OR None
        :attr:`img_ij` resampled onto the pixels of the SLM.
    iter : int
        Number of iterations optimized so far.
    flags : dict
        Method, feedback and their parameters. See :meth:`Hologram.optimize`.
    stats : dict
        Statistics of each iteration. See :meth:`plot_stats`.
    """

    _feedback_supported = ("experimental",)

    _calculate_stats = staticmethod(_HologramStats._calculate_stats)
    _update_stats_dictionary = _HologramStats._update_stats_dictionary
    plot_stats = _HologramStats.plot_stats

    def __init__(self, target, cameraslm):
        r"""
        Parameters
        ----------
        target : array_like
            Target amplitude in the camera basis (``"ij"``), of the shape of the camera,
            in any units.
        cameraslm : slmsuite.hardware.cameraslms.NearfieldSLM
            See :attr:`cameraslm`.

        Raises
        ------
        ValueError
            If the target is not of the shape of the camera, is not finite, or is dark
            where the SLM is imaged.
        """
        self.cameraslm = cameraslm
        self.dtype = np.float32

        target = np.asarray(as_numpy(target), dtype=self.dtype)
        if target.shape != tuple(cameraslm.cam.shape):
            raise ValueError(
                f"Expected a target of shape {tuple(cameraslm.cam.shape)}; got {target.shape}."
            )
        if not np.all(np.isfinite(target)):
            raise ValueError("Expected a finite target.")

        # Camera pixel (row, column) which images each SLM pixel.
        (h, w) = cameraslm.slm.shape
        xy = np.array(np.meshgrid(np.arange(w), np.arange(h))).reshape(2, -1)
        self._coordinates = cameraslm.xyslm_to_ijcam(xy)[::-1].reshape(2, h, w)

        self.target = map_coordinates(target, self._coordinates, order=1)
        if not np.any(self.target > 0):
            raise ValueError("The target is dark where the SLM is imaged.")
        self.target *= 1 / self._norm(self.target, xp=np)
        self.target_ij = target / self._norm(target, xp=np)
        self._bright = self.target > self.target.max() / 2

        self.flags = {"method": "", "feedback": "experimental"}
        self.reset()

        _Loggable.__init__(self)

    def reset(self):
        """Forgets the amplitude and clears the statistics."""
        self.amplitude = None
        self.img_ij = self.img_xy = None
        self.iter = 0
        self.stats = {"method": [], "flags": {}, "stats": {}}

    def get_amplitude(self):
        r"""
        The amplitude to display: the whole SLM, until an optimization has shaped it.

        Returns
        -------
        numpy.ndarray
            Amplitude of each SLM pixel, in :math:`[0, 1]`.
        """
        return np.ones_like(self.target) if self.amplitude is None else self.amplitude

    def measure(self):
        """
        Displays the amplitude and fills :attr:`img_ij` and :attr:`img_xy` with a new
        image from the camera, unless they are current.
        """
        if self.img_ij is None:
            self.cameraslm.slm.set_amplitude(self, settle=True)
            self.cameraslm.cam.flush()
            image = np.clip(as_numpy(self.cameraslm.cam.get_image()), 0, None)
            self.img_ij = np.sqrt(image, dtype=self.dtype)
            self.img_xy = map_coordinates(self.img_ij, self._coordinates, order=1)

    def optimize(
        self,
        method="WGS-Leonardo",
        maxiter=10,
        verbose=True,
        callback=None,
        feedback=None,
        stat_groups=None,
        **kwargs,
    ):
        r"""
        Optimizes the amplitude toward the target, and leaves the result on display.

        Parameters
        ----------
        method : str
            Rule by which the measured image updates the amplitude: one of the weighted
            methods of :meth:`Hologram.optimize`, such as ``"WGS-Leonardo"``.
        maxiter : int
            Number of iterations to optimize before terminating.
        verbose : bool
            Whether to display a :mod:`tqdm` progress bar.
        callback : callable OR None
            Called with this object each iteration, after the measurement. The
            optimization exits if it returns ``True``.
        feedback : str OR None
            Only ``"experimental"``, the default: the image from the camera.
        stat_groups : list of str OR None
            ``"experimental_ij"`` (or ``"experimental"``) records statistics of the
            measured image against the target each iteration.
        **kwargs
            Flags of the method, such as ``feedback_exponent``. See
            :meth:`Hologram.optimize`.

        Raises
        ------
        ValueError
            If the method is not a weighted one, if a statistics group or flag is one
            this class cannot record, or if the whole SLM leaves the bright half of the
            target dark.
        """
        if not method.startswith("WGS-"):
            raise ValueError(f"Expected a weighted method ('WGS-...'); got '{method}'.")
        unsupported = set(stat_groups or []) - {"experimental", "experimental_ij"}
        if unsupported or kwargs.get("raw_stats"):
            raise ValueError(
                f"Statistics {sorted(unsupported) or 'raw_stats'} are not supported by "
                f"{type(self).__name__}; use 'experimental_ij'."
            )
        name = kwargs.pop("name", None)
        self._update_flags(method, feedback, stat_groups, **kwargs)

        iterations = range(maxiter)
        if verbose and maxiter > 1:
            iterations = tqdm(iterations, desc=name)

        if self.amplitude is None:
            self.measure()
            lit = self._bright & (self.img_xy > _LIT_FRACTION * self.img_xy[self._bright].max())
            if not np.any(lit):
                self.img_ij = self.img_xy = None
                raise ValueError("The whole SLM leaves the bright half of the target dark.")
            scale = np.min(self.img_xy[lit] / self.target[lit])
            with np.errstate(divide="ignore", invalid="ignore"):
                amplitude = np.nan_to_num(scale * self.target / self.img_xy, posinf=1)
            self.amplitude = np.clip(amplitude, 0, 1)
            self.img_ij = self.img_xy = None

        for _ in iterations:
            self.measure()

            if callback is not None and callback(self):
                break

            stats = {}
            if self.flags["stat_groups"]:
                stats["experimental_ij"] = self._calculate_stats(
                    self.img_ij, self.target_ij, xp=np, efficiency_compensation=True
                )
            self._update_stats_dictionary(stats)

            # The rule returns normalized weights; the typical pixel keeps its amplitude.
            before = self.amplitude[self._bright]
            with np.errstate(divide="ignore", invalid="ignore"):
                self._update_weights_generic(self.amplitude, self.img_xy, self.target, xp=np)
                self.amplitude *= 1 / np.nanmedian(self.amplitude[self._bright] / before)
            np.clip(self.amplitude, 0, 1, out=self.amplitude)
            self.img_ij = self.img_xy = None
            self.iter += 1

        self.cameraslm.slm.set_amplitude(self, settle=True)
