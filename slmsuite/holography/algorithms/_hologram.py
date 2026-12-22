import copy
from typing import ClassVar

from slmsuite._logging import _Loggable, make_logger
from slmsuite.holography.algorithms._header import *
from slmsuite.holography.algorithms._stats import _HologramStats

logger = make_logger(__name__)


if torch is not None:

    class ComplexMSELoss(torch.nn.modules.loss._Loss):
        r"""
        Squared error between the farfield and the target over the defined target pixels.

        Undefined (``nan``) target pixels, such as an MRAF noise region, carry no error.
        The error is summed over the defined pixels by default.

        Parameters
        ----------
        efficiency : float OR None
            Fraction of the farfield power requested in the defined pixels: the unit-norm
            target is scaled by :math:`\sqrt{\eta}` and the remaining power is left to the
            undefined pixels. ``None`` leaves the scale free, comparing the shape of the
            farfield over the defined pixels with that of the target; nothing then holds
            the power in the defined pixels, which settles at what the constraints allow.
        phase : array_like OR float OR None
            Target farfield phase in radians, up to a global phase: an array of the shape
            of the target, or a scalar for a flat phase.
            ``None`` compares amplitudes only, leaving the farfield phase free.
            A phase constraint bounds the reachable efficiency; requesting more
            costs uniformity.

        Raises
        ------
        ValueError
            If ``efficiency`` is out of range, or ``reduction`` is not ``"sum"`` or ``"mean"``.
        """

        __constants__: ClassVar[list[str]] = ["reduction"]

        def __init__(
            self, size_average=None, reduce=None, reduction: str = "sum", efficiency=1, phase=None
        ) -> None:
            super().__init__(size_average, reduce, reduction)
            if efficiency is not None and not 0 < efficiency <= 1:
                raise ValueError("efficiency must be in (0, 1], or None.")
            if self.reduction not in ("sum", "mean"):
                raise ValueError(f"reduction must be 'sum' or 'mean'; got '{self.reduction}'.")
            self.efficiency = efficiency
            self.phase = phase

        @property
        def phase(self):
            return self._phase

        @phase.setter
        def phase(self, phase):
            self._phase = phase
            self._phasor = None

        def forward(self, input, target):
            # Undefined pixels are zeroed in both the farfield and the target.
            defined = ~torch.isnan(target)
            target = torch.nan_to_num(target)
            tiny = torch.finfo(target.dtype).tiny
            scope = input
            input = torch.where(defined, input, 0)
            if self.efficiency is None:
                scope = input
            # Clamped under the root, whose gradient is infinite at zero.
            power = torch.sum(torch.square(torch.abs(scope)))
            input = input / torch.sqrt(torch.clamp(power, min=tiny))

            if self.phase is None:
                input = torch.abs(input)
                overlap = torch.sum(target * input)
            else:
                if np.ndim(self.phase) > 0:
                    stale = self._phasor is None or self._phasor.device != input.device
                    if stale or self._phasor.dtype != input.dtype:
                        phase = torch.as_tensor(self.phase, device=input.device)
                        self._phasor = torch.exp(-1j * phase).to(input.dtype)
                    input = input * self._phasor
                overlap = torch.sum(target * input)
                # Rotate by the best global phase.
                input = input * torch.sgn(torch.conj(overlap))
                overlap = torch.abs(overlap)

            if self.efficiency is None:
                target = target * overlap / torch.clamp(torch.sum(torch.square(target)), min=tiny)
            elif self.efficiency != 1:
                target = target * np.sqrt(self.efficiency)

            error = torch.sum(torch.square(torch.abs(input - target)))
            if self.reduction == "mean":
                # A complex error counts its real and imaginary parts.
                error = error / (torch.sum(defined) * (1 if self.phase is None else 2))
            return error

    class MaxUniformLoss(torch.nn.modules.loss._Loss):
        __constants__: ClassVar[list[str]] = ["reduction"]

        def __init__(self, size_average=None, reduce=None, reduction: str = "mean") -> None:
            super().__init__(size_average, reduce, reduction)

        def forward(self, input, target):
            return -torch.sum(torch.square(torch.abs(input))) + 10 * torch.std(torch.abs(input))


class _HologramWeighting:
    """
    Hidden superclass with the flag parsing and the weight update rules which every
    optimization of the weighted Gerchberg-Saxton family shares.
    """

    def _update_flags(self, method, feedback, stat_groups, **kwargs):
        """
        Helper function for :meth:`optimize()` to parse arguments.
        """
        # 0) Check and record method.
        methods = list(ALGORITHM_DEFAULTS.keys())
        if method not in methods:
            raise ValueError(f"Unrecognized method '{method}'.\nValid methods include {methods}")
        self.flags["method"] = method

        # 1) Parse flags:
        # 1.0) Only Kim latches fixed_phase, and only mid-run; a user flag is set below.
        if "Kim" not in method:
            self.flags["fixed_phase"] = False

        # 1.1) Set defaults if not already set.
        for flag, value in ALGORITHM_DEFAULTS[method].items():
            if flag not in self.flags:
                self.flags[flag] = copy.deepcopy(value)
        if "fixed_phase" not in self.flags:
            self.flags["fixed_phase"] = False

        # 1.2) Parse kwargs as flags.
        for flag in kwargs:
            self.flags[flag] = kwargs[flag]

        # 1.3) Add in non-defaulted flags, with error checks
        if stat_groups is None:
            stat_groups = []
        for group in stat_groups:
            if group not in STAT_GROUP_OPTIONS:
                raise ValueError(
                    f"Statistics group '{group}' not recognized.\n"
                    f"Valid options: {STAT_GROUP_OPTIONS}"
                )
        self.flags["stat_groups"] = stat_groups

        if feedback is not None:
            if feedback not in FEEDBACK_OPTIONS:
                raise ValueError(
                    f"Feedback '{feedback}' not recognized as a feedback option.\nValid options: {FEEDBACK_OPTIONS}"
                )
            # FEEDBACK_OPTIONS is what exists; this is what this class can act on.
            # Anything else would be accepted and then never weight anything.
            if feedback not in self._feedback_supported:
                raise ValueError(
                    f"Feedback '{feedback}' is not supported by {type(self).__name__}.\n"
                    f"Supported options: {list(self._feedback_supported)}"
                )
            self.flags["feedback"] = feedback

        # 1.4) Log the method-specific flags.
        self.logger.debug(
            "Optimizing with '%s' using method-specific flags: %s",
            method,
            {
                key: value
                for (key, value) in self.flags.items()
                if key in ALGORITHM_DEFAULTS[method]
            },
        )

    def _update_weights_generic(self, weight_amp, feedback_amp, target_amp, xp=cp, nan_checks=True):
        """
        Helper function to process weight feedback according to the chosen weighting method.

        Caution
        ~~~~~~~
        ``weight_amp`` **is** modified in-place.

        Parameters
        ----------
        weight_amp : numpy.ndarray OR cupy.ndarray
            Weights to update.
        feedback_amp : numpy.ndarray OR cupy.ndarray
            Measured or result amplitudes corresponding to ``weight_amp``.
            Should be the same size as ``weight_amp``.
        target_amp : numpy.ndarray OR cupy.ndarray OR None
            Necessary in the case where ``target_amp`` is not uniform, such that the weighting can
            properly be applied to bring the feedback closer to the target.
        xp : module
            This function is used by both :mod:`cupy` and :mod:`numpy`, so we have the option
            for either. Defaults to :mod:`cupy`.
        nan_checks : bool
            Whether to enable checks to avoid division by zero or ``nan`` infiltration.

        Returns
        -------
        numpy.ndarray OR cupy.ndarray
            The updated ``weight_amp``.
        """
        method = self.flags["method"].lower()
        if method[:4] != "wgs-":
            raise ValueError("Weighting is only for WGS.")
        method = method[4:]

        feedback_corrected = xp.array(feedback_amp, copy=True, dtype=self.dtype)
        feedback_corrected *= 1 / Hologram._norm(feedback_corrected, xp=xp)

        if "wu" in method or "tanh" in method:  # Additive
            target_amp = xp.array(target_amp, copy=True, dtype=self.dtype)
            target_amp *= 1 / Hologram._norm(target_amp, xp=xp)
            feedback_corrected *= -1
            feedback_corrected += target_amp
        else:  # Multiplicative
            xp.divide(
                feedback_corrected,
                xp.array(target_amp, copy=(False if np.__version__[0] == "1" else None)),
                out=feedback_corrected,
            )

            if nan_checks:
                feedback_corrected[feedback_corrected == xp.inf] = 1
                feedback_corrected[
                    xp.array(target_amp, copy=(False if np.__version__[0] == "1" else None)) == 0
                ] = 1

                xp.nan_to_num(feedback_corrected, copy=False, nan=1)

        # Fix feedback according to the desired method.
        if "leonardo" in method or "kim" in method:
            # 1/(x^p)
            xp.power(feedback_corrected, -self.flags["feedback_exponent"], out=feedback_corrected)
        elif "nogrette" in method.lower():
            # 1/(1 - g(1 - x/<x>))
            feedback_corrected *= -(1 / xp.nanmean(feedback_corrected))
            feedback_corrected += 1
            feedback_corrected *= -self.flags["feedback_factor"]
            feedback_corrected += 1
            xp.reciprocal(feedback_corrected, out=feedback_corrected)
        elif "wu" in method:
            feedback_corrected = xp.exp(self.flags["feedback_exponent"] * feedback_corrected)
        elif "tanh" in method:
            feedback_corrected = self.flags["feedback_factor"] * xp.tanh(
                self.flags["feedback_exponent"] * feedback_corrected
            )
            feedback_corrected += 1
        else:
            raise ValueError(
                f"Method '{self.flags['method']}' not recognized by Hologram.optimize()"
            )

        if nan_checks:
            feedback_corrected[feedback_corrected == xp.inf] = 1

        # Update the weights.
        weight_amp *= feedback_corrected

        if nan_checks:
            xp.nan_to_num(weight_amp, copy=False, nan=0.0001)
            # weight_amp[weight_amp == np.inf] = 1

        # Normalize amp, as methods may have broken conservation.
        weight_amp *= 1 / Hologram._norm(weight_amp, xp=xp)

        return weight_amp

    @staticmethod
    def _norm(matrix, xp=cp):
        r"""
        Computes the root of the sum of squares of the given ``matrix``.

        .. math:: \sqrt{\iint |\vec{E}|^2}.

        Parameters
        ----------
        matrix : numpy.ndarray OR cupy.ndarray
            Data, potentially complex.
        xp : module
            This function is used by :mod:`cupy`, :mod:`numpy`, and :mod:`torch`,
            so we have the option for any of the three. Defaults to :mod:`cupy`.

        Returns
        -------
        float
            The result.
        """
        if torch is not None and torch.is_tensor(matrix):
            xp = torch

        if xp is torch:
            is_complex = torch.is_complex(matrix)
        else:
            is_complex = xp.iscomplexobj(matrix)

        if is_complex:
            return xp.sqrt(xp.nansum(xp.square(xp.abs(matrix))))
        else:
            return xp.sqrt(xp.nansum(xp.square(matrix)))


class Hologram(_HologramStats, _HologramWeighting, _Loggable):
    r"""
    Phase retrieval methods applied to holography (DFT-based).
    See :meth:`.optimize()` to learn about the methods implemented for hologram optimization.

    Tip
    ~~~
    The Fourier domain (``"kxy"``) of an SLM with shape :attr:`slm_shape` also has the shape
    :attr:`slm_shape` under discrete Fourier transform. The extents of this
    domain correspond to the edges of the farfield determined by physical constants
    as :math:`\pm\frac{\lambda}{2\Delta x}` radians, where :math:`\Delta x`
    is the SLM pixel pitch. This means that resolution of the farfield
    :math:`\pm\frac{\lambda}{2N_x\Delta x}` radians can be quite poor with small
    resolution :math:`N_x`. The solution is to zero-pad the SLM nearfield
    --- artificially increasing the width :math:`N_x` and height
    :math:`N_y` while the extent of the non-zero nearfield data remains the same ---
    and thus enhance the resolution of the farfield.
    In practice, padding is accomplished by passing a :attr:`shape` or
    :attr:`target` of appropriate shape (see constructor :meth:`.__init__()` and subclasses),
    potentially with the aid of the static helper function :meth:`.get_padded_shape()`.

    Note
    ~~~~
    :attr:`target`, :attr:`weights`, :attr:`phase_ff`, and :attr:`amp_ff` are all
    matrices of shape :attr:`shape`. To save memory, the matrices :attr:`phase` and :attr:`amp`
    are stored with the (smaller, but not strictly smaller) shape :attr:`slm_shape`.
    Also to save memory, :attr:`phase_ff` and :attr:`amp_ff` are set to ``None`` on construction,
    and only initialized if they need to be used. Any code additions should check for ``None``.

    Tip
    ~~~
    Due to imperfect SLM diffraction efficiency, undiffracted light will
    be present at the center of the :attr:`target`.
    This is called the zeroth order diffraction peak.
    To avoid this peak, consider shifting
    the data contained in :attr:`target` away from the center.

    Tip
    ~~~
    For mixed region amplitude freedom (MRAF) capabilities, set the part of the
    :attr:`target` desired as a 'noise region' to ``nan``.
    See :meth:`optimize()` for more details.
    :class:`SpotHologram` has spot-specific methods for generated noise region pattern.

    Caution
    ~~~~~~~
    By default, arguments passed to the constructor (:attr:`phase`, :attr:`amp`, ... )
    are stored directly as attributes **without copying**, when possible. These will be
    modified in place. However, :mod:`numpy` arrays passed to :mod:`cupy` will naturally
    be copied onto the GPU and arrays of incorrect :attr:`dtype` will likewise be copied
    and casted. This lack of copying is desired in many cases, such that external routines
    access the same data, but the user can choose to pass copied arrays if this behavior is undesired.

    Attributes
    ----------
    slm_shape : (int, int)
        The shape of the **nearfield** device producing the hologram in the **farfield**
        in :mod:`numpy` ``(h, w)`` form. This is important to record because
        certain optimizations and calibrations depend on it. If multiple of :attr:`slm_shape`,
        :attr:`phase`, or :attr:`amp` are not ``None`` in the constructor, the shapes must agree.
        If all are ``None``, then the shape of the :attr:`target` is used instead
        (:attr:`slm_shape` == :attr:`shape`).
    shape : (int, int)
        The shape of the computational space in the **nearfield** and **farfield**
        in :mod:`numpy` ``(h, w)`` form.
        Corresponds to the ``"knm"`` basis in the **farfield**.
        This often differs from :attr:`slm_shape` due to padding of the **nearfield**.
    phase : numpy.ndarray OR cupy.ndarray
        **nearfield** phase pattern to optimize.
        Initialized to a uniform random phase by default (``None``), drawn from
        :mod:`cupy`'s global generator when :mod:`cupy` is available and :mod:`numpy`'s
        otherwise.
        This is of shape :attr:`slm_shape`
        and (upon copying to :attr:`nearfield` during optimization)
        padded to shape :attr:`shape`.
    amp : numpy.ndarray OR cupy.ndarray
        **nearfield** source amplitude pattern (i.e. image-space constraints).
        Uniform illumination is assumed by default (``None``).
        This is of shape :attr:`slm_shape`
        and (upon copying to :attr:`nearfield` during optimization)
        padded to shape :attr:`shape`.
    nearfield : numpy.ndarray OR cupy.ndarray
        Helper variable to encode the data in
        :attr:`phase` and :attr:`amp` as a single complex matrix.
        This is of shape :attr:`shape`.
    target : numpy.ndarray OR cupy.ndarray
        Desired **farfield** amplitude in the ``"knm"`` basis. The goal of optimization.
        This is of shape :attr:`shape` in DFT-based algorithms, but differs for
        :class:`CompressedSpotHologram`.
    weights : numpy.ndarray OR cupy.ndarray
        The mutable **farfield** amplitude in the ``"knm"`` basis used in GS.
        Starts as :attr:`target` but may be modified by weighted feedback in WGS.
        This is of the same shape as :attr:`target`.
    farfield : numpy.ndarray OR cupy.ndarray
        Helper variable to encode the data in the farfield as a single complex matrix.
        This is of the same shape as :attr:`target`.
    phase_ff : numpy.ndarray OR cupy.ndarray
        Algorithm-constrained **farfield** phase in the ``"knm"`` basis.
        Used as a helper variable for optimization.
        Stored for computational algorithms which desire to fix the phase in the farfield
        (see :meth:`~slmsuite.holography.algorithms.Hologram.optimize_gs`).
        This is of the same shape as :attr:`target`.
    pixel : :class:`~slmsuite.holography.toolbox.Pixel` OR None
        The :attr:`~slmsuite.hardware.slms.slm.SLM.pixel` of the SLM this hologram was
        built from, read again by :meth:`reset`. ``None`` if the pixel is not modeled.
        Computational feedback and statistics weight :attr:`amp_ff` by its element
        pattern, so that optimization compensates for the envelope and the efficiency is a
        fraction of the incident power; :attr:`amp_ff` itself stays the discrete Fourier
        transform. Assigning a :class:`~slmsuite.holography.toolbox.Pixel` uses it from
        the next iteration, taking the SLM's wavefront correction to carry no blaze, and
        :meth:`reset` keeps it.
    amp_ff : numpy.ndarray OR cupy.ndarray OR None
        **Farfield** amplitude in the ``"knm"`` basis.
        Used for comparing this, the computational result, with the :attr:`target`.
        This is of the same shape as :attr:`target`.
    dtype : type
        Datatype for real arrays.
        The default is ``float32``.
    dtype_complex : type
        Datatype for complex arrays. The complex numbers follow :mod:`numpy`
        `type promotion <https://numpy.org/doc/stable/reference/routines.fft.html#type-promotion>`_.
        Complex datatypes are derived from :attr:`dtype`:

        - ``float32`` -> ``complex64`` (the default :attr:`dtype`)
        - ``float64`` -> ``complex128``

        ``float16`` is *not* recommended for :attr:`dtype` because ``complex32`` is not
        implemented by :mod:`numpy`.
    propagation_kernel : numpy.ndarray OR cupy.ndarray OR None
        Allows the user to target holography at different depths or aberration spaces.
        This is also applied for
        :class:`~slmsuite.holography.algorithms.FeedbackHologram`
        and subclasses to :meth:`~slmsuite.holography.algorithms.FeedbackHologram.measure()`
        the hologram at the desired plane.
        If ``None``, this feature is not used and no depth or aberration
        transformation is applied.
    iter : int
        Tracks the current iteration number.
    flags : dict
        Helper flags to store custom persistent variables for optimization.
        These flags are generally changed by passing as a ``kwarg`` to
        :meth:`~slmsuite.holography.algorithms.Hologram.optimize()`.
        Contains the following keys:

         - ``"method"`` : ``str``
            Stores the method used for optimization.
            See :meth:`~slmsuite.holography.algorithms.Hologram.optimize()`.
         - ``"feedback"`` : ``str``
            Stores the values passed to
            :meth:`~slmsuite.holography.algorithms.Hologram.optimize()`.
         - ``"stat_groups"`` : ``list of str``
            Stores the values passed to
            :meth:`~slmsuite.holography.algorithms.Hologram.optimize()`.
         - ``"fixed_phase"`` : ``bool``
            Fixes the farfield phase as mandated by certain weighted algorithms
            (see :meth:`~slmsuite.holography.algorithms.Hologram.optimize_gs()`).
         - ``"raw_stats"`` : ``bool``
            Whether to store raw stats: the raw image and feedback data for each
            iteration. Note that this can be a good amount of data.
         - ``"blur_ij"`` : ``float``
            See :meth:`~slmsuite.holography.algorithms.FeedbackHologram.ijcam_to_knmslm()`.
         - Other user-defined flags.

    stats : dict
        Dictionary of useful statistics. Data is stored in lists, with indices corresponding
        to each iteration. Contains:

         - ``"method"`` : ``list of str``
            Method used for each iteration.
         - ``"flags"`` : ``dict of lists``
            Each key corresponds to a flag that was used at least once. If it is ``np.nan``
            on a given iteration, then it was undefined at that point (update functions
            keep track of all this).
         - ``"stats"`` : ``dict of dicts of lists``
            Same format as ``"flags"``, except with another layer of hierarchy corresponding
            to the source (group) of the given stats. This is to differentiate standard deviations
            computed computationally and experimentally.

        See :meth:`._update_stats()` and :meth:`.plot_stats()`.
    """

    _pickle: ClassVar[list] = [
        "slm_shape",
        "shape",
        "iter",
        "flags",
        "stats",
    ]
    _pickle_data: ClassVar[list] = [
        "phase",
        "amp",
        "target",
        "weights",
        "phase_ff",
        "propagation_kernel",
    ]

    # Feedback sources this class can actually weight against.
    _feedback_supported = ("computational",)

    # Maps a phase onto the field its SLM realizes for it; None for an ideal phase SLM.
    _realized_field = None

    def __init__(
        self,
        target,
        amp=None,
        phase=None,
        slm_shape=None,
        dtype=np.float32,
        propagation_kernel=None,
        name=None,
        **kwargs,
    ):
        r"""
        Initialize datastructures for optimization.
        When :mod:`cupy` is enabled, arrays are initialized on the GPU as :mod:`cupy` arrays:
        take care to use class methods to access these parameters instead of editing
        them directly, as :mod:`cupy` arrays behave slightly differently than numpy arrays in
        some cases.

        Parameters additional to class attributes are described below:

        Parameters
        ----------
        target : numpy.ndarray OR cupy.ndarray OR (int, int) OR None
            Target **amplitude** to optimize to.
            This is the square root of the target **power**.
            The user can also pass a shape in :mod:`numpy` ``(h, w)`` form,
            and this constructor will create an empty target of all zeros.
            :meth:`.get_padded_shape()` can be of particular help for calculating the
            shape that will produce desired results (in terms of precision, etc).
            ``None`` is used internally.
        amp : array_like OR None
            The nearfield amplitude. This is the square root of the power at the SLM plane.
            See :attr:`amp`. Of shape :attr:`slm_shape`.
        phase : array_like OR None
            The nearfield initial phase. This is the displayed wavefront at the SLM plane.
            See :attr:`phase`. :attr:`phase` should only be passed if the user wants to
            precondition the optimization. Of shape :attr:`slm_shape`.
        slm_shape : (int, int) OR :class:`~slmsuite.hardware.cameraslms.FourierSLM` OR :class:`~slmsuite.hardware.slms.slm.SLM` OR None
            The shape of the nearfield of the SLM in :mod:`numpy` `(h, w)` form.
            Optionally, as a quality of life feature, the user can pass a
            :class:`~slmsuite.hardware.cameraslms.FourierSLM` or
            :class:`~slmsuite.hardware.slms.slm.SLM` instead,
            and ``slm_shape`` (and ``amp`` if it is ``None``) are populated from this.
            If ``None``, tries to use the shape of ``amp`` or ``phase``, but if these
            are not present, defaults to :attr:`shape` (which is usually determined by ``target``).
        dtype : type
            See :attr:`dtype`; the type to use for stored arrays. The user should choose
            this as a tradeoff between precision, memory size, and compute time.
        propagation_kernel : array_like OR None
            Primarily used for targeting holography at a different depth plane, encoded
            by a focusing kernel. :class:`MultiplaneHologram`, targeting several depth planes,
            must make use of this parameter to 'bake' the information for each plane
            into the composite hologram.
            A more advanced use of this feature is to
            target different positions in aberration-space, i.e. have a unique
            wavefront calibration baked into the hologram for each plane.

            The kernel must be of shape :attr:`slm_shape`.
            If ``None``, this feature is unused (the kernel is an ideal DFT).

            Tip
            ~~~
            The unit conversions necessary to convert a depth into a Zernike focusing
            parameter are stored in a ``cameraslm``, and can be accessed via
            :meth:`~slmsuite.holography.toolbox.convert_vector`.

            .. highlight:: python
            .. code-block:: python

                # Convert a floating point Z depth from a desired units to Zernike units.
                depth_zernike = convert_vector(
                    (0, 0, depth),
                    from_units="{depth_units}",
                    to_units="zernike",
                    hardware=cameraslm,
                )

                # The ANSI Zernike indices (2,1,4) [x,y,z]
                # are automatically assumed from the 3-vector.
                propagation_kernel = toolbox.phase.zernike_sum(
                    grid=cameraslm,
                    indices=None,
                    weights=depth_zernike,
                )

            Note
            ~~~~
            Is ignored for :class:`~slmsuite.holography.algorithms.CompressedSpotHologram`.
        name : str OR None
            Name used by the logger. Defaults to the class name.
        **kwargs
            Passed to :attr:`flags`.
        """
        # 1) Determine the shape of the SLM. We have three sources of this shape, which are
        # optional to pass, but must be self-consistent if passed:
        #
        #  a) The shape of the nearfield amplitude
        #  b) The shape of the seed nearfield phase
        #  c) slm_shape itself (which is set to the shape of a passed SLM, if given).
        #
        # If no parameter is passed for a given shape, the shape is set to (nan, nan) to
        # prepare for a vote (next section).

        # Option a
        if amp is None or np.ndim(amp) != 2:  # Only a 2D amp carries a shape.
            amp_shape = (np.nan, np.nan)
        else:
            amp_shape = np.shape(amp)

        # Option b
        if phase is None:
            phase_shape = (np.nan, np.nan)
        else:
            phase_shape = phase.shape

        # Option c
        self._set_pixel(slm_shape)
        if slm_shape is None:
            slm_shape = (np.nan, np.nan)
        else:
            try:  # Check if slm_shape is a CameraSLM.
                if amp is None:
                    amp = slm_shape.slm._get_source_amplitude()
                    amp_shape = amp.shape
                slm_shape = slm_shape.slm.shape
            except Exception:
                try:  # Check if slm_shape is an SLM
                    if amp is None:
                        amp = slm_shape._get_source_amplitude()
                        amp_shape = amp.shape
                    slm_shape = slm_shape.shape

                except Exception:  # (int, int) case
                    pass

            if len(slm_shape) != 2:
                slm_shape = (np.nan, np.nan)

        # 1) [cont] We now have a few options for what the shape of the SLM could be.
        # Parse these to validate consistency.
        stack = np.vstack((amp_shape, phase_shape, slm_shape))
        if np.all(np.isnan(stack)):
            self.slm_shape = None
        else:
            self.slm_shape = np.rint(np.nanmean(stack, axis=0)).astype(int)

            if not np.isnan(amp_shape[0]) and not np.all(self.slm_shape == np.array(amp_shape)):
                raise ValueError(
                    "The shape of amplitude (via `amp` or SLM) is not equal to the "
                    "shapes of the provided initial phase (`phase`) or SLM (via `target` or `slm_shape`)"
                )
            if not np.isnan(phase_shape[0]) and not np.all(self.slm_shape == np.array(phase_shape)):
                raise ValueError(
                    "The shape of the initial phase (`phase`) is not equal to the "
                    "shapes of the provided amplitude (via `amp` or SLM) or SLM (via `target` or `slm_shape`)"
                )
            if not np.isnan(slm_shape[0]) and not np.all(self.slm_shape == np.array(slm_shape)):
                raise ValueError(
                    "The shape of SLM (via `target` or `slm_shape`) is not equal to the "
                    "shapes of the provided initial phase (`phase`) or amplitude (via `amp` or SLM)"
                )

            self.slm_shape = tuple(self.slm_shape)

        # 1.5) Parse target and create shape.
        if target is None:  # Multi or Compressed Hologram.
            if self.slm_shape is None:
                raise ValueError("SLM shape must be provided through cameraslm=")

            self.shape = self.slm_shape

            # Don't initialize memory for Multi
            if target is None:
                target = []
        else:  # Other cases
            if len(target) == 2:  # (int, int) was passed.
                self.shape = target
                target = None
            elif len(np.shape(target)) == 2:  # array_like (true target) passed.
                self.shape = np.shape(target)
            else:
                raise ValueError(f"Unexpected target {target}.")

            # Warn the user about powers of two if not multiplane hologram.
            if any(np.log2(self.shape) != np.round(np.log2(self.shape))) and not hasattr(
                self, "holograms"
            ):
                warnings.warn(
                    f"Hologram target shape {self.shape} is not a power of 2; consider using "
                    ".get_padded_shape() to pad to powers of 2 and speed up "
                    "FFT computation. While some FFT solvers support other prime powers "
                    "(3, 5, 7, ...), literature suggests that GPU support is best for powers of 2."
                )

        if self.slm_shape is None:
            self.slm_shape = self.shape

        # 2) Initialize variables.
        # Save the data type.
        dtype = np.dtype(dtype)
        if dtype == np.float32:
            self.dtype = np.float32
            self.dtype_complex = np.complex64
        elif dtype == np.float64:
            self.dtype = np.float64
            self.dtype_complex = np.complex128
        else:
            raise ValueError(f"Data type {dtype} not supported; use float32 or float64.")

        # Initialize and normalize nearfield amplitude.
        if amp is None or np.ndim(amp) == 0:  # Uniform amplitude by default (scalar).
            self.amp = self.dtype(1 / np.sqrt(np.prod(self.slm_shape)))
        else:  # Otherwise, initialize and normalize.
            amp = cp.array(
                amp, dtype=self.dtype, copy=(False if np.__version__[0] == "1" else None)
            )
            self.amp = amp * (1 / Hologram._norm(amp))

        # Check propagation_kernel.
        if propagation_kernel is None:
            self.propagation_kernel = None
        elif isinstance(propagation_kernel, REAL_TYPES):
            self.propagation_kernel = propagation_kernel  # Allow floats to be added to the phase.
        else:
            self.propagation_kernel = cp.array(
                propagation_kernel,
                dtype=self.dtype,
                copy=(False if np.__version__[0] == "1" else None),
            )
            if cp.shape(self.propagation_kernel) != self.slm_shape:
                raise ValueError("Expected the propagation kernel to be the same shape as the SLM.")

        # Initialize flags.
        self.flags = kwargs

        # Initialize target. reset() will handle weights.
        self._set_target(target, reset_weights=False)

        # Initialize nearfield phase.
        self.phase = None
        self.reset_phase(phase)

        # Initialize everything else inside reset.
        self.reset(reset_phase=False, reset_flags=False)

        self.name = name if name is not None else self.__class__.__name__
        _Loggable.__init__(self)

    # Initialization helper functions.
    def reset(self, reset_phase=True, reset_flags=False, reset_weights=True):
        r"""
        Resets the hologram to an initial state. Does not restore the preconditioned ``phase``
        that may have been passed to the constructor (as this information is lost upon
        optimization). Instead, phase is randomized if ``reset_phase=True``.
        Also uses the current ``target`` rather than the ``target`` that may have been
        passed to the constructor (e.g. includes current
        :meth:`~slmsuite.holography.algorithms.SpotHologram.refine_offset()` changes, etc).

        Parameters
        ----------
        reset_phase : bool
            Whether to additionally call :meth:`reset_phase()`.
        reset_flags : bool
            Whether to erase the information (including passed ``kwargs``) stored in :attr:`flags`.
        reset_weights : bool
            Whether to additionally call :meth:`reset_weights()`. Pass ``False`` when the
            caller has already re-derived the weights from the current ``target``.
        """
        # Reset phase to random if needed.
        if self.phase is None or reset_phase:
            self.reset_phase()

        # Reset weights.
        if reset_weights:
            self.reset_weights()

        # Reset vars.
        self.iter = 0
        self.stats = {"method": [], "flags": {}, "stats": {}}
        if reset_flags:
            self.flags = {"method": ""}

        # Follow the pixel of the SLM, unless one was assigned.
        if self._pixel_slm is not None:
            self._set_pixel(self._pixel_slm)

        # Reset farfield storage.
        self.amp_ff = None
        self.phase_ff = None

        # Reset complex looping variables. Reuse the existing buffers when able.
        # (Note: reset() also runs from __init__, before these first exist.)
        self.nearfield = Hologram._fill_zeros(
            getattr(self, "nearfield", None),
            self.phase.shape[:-2] + tuple(self.shape),
            self.dtype_complex,
        )
        if self.target is not None:
            self.farfield = Hologram._fill_zeros(
                getattr(self, "farfield", None), self.target.shape, self.dtype_complex
            )

    @staticmethod
    def _fill_zeros(array, shape, dtype):
        """Zeros ``array`` if it already has ``shape`` and ``dtype``.
        Otherwise, allocate a new one.
        """
        if array is not None and tuple(array.shape) == tuple(shape) and array.dtype == dtype:
            array.fill(0)
            return array

        return cp.zeros(shape, dtype=dtype)

    def _get_target_moments_knm_norm(self):
        """
        Get the first and second order moments of the target in normalized knm space
        (knm integers divided by shape).
        """
        # Grab the target. analysis is host-only here.
        target = as_numpy(self.target)

        # Figure out the size of the target in knm space
        center_knm = analysis.image_positions(
            target, nansum=True
        )  # Note this is centered knm space.

        # FUTURE: handle shear.
        std_knm = np.sqrt(analysis.image_variances(target, centers=center_knm, nansum=True)[:2, 0])

        # Normalized knm divides by the shape. This is such that these values can be
        # compared even for holograms of different shape.
        shape = np.flip(self.shape).astype(float)

        return np.squeeze(center_knm) / shape, np.squeeze(std_knm) / shape

    def _get_quadratic_initial_phase(self, scaling=1):
        """
        Analytically guesses a phase pattern (lens, blaze) that will overlap with the target.
        """
        slm_shape = np.flip(self.slm_shape).astype(float)
        if np.ndim(self.amp) == 0:  # A scalar amp fills the SLM uniformly.
            std_amp = slm_shape / np.sqrt(12)
        else:
            std_amp = np.sqrt(analysis.image_variances(as_numpy(self.amp))[:2, 0])
        std_amp /= slm_shape

        center_knm_norm, std_knm_norm = self._get_target_moments_knm_norm()

        grid = analysis._generate_grid(self.slm_shape[1], self.slm_shape[0], centered=True)
        grid = [grid[0].astype(self.dtype), grid[1].astype(self.dtype)]
        grid[0] /= self.slm_shape[1]
        grid[1] /= self.slm_shape[0]

        # Figure out what lens and blaze we should apply to initialize to cover
        # the target, based upon the moments we calculated.
        return cp.array(
            tphase.blaze(grid, slm_shape * center_knm_norm)
            + tphase.lens(grid, np.reciprocal(scaling * slm_shape * std_knm_norm / std_amp)),
            dtype=self.dtype,
            copy=(False if np.__version__[0] == "1" else None),
        )

    def _get_transport_initial_phase(self):
        """
        Analytically guesses a phase pattern that maps the source onto the target by ray
        transport along each axis: the cumulative power of the source along x (y) is
        deflected to where the target holds the same cumulative power.
        """
        if self.target is None or np.ndim(self.target) != 2:
            raise NotImplementedError("transport_phase needs a 2D target.")
        target = np.square(np.nan_to_num(as_numpy(self.target)))
        if not np.any(target):
            raise ValueError("transport_phase needs a target with power.")

        if np.ndim(self.amp) == 0:
            power = np.ones(self.slm_shape)
        else:
            power = np.square(as_numpy(self.amp))

        phase = []
        for axis in (0, 1):
            # Cumulative power at the center of each pixel.
            source = np.sum(power, axis=axis)
            source = (np.cumsum(source) - source / 2) / np.sum(source)
            goal = np.sum(target, axis=axis)
            goal = (np.cumsum(goal) - goal / 2) / np.sum(goal)

            # Deflection of each SLM pixel, in cycles per pixel, integrated to a phase.
            n = goal.size
            deflection = np.interp(source, goal, (np.arange(n) - n / 2) / n)
            phase.append(2 * np.pi * np.cumsum(deflection))

        return cp.array(phase[0][np.newaxis, :] + phase[1][:, np.newaxis], dtype=self.dtype)

    def _get_random_phase(self):
        if cp == np:  # numpy does not support `dtype=`
            return np.random.uniform(-np.pi, np.pi, self.phase.shape).astype(self.dtype)
        else:
            return cp.random.uniform(-np.pi, np.pi, self.phase.shape, dtype=self.dtype)

    def reset_phase(
        self, custom_phase=None, random_phase=None, quadratic_phase=None, transport_phase=None
    ):
        r"""
        Resets the hologram
        to a provided phase,
        to a random state,
        or to a `quadratic phase <https://doi.org/10.1364/OE.16.002176>`_
        which overlaps with the target pattern.

        Parameters
        ----------
        custom_phase : array_like OR None
            Custom nearfield initial phase. If not ``None``, then all other parameters
            are ignored. See :attr:`phase`. Of shape :attr:`slm_shape`.
        random_phase : float OR None
            Sets the phase to uniformly random phase, scaled to :math:`2\pi`.
            Setting ``random_phase`` to a fraction of 1 likewise scales the randomness.
            If ``None``, looks for ``"random_phase"`` in :attr:`flags` and defaults to
            ``True`` (full :math:`2\pi`) if ``quadratic_phase`` and ``transport_phase``
            are ``False``. This adds with those parameters.
        quadratic_phase : bool OR float OR None
            We can also precondition the phase analytically (with a lens and blaze)
            to roughly the size of the target hologram, according to the first and
            second order :meth:`~slmsuite.holography.analysis.image_moment()`.
            This quadratic preconditioning is
            `thought to help reduce the formation of optical vortices or speckle
            <https://doi.org/10.1364/OE.16.002176>`_
            compared to random initialization, as the analytic distribution
            is smooth in phase.
            If ``None``, looks for ``"quadratic_phase"`` in :attr:`flags`.
            If a ``float`` is provided, the size of the beam in the
            farfield is scaled accordingly.
            This feature is ignored if ``custom_phase`` is not ``None``.
        transport_phase : bool OR None
            Preconditions the phase to redistribute the source power into the target by
            ray transport, separately along each axis: a smooth phase that lands the
            power where the target wants it, where ``quadratic_phase`` only matches
            the target's position and size. Suited to targets of one connected
            region, such as flat-top beams.
            If ``None``, looks for ``"transport_phase"`` in :attr:`flags`.
            Cannot be combined with ``quadratic_phase``.
            This feature is ignored if ``custom_phase`` is not ``None``.
        """
        if self.phase is None:
            self.phase = cp.zeros(self.slm_shape, dtype=self.dtype)

        if custom_phase is not None:
            custom_phase = cp.array(
                custom_phase, dtype=self.dtype, copy=(False if np.__version__[0] == "1" else None)
            )

            if custom_phase.shape != self.phase.shape:
                raise ValueError(
                    f"Reset phase of shape {custom_phase.shape} is not of shape {self.phase.shape}"
                )

            cp.copyto(self.phase, custom_phase)
        else:
            # An argument takes precedence over the flag of the other preconditioner.
            if quadratic_phase and transport_phase is None:
                transport_phase = False
            if transport_phase and quadratic_phase is None:
                quadratic_phase = False

            # Parse quadratic_phase
            if quadratic_phase is None:
                if "quadratic_phase" in self.flags:
                    quadratic_phase = self.flags["quadratic_phase"]
                else:
                    quadratic_phase = False

            # Parse transport_phase
            if transport_phase is None:
                transport_phase = self.flags.get("transport_phase", False)
            if transport_phase and quadratic_phase:
                raise ValueError("Use one of transport_phase and quadratic_phase, not both.")

            # Parse random_phase
            if random_phase is None:
                if "random_phase" in self.flags:
                    random_phase = self.flags["random_phase"]
                else:
                    random_phase = not (bool(quadratic_phase) or bool(transport_phase))

            self.phase.fill(0)

            # Reset phase to random if no custom_phase is given.
            if quadratic_phase:  # Analytic
                self.phase += self._get_quadratic_initial_phase(quadratic_phase)
            if transport_phase:  # Analytic
                self.phase += self._get_transport_initial_phase()
            if random_phase:  # Random
                self.phase += random_phase * self._get_random_phase()

    def reset_weights(self):
        """
        Resets the hologram weights to the :attr:`target` defaults.
        """
        # Copy from the target.
        self.weights = self.target.copy()

        if hasattr(self, "zero_weights"):
            self.zero_weights *= 0

        # Account for MRAF by setting any noise region to zero by default.
        # (Use copyto instead of nan_to_num to avoid unnecessary host-device synchronization.)
        cp.copyto(self.weights, 0, where=cp.isnan(self.weights))

    @staticmethod
    def get_padded_shape(
        slm_shape,
        padding_order=1,
        square_padding=True,
        precision=np.inf,
        precision_basis="kxy",
    ):
        """
        Helper function to calculate the shape of the computational space.
        For a given base ``slm_shape``, pads to the user's requirements.
        If the user chooses multiple requirements, the largest
        dimensions for the shape are selected.
        By default, pads to the smallest square power of two that
        encapsulates the original ``slm_shape``.

        See Also
        --------
        :class:`Hologram` for more information about the importance of padding.

        Note
        ~~~~
        Under development: a parameter to pad based on available memory
        (see :meth:`_calculate_memory_constrained_shape()`).

        Parameters
        ----------
        slm_shape : (int, int) OR :class:`~slmsuite.hardware.cameraslms.FourierSLM` OR :class:`~slmsuite.hardware.slms.slm.SLM`
            The original shape of the SLM in :mod:`numpy` ``(h, w)`` form. The user can pass a
            :class:`~slmsuite.hardware.cameraslms.FourierSLM` or
            :class:`~slmsuite.hardware.slms.slm.SLM` instead,
            and should pass this when using the ``precision`` parameter.
        padding_order : int
            Scales to the ``padding_order`` th larger power of 2.
            A ``padding_order`` of zero does nothing. For instance, with
            ``square_padding=False``, an SLM with shape ``(720, 1280)`` would yield
            ``(720, 1280)`` for ``padding_order=0``,
            ``(1024, 2048)`` for ``padding_order=1``, and
            ``(2048, 4096)`` for ``padding_order=2``.
        square_padding : bool
            If ``True``, sets the smaller shape dimension to that of the larger, yielding a square.
        precision : float
            Returns the shape that produces a computational k-space with resolution smaller
            than ``precision``. The default, infinity, requests a padded shape larger
            than zero, so ``padding_order`` will dominate.
        precision_basis : str
            Basis for the precision. Can be ``"ij"`` (camera) or ``"kxy"`` (normalized blaze).

        Returns
        -------
        (int, int)
            Shape of the computational space which satisfies the above requirements.
        """
        cameraslm = None
        # If slm_shape is actually a FourierSLM.
        if hasattr(slm_shape, "slm") and hasattr(slm_shape, "cam"):
            cameraslm = slm_shape
            slm_shape = cameraslm.slm.shape

        # If slm_shape is actually a SLM.
        elif hasattr(slm_shape, "shape"):

            def cameraslm():
                return 0  # Make a fake cameraslm

            cameraslm.slm = slm_shape  # At this point, slm_shape is the SLM.
            slm_shape = cameraslm.slm.shape  # And make the shape variable actually the shape.

            if precision_basis == "ij":
                raise ValueError(
                    "Must pass a CameraSLM object under slm_shape to use the 'ij' precision_basis!"
                )

        # Handle precision.
        if np.isfinite(precision) and cameraslm is not None:
            if precision <= 0:
                raise ValueError("Precision passed to get_padded_shape() must be positive.")
            # One knm pixel along each SLM axis spans 1 / (pitch * N) in kxy.
            if precision_basis == "ij":
                step = np.max(np.abs(cameraslm.fourier_affine.M), axis=0)
            elif precision_basis == "kxy":
                step = 1
            pixels = np.flip(step / (cameraslm.slm.pitch * precision))

            # Raise to the nearest greater power of 2.
            precision_shape = tuple(np.power(2, np.ceil(np.log2(pixels))).astype(int))
        elif np.isfinite(precision):
            raise ValueError(
                "Must pass a CameraSLM object under slm_shape "
                "to implement get_padded_shape() precision calculations!"
            )
        else:
            precision_shape = slm_shape

        # Handle padding_order.
        if padding_order > 0:
            padding_shape = np.power(2, np.ceil(np.log2(slm_shape)) + padding_order - 1).astype(int)
        else:
            padding_shape = slm_shape

        # Take the largest and square if desired.
        shape = tuple(np.amax(np.vstack((precision_shape, padding_shape)), axis=0))

        if square_padding:
            largest = np.amax(shape)
            shape = (largest, largest)

        return shape

    def _calculate_memory_constrained_shape(self, device=0, dtype=None):
        if dtype is None:
            dtype = self.dtype

        memory = Hologram.get_mempool_limit(device=device)

        num_values = memory / dtype(0).nbytes

        # (4 real arrays, 2 complex arrays for DFT holograms)
        num_values_per_array = num_values / 8

        return np.sqrt(num_values_per_array)

    # User interactions: Changing the target and recovering the nearfield phase and complex farfield.
    def _set_target(self, new_target, reset_weights=False):
        """
        Change the target to something new. This method handles cleaning and normalization.

        This method is shelled by :meth:`set_target()` such that it is still accessible
        in the case that a subclass overwrites :meth:`set_target()`.

        Tip
        ~~~
        Use :meth:`.plot_farfield()` on :attr:`target` for visualization.

        Parameters
        ----------
        new_target : array_like OR None
            If ``None``, sets the target to zero. The ``None`` case is used internally
            by :class:`SpotHologram`.
        reset_weights : bool
            Whether to overwrite ``weights`` with ``target``.
        """
        if new_target is None:
            self.target = cp.zeros(shape=self.shape, dtype=self.dtype)
        else:
            self.target = cp.array(new_target, dtype=self.dtype, copy=True)
            cp.abs(self.target, out=self.target)
            norm = float(Hologram._norm(self.target))
            if norm > 0:
                self.target *= 1 / norm

        if reset_weights:
            self.reset_weights()

    def set_target(self, new_target, reset_weights=False):
        """
        Change the target to something new. This method handles cleaning and normalization.

        Parameters
        ----------
        new_target : array_like OR None
            New :attr:`target` to optimize towards. Should be of shape :attr:`shape`.
            If ``None``, :attr:`target` is zeroed (used internally, but probably should not
            be used by a user).
        reset_weights : bool
            Whether to update the :attr:`weights` to this new :attr:`target`.
        """
        self._set_target(new_target=new_target, reset_weights=reset_weights)

    def get_phase(self, include_propagation=False):
        r"""
        Collects the current nearfield phase from the GPU with :meth:`cupy.ndarray.get()`.
        Also offsets by :math:`\pi`, which shifts the :math:`[-\pi, \pi]` range of
        :meth:`numpy.arctan2()` to :math:`[0, 2\pi]` for faster writing to the SLM
        (see :meth:`~slmsuite.hardware.slms.slm.SLM.set_phase()`). The result is not
        wrapped, so a phase from CG, a quadratic initialization, or an included
        :attr:`propagation_kernel` can fall outside this range.

        Parameters
        ----------
        include_propagation : bool
            Whether to include the :attr:`propagation_kernel`, if available.

        Returns
        -------
        numpy.ndarray
            Current nearfield phase of the optimization.
        """
        if include_propagation and self.propagation_kernel is not None:
            if cp != np:
                return (self.phase + self.propagation_kernel).get() + np.pi
            else:
                return self.phase + self.propagation_kernel + np.pi
        else:
            if cp != np:
                return self.phase.get() + np.pi
            else:
                return self.phase + np.pi

    def get_amp(self):
        """
        Collects the current nearfield amplitude regardless of np/cp configuration.

        Returns
        -------
        numpy.ndarray
            Nearfield amplitude.
        """
        if cp.isscalar(self.amp):
            return self.amp
        elif cp != np:
            return self.amp.get()
        else:
            return self.amp

    def set_weights(self, new_weights):
        r"""
        Sets the weights to a new value. Handles moving data onto the GPU if applicable.
        """
        if new_weights.shape != self.target.shape:
            raise ValueError(
                f"New weights {new_weights.shape} do not match target shape {self.target.shape}"
            )

        self.weights = cp.array(new_weights, dtype=self.dtype, copy=True)

    def get_weights(self):
        r"""
        Returns the current weights. Collects the current weights from the GPU if applicable.
        """
        return as_numpy(self.weights)

    def get_farfield(self, shape=None, propagation_kernel=None, affine=None, get=True):
        r"""
        Collects the current complex DFT farfield, potentially with transformations.
        This includes collecting the data from the GPU with :meth:`cupy.ndarray.get()`.

        Parameters
        ----------
        shape : (int, int)
            Shape of the DFT.
            Useful to change the resolution of the farfield.
            If ``None``, defaults to :attr:`shape`, and falls back to :attr:`slm_shape`.
        propagation_kernel : array_like
            Used to check the result of the hologram at different depths.
            See :attr:`propagation_kernel`. If ``None``, defaults to
            :attr:`propagation_kernel` if one is present. Otherwise, no kernel is
            applied. Zeroing can force no kernel to be applied and yield the raw DFT.
        affine : dict
            Affine transformation to apply to farfield data (in the form of a dictionary
            with keys ``"M"`` and ``"b"``).
            If ``None``, no transformation is applied.
        get : bool
            Whether or not to convert the cupy array to a numpy array if cupy is used.
            This is ignored if numpy is used.

        Returns
        -------
        numpy.ndarray
            Current farfield expected from the current :attr:`phase`.
        """
        # Parse shape.
        if shape is None:
            shape = self.shape
        if len(shape) == 1:
            shape = self.slm_shape

        # Parse propagation_kernel
        if propagation_kernel is None:
            propagation_kernel = self.propagation_kernel
        if propagation_kernel is None:
            propagation_kernel = 0
        if not np.isscalar(propagation_kernel):
            propagation_kernel = cp.array(
                propagation_kernel, copy=(False if np.__version__[0] == "1" else None)
            )

        # This doesn't use self.nearfield, self.farfield because we might be using different shape.
        nearfield = toolbox.pad(self.amp * cp.exp(1j * (self.phase + propagation_kernel)), shape)
        farfield = cp.fft.fftshift(cp.fft.fft2(cp.fft.fftshift(nearfield), norm="ortho"))

        # Only populate amp and phase if
        if self.amp_ff is not None and shape == self.amp_ff.shape:
            self.amp_ff = cp.abs(farfield, out=self.amp_ff)
            self.phase_ff = cp.arctan2(farfield.imag, farfield.real, out=self.phase_ff)

        # Transform as desired. Note that this will likely break normalization.
        if cp != np:
            if affine is not None:
                cp_affine_transform(
                    input=farfield,
                    matrix=affine["M"],
                    offset=affine["b"],
                    output_shape=shape,
                    order=3,
                    output=farfield,
                    mode="constant",
                    cval=0,
                )
            return farfield.get() if get else farfield
        else:
            if affine is not None:
                sp_affine_transform(
                    input=farfield,
                    matrix=affine["M"],
                    offset=affine["b"],
                    output_shape=shape,
                    order=3,
                    output=farfield,
                    mode="constant",
                    cval=0,
                )
            return farfield

    # Propagation: nearfield-farfield helper functions.
    def _populate_results(self):
        """Populates :attr:`farfield`, :attr:`amp_ff` and :attr:`phase_ff` from :attr:`amp` and :attr:`phase`."""
        self._nearfield2farfield()

        # _nearfield2farfield already populates amp_ff except for
        # MultiplaneHologram, which only calculates the children's amp_ff.
        if self.amp_ff is None:
            self.amp_ff = cp.abs(self.farfield, out=self.amp_ff)
        self.phase_ff = cp.arctan2(self.farfield.imag, self.farfield.real, out=self.phase_ff)

    def remove_vortices(self, plot=False):
        """
        Removes the computed phase vortices in the farfield where the target amplitude is positive.

        Useful for smoothing out the pattern and reducing speckle.
        The user can call this method by passing a ``callback=`` function containing it.
        For instance:

        .. code-block:: python

            # Define a function to use a callback.
            def remove_vortices_callback(holo):
                if holo.iter % 10 == 9:     # Only remove vortices every 10 iterations.
                    holo.remove_vortices() # This method is slightly expensive, so calling every loop should be avoided.

            # The function will be called during the loop.
            hologram.optimize(method="WGS-Kim", ..., callback=remove_vortices_callback)

        Important
        ~~~~~~~~~
        Each iteration recomputes :attr:`phase_ff` from the farfield, so the removal only
        persists where the phase is held fixed, as in ``"WGS-Kim"``.

        Parameters
        ----------
        plot : int OR bool
            Enables debug plots at ``1`` and above.
        """
        if self.phase_ff is not None:
            if plot >= 1:
                limits = self.plot_farfield(self.target)
                self.plot_farfield(self.phase_ff, title="phase original", limits=limits)
                self.plot_farfield(
                    analysis.image_vortices(self.phase_ff), title="vortices coords", limits=limits
                )
                self.plot_farfield(
                    (self.target > 0).astype(float), title="target_mask", limits=limits
                )
                self.plot_farfield(
                    (self.target > 0).astype(float) + analysis.image_vortices(self.phase_ff),
                    title="vortices coords + target_mask",
                    limits=limits,
                )
                self.plot_farfield(
                    analysis.image_remove_vortices(self.phase_ff, self.target > 0, True),
                    title="phase vortices",
                    limits=limits,
                )

            analysis.image_remove_vortices(self.phase_ff, self.target > 0)

            if plot >= 1:
                self.plot_farfield(self.phase_ff, title="phase removal after", limits=limits)

    @property
    def _unpad_slice(self):
        """
        Cached ``(i0, i1, i2, i3)`` slicing the computational :attr:`shape`
        down to :attr:`slm_shape`. Keyed on the shapes themselves rather than
        computed once at construction, because subclasses may adjust them
        afterwards (e.g., :class:`CompressedSpotHologram` does).
        """
        key = (tuple(self.shape), tuple(self.slm_shape))
        if getattr(self, "_unpad_slice_key", None) != key:
            self._unpad_slice_key = key
            self._unpad_slice_value = toolbox.unpad(self.shape, self.slm_shape)
        return self._unpad_slice_value

    def _build_nearfield(self, phase_torch=None):
        """Populate nearfield with data from amp and phase."""
        (i0, i1, i2, i3) = self._unpad_slice
        self.nearfield.fill(0)

        if self._realized_field is not None:
            # The field which the SLM realizes for the phase, quantization included.
            if phase_torch is not None:
                raise NotImplementedError(
                    "Gradient methods cannot optimize through the levels of this SLM."
                )
            field = cp.asarray(self._realized_field(self.phase), dtype=self.dtype_complex)
            if self.propagation_kernel is not None:
                field *= cp.exp(1j * self.propagation_kernel)
            self.nearfield[i0:i1, i2:i3] = self.amp * field

            return self.nearfield
        elif phase_torch is None:
            if self.propagation_kernel is None:
                self.nearfield[i0:i1, i2:i3] = self.amp * cp.exp(1j * self.phase)
            else:
                self.nearfield[i0:i1, i2:i3] = self.amp * cp.exp(
                    1j * (self.phase + self.propagation_kernel)
                )

            return self.nearfield
        else:
            nearfield_torch = self._get_torch_tensor_from_cupy(self.nearfield)
            amp_torch = self._get_torch_tensor_from_cupy(self.amp)
            prop_torch = self._get_torch_tensor_from_cupy(self.propagation_kernel)

            if prop_torch is None:
                nearfield_torch[i0:i1, i2:i3] = amp_torch * torch.exp(1j * phase_torch)
            else:
                nearfield_torch[i0:i1, i2:i3] = amp_torch * torch.exp(
                    1j * (phase_torch + prop_torch)
                )

            return nearfield_torch

    def _nearfield_extract(self):
        """Populate phase with data from nearfield."""
        (i0, i1, i2, i3) = self._unpad_slice

        self.phase = cp.arctan2(
            self.nearfield.imag[..., i0:i1, i2:i3],
            self.nearfield.real[..., i0:i1, i2:i3],
            out=self.phase,
        )
        if self.propagation_kernel is not None:
            self.phase -= self.propagation_kernel

    def _nearfield2farfield(self, phase_torch=None):
        """
        Maps the nearfield to the farfield by a discrete Fourier transform.
        This should populate :attr:`farfield` and, from it, :attr:`amp_ff`;
        :meth:`_populate_results` relies on the latter to avoid recomputing it.
        This function is overloaded by subclasses.
        """
        # This may return a torch nearfield if we are in torch mode.
        nearfield = self._build_nearfield(phase_torch)

        if phase_torch is None:
            self.farfield = cp.fft.fftshift(cp.fft.fft2(cp.fft.fftshift(nearfield), norm="ortho"))
            self.amp_ff = cp.abs(self.farfield, out=self.amp_ff)
        else:
            farfield_torch = torch.fft.fftshift(
                torch.fft.fft2(torch.fft.fftshift(nearfield), norm="ortho")
            )
            self.farfield = cp.asarray(farfield_torch.detach())
            self.amp_ff = cp.abs(self.farfield, out=self.amp_ff)

            return farfield_torch

    def _farfield2nearfield(self, extract=True):
        """
        Maps the farfield to the nearfield by a discrete Fourier transform.
        This should populate :attr:`nearfield`.
        This function is overloaded by subclasses.

        Parameters
        ----------
        extract : bool
            Whether to extract data into the :attr:`phase` variable. This is not used
            for :class:`MultiplaneHologram`.
        """
        self.nearfield = cp.fft.ifftshift(
            cp.fft.ifft2(cp.fft.ifftshift(self.farfield), norm="ortho")
        )

        if extract:
            self._nearfield_extract()

    # Core optimization function.
    def optimize(
        self,
        method="GS",
        maxiter=20,
        verbose=True,
        callback=None,
        feedback=None,
        stat_groups=None,
        **kwargs,
    ):
        r"""
        Optimizes to solve the "phase problem": approximating the nearfield phase that
        transforms a known nearfield source amplitude to a desired farfield
        target amplitude.

        Supported optimization methods include:

        -   Gerchberg-Saxton (GS) phase retrieval.

            - ``'GS'``

              `An iterative algorithm for phase retrieval
              <http://www.u.arizona.edu/~ppoon/GerchbergandSaxton1972.pdf>`_,
              accomplished by moving back and forth between the imaging and Fourier domains,
              with amplitude corrections applied to each.
              This is usually implemented using fast discrete Fourier transforms,
              potentially GPU-accelerated.

        -   Weighted Gerchberg-Saxton (WGS) phase retrieval algorithms of various flavors.
            Improves the uniformity of GS-computed focus arrays using weighting methods and
            techniques from literature. The ``method`` keywords are:

            - ``'WGS-Leonardo'``

              `The original WGS algorithm <https://doi.org/10.1364/OE.15.001913>`_.
              Weights the target amplitudes by the ratio of mean amplitude to computed
              amplitude, which amplifies weak spots while attenuating strong spots. Uses
              the following weighting function:

              .. math:: \mathcal{W} = \mathcal{W}\left(\frac{\mathcal{T}}{\mathcal{F}}\right)^p

              where :math:`\mathcal{W}`, :math:`\mathcal{T}`, and :math:`\mathcal{F}`
              are the weight amplitudes,
              target (goal) amplitudes, and
              feedback (measured) amplitudes,
              and :math:`p` is the power passed as ``"feedback_exponent"`` in
              :attr:`~slmsuite.holography.algorithms.Hologram.flags` (see ``kwargs``).
              The power :math:`p` defaults to .8 if not passed. In general, smaller
              :math:`p` will lead to slower yet more stable optimization.

            - ``'WGS-Kim'``

              `Improves the convergence <https://doi.org/10.1364/OL.44.003178>`_
              of ``WGS-Leonardo`` by fixing the farfield phase
              strictly after a desired number of net iterations
              specified by ``"fix_phase_iteration"``
              or after exceeding a desired efficiency
              (fraction of farfield energy at the desired points)
              specified by ``"fix_phase_efficiency"``

            - ``'WGS-Nogrette'``

              Weights target intensities by `a tunable gain factor <https://doi.org/10.1103/PhysRevX.4.021034>`_.

              .. math:: \mathcal{W} = \mathcal{W}\Big/\left(1 - f\left(1 - \frac{\mathcal{F}/\mathcal{T}}{\langle\mathcal{F}/\mathcal{T}\rangle}\right)\right)

              where :math:`\langle\cdot\rangle` is the mean and
              :math:`f` is the gain factor passed as ``"feedback_factor"`` in
              :attr:`~slmsuite.holography.algorithms.Hologram.flags` (see ``kwargs``).
              The factor :math:`f` defaults to .1 if not passed.

              Note that while Nogrette et al. compare powers, this implementation
              compares amplitudes for speed. These are identical to first order.

            - ``'WGS-Wu'``

              Weights using an `exponential <https://doi.org/10.1364/OE.413723>`_
              function, which is less sensitive to near-zero values of
              :math:`\mathcal{F}` or :math:`\mathcal{T}`.

              .. math:: \mathcal{W} = \mathcal{W}\exp\left( p (\mathcal{T} - \mathcal{F}) \right)

              The speed of correction is controlled by :math:`p`,
              the power passed as ``"feedback_exponent"``.

            - ``'WGS-tanh'``

              Weights by hyperbolic tangent, commonly used as an
              `activation function
              <https://en.wikipedia.org/wiki/Activation_function#Table_of_activation_functions>`_
              in machine learning.

              .. math:: \mathcal{W} = \mathcal{W}\left[1 + f\text{tanh}\left( p (\mathcal{T} - \mathcal{F}) \right) \right]

              This weighting limits each update to a relative change of :math:`\pm f`,
              passed as ``"feedback_factor"``, which is useful to prevent large changes.
              The speed of correction is controlled by :math:`p`,
              the power passed as ``"feedback_exponent"``.

        -   Conjugate Gradient (CG) phase retrieval.

            - ``'CG'``

              **(This feature is experimental.)**

              Some holography---especially that with more complicated holographic
              objectives---can be better treated with gradient-based methods.
              In these cases, the phase is guided to an optimized state by following the
              `back-propagated <https://pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html>`_
              gradients (with respect to phase) of given objective ``loss`` which is
              passed as one of the :attr:`flags` to :meth:`.optimize()`.
              Weighting different components of the objective leads to tradeoffs between
              those components: for instance a tradeoff between power guided into a given
              pattern and the uniformity of the realized pattern.
              :mod:`slmsuite` uses :mod:`torch` as a backend for gradient computation.
              Notably, memory is still owned and initialized by :mod:`cupy`, but
              gradients can be calculated by using :mod:`torch`-:mod:`cupy`
              `interoperability <https://docs.cupy.dev/en/stable/user_guide/interoperability.html#pytorch>`_.

              The objective ``loss`` is expected to be a :class:`torch.nn.Module`
              and defaults to :class:`~slmsuite.holography.algorithms.ComplexMSELoss`,
              a complex variant of ``torch.nn.MSELoss()`` that skips
              undefined (``nan``) target pixels, such as an MRAF noise region, but
              normalizes the farfield over the whole plane. Its ``efficiency`` leaves
              part of the power to the undefined pixels, and its ``phase`` also
              constrains the farfield phase, for instance to make a flat-top beam
              with a flat or a defocused wavefront:

              .. code-block:: python

                hologram.reset_phase(quadratic_phase=True)
                hologram.optimize("CG", loss=ComplexMSELoss(efficiency=None, phase=0))

              ``loss`` is called in the style of :mod:`torch`, using (as arguments)
              the computed ``farfield`` (with gradient tree intact) and
              the ``target`` values for the farfield. Internally, this looks like:

              .. code-block:: python

                result = loss(  # The user provides this nn.Module to .optimize()
                    farfield,  # The farfield (with gradients), calculated from `phase` by slmsuite
                    target,  # The target, initialized by the user and processed by slmsuite
                )
                result.backward()  # Gradients are back-propagated to the input `phase`.

              For :class:`~slmsuite.holography.algorithms.FeedbackHologram` and
              subclasses, the gradients are computed computationally, but the
              computational values are then replaced with the experimental results.
              This allows optimization of the experimental results using the
              computational gradients (correct to first order) as a guide.
              Pixels the camera does not see are passed as undefined target pixels, so a
              ``null_region`` there is not enforced, and a target pixel the camera reads
              as zero passes no gradient: start from a computational solution.
              Currently, feedback is *not supported* for spot arrays with
              ``"experimental_spot"`` or ``"computational_spot"`` feedback
              (WGS probably works better for such spot array objectives anyway).

              Creating a custom objective is as simple as making a custom
              :meth:`torch.nn.Module.forward()` method.
              These methods can be as simple as
              `a single expression <https://pytorch.org/docs/stable/generated/torch.nn.MSELoss.html>`_
              or as complicated as
              `a full neural network <https://pytorch.org/tutorials/beginner/introyt/modelsyt_tutorial.html>`_
              operating on the input parameters.
              However, remember to use :mod:`torch` methods because the arguments are
              of type :class:`torch.Tensor`.
              Here's an example of a custom :meth:`torch.nn.Module.forward()`
              which implements the `Huber loss <https://en.wikipedia.org/wiki/Huber_loss>`_:

              .. code-block:: python

                # Define the loss as a class.
                class HuberLoss(nn.Module):
                    def __init__(self, delta=1.0):
                        super(HuberLoss, self).__init__()
                        self.delta = delta

                    def forward(self, farfield, target):
                        residual = torch.abs(farfield - target)
                        quadratic = torch.clamp(residual, max=self.delta)
                        linear = residual - quadratic
                        loss = 0.5 * quadratic**2 + self.delta * linear

                        return torch.mean(loss)


                # Initialize the class. Remember that we can pass arguments (delta) here.
                loss = HuberLoss(delta=2.0)

                # Pass the loss to the hologram by one of two methods:
                hologram.optimize(..., loss=loss)  # 1. Pass as **kwarg.
                hologram.flags["loss"] = loss  # 2. Set directly.

              An SLM with few or unevenly spaced phase levels, such as a
              :class:`~slmsuite.hardware.slms.texasinstruments.PLM`, can be optimized on the
              phases it realizes by passing ``phase_levels``. ``True`` reads them from the
              SLM of the hologram's ``cameraslm``, along with the source phase correction
              the SLM adds before it rounds; an array gives the displayed phases in radians
              directly. The loss is then evaluated on a blend of the level phasors nearest
              each pixel's displayed phase. The blend hardens to the nearest level over the
              run, following ``temperature_range`` (start and end, in units of one minus the
              cosine of the mean level spacing), and :attr:`phase` is returned such that
              every pixel displays one level. Start from a continuous solution. The blend
              holds one value per pixel and level, so an SLM with hundreds of levels is
              costly. Like ``loss``, ``phase_levels`` persists between calls until
              ``phase_levels=None`` is passed, and methods other than ``"CG"`` ignore it.

              .. code-block:: python

                hologram.optimize("CG", phase_levels=True)

              MRAF (next section), if desired, needs to be handled by the ``loss`` function.
              MRAF information is encoded in the ``target``, with the noise region being ``nan``.

        -   The option for `Mixed Region Amplitude Freedom (MRAF)
            <https://doi.org/10.1007/s10043-018-0456-x>`_ feedback. In standard
            iterative algorithms, the entire Fourier-domain unpatterned field is replaced with zeros.
            This is disadvantageous because a desired farfield pattern might not be especially
            compatible with a given nearfield amplitude, or otherwise. MRAF enables
            "noise regions" where some fraction of the given farfield is **not** replaced
            with zeros and instead is allowed to vary. In practice, MRAF is
            enabled by setting parts of the :attr:`target` to ``nan``; these regions act
            as the noise regions. The ``"mraf_factor"`` flag in
            :attr:`~slmsuite.holography.algorithms.Hologram.flags`
            allows the user to partially attenuate the noise regions.
            A factor of 0 fully attenuates the noise region (normal WGS behavior).
            A factor of 1 does not attenuate the noise region at all (the default).
            Middle ground is recommended, but is application-dependent as a
            tradeoff between improving pattern fidelity and maintaining pattern efficiency.
            Setting the ``"mraf"`` flag to ``False`` disables MRAF even when the target
            contains ``nan``. With MRAF enabled, a nonzero ``"zero_factor"`` flag
            :math:`f_0` replaces the zeroing of zero-target pixels with an accumulated
            correction :math:`\mathcal{W}_0 \leftarrow \mathcal{W}_0 - f_0|E|E`, where
            :math:`E` is the complex farfield there (default 0, zeroing).

            As examples, consider two cases where MRAF can be useful:

            - **Sloping a top hat.** Suppose we want very flat amplitude on a beam.
              Requesting a sharp edge to this beam can lead to fringing effects at the
              boundary which mitigate flatness both inside and outside the beam.
              If instead a noise region is defined in a band surrounding the beam,
              the noise region will be filled with whatever slope best enables the
              desired flat beam.

            - **Mitigating diffractive orders.** Without MRAF, spot patterns with high
              crystallinity often have "ghost" diffractive orders which continue the
              pattern past the edges of requested spots. Even though these orders are attenuated
              during each phase retrieval iteration, they remain part of the best
              solution for the recovered phase. With MRAF, a noise region can help solve
              for retrieved phase which does not generate these undesired orders.

        Caution
        ~~~~~~~
        Requesting ``stat_groups`` will slow the speed of optimization due to the
        overhead of processing and saving statistics, especially in the case of
        GPU-accelerated optimization where significant time cost is incurred by
        moving these statistics to the CPU. This is especially apparent in the case
        of fully-computational holography, where this effect can slow what is otherwise
        a fully-GPU-contained loop by an order of magnitude.

        Tip
        ~~~
        This function uses a parameter naming convention borrowed from
        :meth:`scipy.optimize.minimize()` and other functions in
        :mod:`scipy.optimize`. The parameters ``method``, ``maxiter``, and ``callback``
        have the same functionality as the equivalently-named parameters in
        :meth:`scipy.optimize.minimize()`.

        Parameters
        ----------
        method : str
            Optimization method to use. See the list of optimization methods above.
        maxiter : int
            Number of iterations to optimize before terminating.
        verbose : bool OR int
            Whether to display :mod:`tqdm` progress bars.
            These bars are also not displayed for ``maxiter <= 1``.
        callback : callable OR None
            Same functionality as the equivalently-named parameter in
            :meth:`scipy.optimize.minimize()`. ``callback`` must accept a Hologram
            or Hologram subclass as the single argument. If ``callback`` returns
            ``True``, then the optimization exits. Ignored if ``None``.
            When applying ``"external_spot"`` feedback, this callback is the place to update
            the ``"external_spot_amp"`` attribute.
        feedback : str OR None
            Type of feedback to use during optimization, for instance when weighting in ``"WGS"``.
            For direct instances of :class:`Hologram`, this can only
            be ``"computational"`` feedback. Subclasses support more types of feedback.
            Supported feedback options include the following:

            - ``"computational"`` Uses the projected farfield pattern (transform of
              the complex nearfield) as feedback.
            - ``"experimental"`` Uses a camera contained in a passed ``cameraslm`` as feedback.
              Specific to subclasses of :class:`FeedbackHologram`.
            - ``"computational_spot"`` Takes the computational result (the projected
              farfield pattern) and integrates regions around the expected positions of
              spots in an optical focus array. More stable than ``"computational"`` for spots.
              Specific to subclasses of :class:`SpotHologram`.
            - ``"experimental_spot"`` Takes the experimental result (the image from a
              camera) and integrates regions around the expected positions of
              spots in an optical focus array. More stable than ``"experimental"`` for spots.
              Specific to subclasses of :class:`SpotHologram`.
            - ``"external_spot"`` Uses some external user-provided metric for spot
              feedback. See :attr:`SpotHologram.external_spot_amp <slmsuite.holography.algorithms.SpotHologram.external_spot_amp>`. Usually applied during ``callback``.
              Specific to subclasses of :class:`SpotHologram`.

        stat_groups : list of str OR None
            Strings representing types of feedback (data gathering) upon which
            statistics should be derived. These strings correspond to valid types of
            feedback (see above). For instance, if ``"experimental"`` is passed as a
            stat group, statistics on the pixels in the experimental feedback image will
            automatically be computed and stored for each iteration of optimization.
            However, this comes with overhead (see above warning).
        **kwargs : dict, optional
            Various weight keywords and values to pass depending on the weight method.
            These are passed into :attr:`flags`. See options documented in the constructor.
            Flags read by :meth:`reset_phase`, such as ``quadratic_phase``, are stored too,
            but have no effect until :meth:`reset_phase` is next called.
            The exception is ``name``, which labels the :mod:`tqdm` progress bar and is
            not stored.
        """
        if stat_groups is None:
            stat_groups = []
        # 1) Update flags based upon the arguments.
        name = kwargs.pop("name", None)
        self._update_flags(method, feedback, stat_groups, **kwargs)

        # 2) Prepare the iterations iterable.
        iterations = range(maxiter)

        # 2.1) Decide whether to use a tqdm progress bar. Don't use a bar for maxiter == 1.
        if verbose and maxiter > 1:
            iterations = tqdm(iterations, desc=name)

        # 3) Switch between optimization methods (currently only GS- or WGS-type is supported).
        self.logger.debug("Optimizing with '%s' for %d iteration(s).", method, maxiter)
        if "GS" in method:
            self.optimize_gs(iterations, callback)
        elif "CG" in method:
            self.optimize_cg(iterations, callback)
        else:
            raise ValueError(f"Unsupported optimization method '{method}'")

    # GS- or WGS-type optimization.
    def optimize_gs(self, iterations, callback):
        r"""
        GPU-accelerated Gerchberg-Saxton (GS) iterative phase retrieval.

        Solves the "phase problem": approximates the nearfield phase that
        transforms a known nearfield source amplitude to a desired farfield
        target amplitude.

        Caution
        ~~~~~~~
        This function should be called through :meth:`.optimize()` and not called
        directly. It is left as a public function exposed in documentation to clarify
        how the internals of :meth:`.optimize()` work.

        Parameters
        ----------
        iterations : iterable
            Number of loop iterations to run. Is an iterable to pass a :mod:`tqdm` iterable.
        callback : callable OR None
            See :meth:`.optimize()`.
        """
        # Precompute MRAF helper variables.
        # In particular, this stores the binary masks for the signal, noise, and null regions.
        mraf_variables = self._mraf_helper_routines()

        for _ in iterations:
            # (A) Project the phase on the SLM if it is expected by the feedback method and stat groups.
            # Also cleans per-loop variables such as self.img_ij
            self._update_slm(force=True, cleanup_images=True)

            # (B) Nearfield -> Farfield
            # This uses the self.phase and self.amplitude attributes to populate the self.farfield attribute.
            self._nearfield2farfield()

            # (C) Midloop Farfield Routines
            # (C.1) Run step function if present and check termination conditions.
            if callback is not None:
                ret = callback(self)
                if ret:
                    break

            # (C.2) Update statistics based on the current farfield and potentially
            # the current experimental results.
            self._update_stats(self.flags["stat_groups"])

            # (C.3) Evaluate method-specific routines, stats, etc. This includes camera feedback/etc.
            # If you want to add new functionality to GS, do so here to keep the main loop clean.
            self._gs_farfield_routines(mraf_variables)

            # (D) Farfield -> Nearfield
            # This populates the self.nearfield and self.phase attributes.
            self._farfield2nearfield()

            # Increment iteration.
            self.iter += 1

        # Update the final farfield using phase and amp.
        self._populate_results()

        # Project the phase on the SLM if it is expected by the feedback method and stat groups.
        self._update_slm(force=True)

    def _mraf_helper_routines(self):
        # MRAF helper variables
        if not self.flags.get("mraf", True):
            mraf_enabled = False
        elif np == cp:
            mraf_enabled = np.isnan(np.sum(self.target))
        else:
            mraf_enabled = np.isnan(cp.sum(self.target).get())

        if not mraf_enabled:
            return {
                "mraf_enabled": False,
                "where_working": None,
                "signal_region": None,
                "noise_region": None,
                "zero_region": None,
            }

        noise_region = cp.isnan(self.target)

        zero_region = cp.abs(self.target) == 0
        if self.flags.get("zero_factor", 0) != 0:
            Z = int(cp.sum(zero_region))
            # Reallocate on a resized zero region, else the buffer broadcast-fails.
            if not hasattr(self, "zero_weights") or self.zero_weights.shape[0] != Z:
                self.zero_weights = cp.zeros((Z,), dtype=self.dtype_complex)

        signal_region = cp.logical_not(cp.logical_or(noise_region, zero_region))
        mraf_factor = self.flags.get("mraf_factor", None)
        if mraf_factor is not None and mraf_factor < 0:
            raise ValueError(f"mraf_factor={mraf_factor} should not be negative.")

        # `where=` functionality is needed for MRAF, but this is a undocumented/new cupy feature.
        # We test whether it is available https://github.com/cupy/cupy/pull/7281
        try:
            test = cp.arange(10)
            cp.multiply(test, test, where=test > 5)
            where_working = True
        except Exception:
            try:
                test = cp.arange(10)
                cp.multiply(test, test, _where=test > 5)
                where_working = False
            except Exception as e:
                raise Exception(
                    "MRAF not supported on this system. Arithmetic `where=` is needed. "
                    "See https://github.com/cupy/cupy/pull/7281."
                ) from e

        return {
            "mraf_enabled": mraf_enabled,
            "where_working": where_working,
            "signal_region": signal_region,
            "noise_region": noise_region,
            "zero_region": zero_region,
        }

    def _gs_farfield_routines(self, mraf_variables):
        # Weight, if desired.
        if "WGS" in self.flags["method"] and self.iter > 0:
            self._update_weights()

            # Decide whether to fix phase.
            if "Kim" in self.flags["method"]:
                was_not_fixed = not self.flags["fixed_phase"]

                # Enable based on efficiency.
                if self.flags["fix_phase_efficiency"] is not None:
                    stats = self.stats["stats"]
                    groups = tuple(stats.keys())

                    if len(stats) == 0:
                        raise ValueError("Must track statistics to fix phase based on efficiency!")

                    # Key off the group driving the optimization.
                    feedback = self.flags.get("feedback", None)
                    group = {"experimental": "experimental_ij"}.get(feedback, feedback)
                    if group not in stats:
                        group = groups[-1]
                    eff = stats[group]["efficiency"][self.iter]
                    if eff > self.flags["fix_phase_efficiency"]:
                        self.flags["fixed_phase"] = True

                # Enable based on iterations.
                if was_not_fixed and self.iter >= self.flags["fix_phase_iteration"] - 1:
                    previous = self.stats["flags"]["fixed_phase"]
                    contiguous_falses = all(
                        not previous[-1 - i] for i in range(self.flags["fix_phase_iteration"])
                    )
                    if contiguous_falses:
                        self.flags["fixed_phase"] = True

                # Save the phase if we are going from unfixed to fixed.
                if self.flags["fixed_phase"] and (self.phase_ff is None or was_not_fixed):
                    self.phase_ff = cp.arctan2(
                        self.farfield.imag, self.farfield.real, out=self.phase_ff
                    )
            else:
                self.flags["fixed_phase"] = False

        mraf_enabled = mraf_variables["mraf_enabled"]

        # Fix amplitude, potentially also fixing the phase.
        if not mraf_enabled:
            if not (self.flags.get("fixed_phase")) or self.phase_ff is None:
                self.phase_ff = cp.arctan2(
                    self.farfield.imag, self.farfield.real, out=self.phase_ff
                )

            cp.exp(1j * self.phase_ff, out=self.farfield)
            cp.multiply(self.farfield, self.weights, out=self.farfield)
        else:  # Mixed region amplitude freedom (MRAF) case.
            zero_region = mraf_variables["zero_region"]
            noise_region = mraf_variables["noise_region"]
            signal_region = mraf_variables["signal_region"]
            mraf_factor = self.flags.get("mraf_factor", None)
            where_working = mraf_variables["where_working"]

            if self.flags.get("zero_factor", 0) != 0:
                fz = self.farfield[zero_region]
                self.zero_weights -= self.flags["zero_factor"] * cp.abs(fz) * fz
                self.farfield[zero_region] = self.zero_weights
            else:
                self.farfield[zero_region] = 0

            if not (self.flags.get("fixed_phase")) or self.phase_ff is None:
                self.phase_ff = cp.arctan2(
                    self.farfield.imag, self.farfield.real, out=self.phase_ff
                )

            if where_working:
                cp.exp(1j * self.phase_ff, where=signal_region, out=self.farfield)
                cp.multiply(self.farfield, self.weights, where=signal_region, out=self.farfield)
                if mraf_factor is not None:
                    cp.multiply(self.farfield, mraf_factor, where=noise_region, out=self.farfield)
            else:
                cp.exp(1j * self.phase_ff, _where=signal_region, out=self.farfield)
                cp.multiply(self.farfield, self.weights, _where=signal_region, out=self.farfield)
                if mraf_factor is not None:
                    cp.multiply(self.farfield, mraf_factor, _where=noise_region, out=self.farfield)

    # Gradient-based optimization.
    def optimize_cg(self, iterations, callback):
        """
        Gradient-based iterative phase retrieval via :mod:`torch` autograd and a
        ``torch.optim`` optimizer (the ``"CG"`` method; see :meth:`.optimize()`).

        **(This feature is experimental.)**

        Solves the "phase problem": approximates the nearfield phase that
        transforms a known nearfield source amplitude to a desired farfield
        target amplitude.

        Caution
        ~~~~~~~
        This function should be called through :meth:`.optimize()` and not called
        directly. It is left as a public function exposed in documentation to clarify
        how the internals of :meth:`.optimize()` work.

        Caution
        ~~~~~~~
        This method does not currently support
        ``"experimental_spot"`` or ``"external_spot"`` feedback.

        Parameters
        ----------
        iterations : iterable
            Number of loop iterations to run. Is a sized iterable to pass a :mod:`tqdm` iterable.
        callback : callable OR None
            See :meth:`.optimize()`.
        """
        # pytorch is optional in case some users are allergic to bloat.
        if torch is None:
            raise ValueError("pytorch is required for gradient-based ('CG') optimization.")

        # Convert variables to torch with **zero-copy** cupy interoperability.
        # We need torch to handle gradient calculation.
        phase_torch = Hologram._get_torch_tensor_from_cupy(self.phase)
        phase_torch.requires_grad_(True)

        # Create the optimizer.
        try:
            optim_class = getattr(torch.optim, self.flags["optimizer"])
        except Exception:
            raise ValueError(
                f"'{self.flags['optimizer']}' is not a valid torch optimizer"
            ) from None

        self.optimizer = optim_class([phase_torch], **self.flags["optimizer_kwargs"])

        levels = self.flags["phase_levels"]
        if levels is not None:
            # The SLM displays the trial phase plus this offset (see get_phase()).
            displayed = np.pi
            if levels is True:
                if getattr(self, "cameraslm", None) is None:
                    raise ValueError("phase_levels=True needs a hologram made with a cameraslm.")
                slm = self.cameraslm.slm
                levels = slm._gray2phase(slm.xp.arange(slm.bitresolution))
                if slm.phase_correct and "phase" in slm.source:
                    correction = Hologram._get_torch_tensor_from_cupy(
                        cp.asarray(slm._get_source_phase(), dtype=self.dtype)
                    )
                    displayed = correction + np.pi
            levels = Hologram._get_torch_tensor_from_cupy(cp.asarray(levels, dtype=self.dtype))
            levels = levels.ravel()
            if levels.numel() == 0:
                raise ValueError("phase_levels must hold at least one phase.")
            phasors = torch.stack((torch.cos(levels), torch.sin(levels)))
            spacing = 1 - np.cos(2 * np.pi / levels.numel())
            temperatures = iter(
                spacing * np.geomspace(*self.flags["temperature_range"], len(iterations))
            )

        for _ in iterations:
            # (A) Project the phase on the SLM if it is expected by the feedback method and stat groups.
            self._update_slm(force=True, cleanup_images=True)

            # (B) Step the optimizer.
            # (B.1) Reset the gradients for this step.
            self.optimizer.zero_grad()

            # (B.2) Compute the loss for this phase pattern.
            # This computes the farfield (and potentially experimental results)
            # and then passes these values to the current ``loss`` function.
            trial_torch = phase_torch
            if levels is not None:
                shown = phase_torch + displayed
                shown = torch.stack((torch.cos(shown), torch.sin(shown)), dim=-1)
                # The cosine of the distance to each level, then the blend of the level phasors.
                weights = torch.softmax(shown @ phasors / next(temperatures), dim=-1)
                blend = torch.view_as_complex(weights @ phasors.T)
                # A complex phase carries the blend's amplitude through exp(1j * phase).
                trial_torch = -1j * torch.log(blend) - displayed

            result = self._cg_loss(trial_torch)

            self.flags["loss_result"] = float(result.detach())

            if hasattr(iterations, "set_description"):
                iterations.set_description("loss=" + str(self.flags["loss_result"]))

            # (B.3) Compute the gradients of the phase pattern with respect to loss.
            result.backward()

            # (B.4) Step the optimization of phase_torch according to the gradients calculated.
            self.optimizer.step()

            # (C) Midloop Routines
            # (C.1) Run step function if present and check termination conditions.
            if callback is not None:
                ret = callback(self)
                if ret:
                    break

            # (C.2) Update statistics.
            self._update_stats(self.flags["stat_groups"])

            # Increment iteration.
            self.iter += 1

        phase_torch = phase_torch.detach()
        if levels is not None:
            nearest = torch.argmax(torch.cos((phase_torch + displayed)[..., None] - levels), dim=-1)
            phase_torch = levels[nearest] - displayed
        self.phase = cp.asarray(phase_torch)

        # The last optimizer step moved the phase past the projection at the top of the loop.
        self._invalidate_phase()
        self._update_slm(force=True)

        # Update the final farfield using phase and amp.
        self._populate_results()

    def _cg_loss(self, phase_torch):
        """
        Computes the loss of the current trial phase pattern.
        """
        # Grab
        farfield_torch = self._nearfield2farfield(phase_torch=phase_torch)
        target_torch = Hologram._get_torch_tensor_from_cupy(self.target)

        # Parse loss.
        loss = self.flags["loss"]
        if loss is None:
            loss = self.flags["loss"] = ComplexMSELoss()

        # Evaluate loss depending on the feedback mechanism.
        feedback = self.flags["feedback"]

        if feedback == "computational" or feedback == "computational_spot":
            if self.pixel is not None:
                farfield_torch = farfield_torch * Hologram._get_torch_tensor_from_cupy(
                    self._get_pixel_amp()
                )
            return loss(farfield_torch, target_torch)
        elif feedback == "experimental":
            self.measure("knm")  # Make sure data is there.
            img_knm_torch = Hologram._get_torch_tensor_from_cupy(self.img_knm)
            unmeasured = torch.isnan(img_knm_torch)
            measured = torch.where(unmeasured, 0, img_knm_torch)

            # Straight-through: the measured amplitude on the computed phase and gradient.
            farfield_feedback_torch = (
                farfield_torch + (torch.sgn(farfield_torch) * measured - farfield_torch).detach()
            )

            return loss(farfield_feedback_torch, torch.where(unmeasured, torch.nan, target_torch))
        elif feedback == "experimental_spot":
            raise RuntimeError(
                "experimental_spot feedback not yet implemented for CG optimization."
            )
        elif feedback == "external_spot":
            raise RuntimeError("external_spot feedback not yet implemented for CG optimization.")

    @staticmethod
    def _get_torch_tensor_from_cupy(array):
        if torch is None:
            raise RuntimeError("Cannot get torch tensor without torch. Something is wrong.")

        if array is None:
            return None
        else:
            if cp == np:
                return torch.as_tensor(array)
            else:
                return torch.as_tensor(array, device="cuda")

    # Weighting functions.
    def _update_weights(self):
        """
        Change :attr:`weights` to optimize towards the :attr:`target` using feedback from
        :attr:`amp_ff`, the computed farfield amplitude.
        """
        feedback = self.flags["feedback"]

        if feedback == "computational":
            self._update_weights_generic(self.weights, self._get_amp_ff_pixel(), self.target)

    def _set_pixel(self, slm):
        """
        Takes the :attr:`pixel` of ``slm`` (an SLM or CameraSLM; anything else has none),
        along with the blaze of its wavefront correction, and the field which an SLM
        with a :attr:`~slmsuite.hardware.slms.slm.SLM.gamma_amplitude` realizes.
        """
        slm = getattr(slm, "slm", slm)
        self.pixel = getattr(slm, "pixel", None)
        if self.pixel is not None:
            self._pixel_blaze = slm._get_source_blaze()
        self._pixel_slm = slm if hasattr(slm, "pixel") else None
        if getattr(slm, "gamma_amplitude", None) is not None:

            def realized_field(phase):
                correction = slm._get_source_phase()
                phase = as_backend(phase, slm.xp) + correction
                return slm.get_realized_field(phase) * slm.xp.exp(-1j * correction)

            self._realized_field = realized_field

    @property
    def pixel(self):
        return self._pixel

    @pixel.setter
    def pixel(self, pixel):
        if pixel is not None and not isinstance(pixel, toolbox.Pixel):
            raise TypeError(f"Expected a Pixel or None; got {type(pixel).__name__}.")

        self._pixel = pixel
        self._pixel_slm = None
        self._pixel_blaze = np.zeros(2)
        self._pixel_amp = self._amp_ff_pixel = None

    def _get_pixel_amp(self):
        """
        The element pattern of the :attr:`pixel` on the farfield grid, as an amplitude:
        evaluated at each point's spatial frequency plus the blaze of the wavefront
        correction which the SLM adds to this hologram's phase.
        """
        if self._pixel_amp is None:
            kxy = cp.stack(
                cp.meshgrid(
                    *[
                        (cp.arange(n) - n // 2) / (n * p) + k
                        for (n, p, k) in zip(self.shape[::-1], self.pixel.pitch, self._pixel_blaze)
                    ]
                )
            )
            self._pixel_amp = cp.abs(self.pixel.amplitude(kxy)).astype(self.dtype)

        return self._pixel_amp

    def _get_incident_power(self):
        """
        The power which statistics take as the whole: that of the farfield, which an
        SLM that realizes only part of its source falls short of.
        """
        if self._realized_field is None:
            return cp.sum(cp.square(self.amp_ff))
        return cp.sum(cp.square(self.amp))

    def _get_amp_ff_pixel(self):
        """
        The farfield amplitude that computational feedback and statistics read:
        :attr:`amp_ff`, weighted by the element pattern of the :attr:`pixel` if there is one.
        """
        if self.pixel is None:
            return self.amp_ff

        self._amp_ff_pixel = cp.multiply(self.amp_ff, self._get_pixel_amp(), out=self._amp_ff_pixel)
        return self._amp_ff_pixel

    # Other helper functions.
    def _update_slm(self, force=False, cleanup_images=True):
        """
        Placeholder for `FeedbackHologram` SLM updates.
        """

    def _invalidate_phase(self):
        """
        Placeholder for `FeedbackHologram` measurement invalidation.
        """

    def measure(self, basis="ij"):
        """
        Raises :class:`NotImplementedError`; :class:`FeedbackHologram` measures the camera.
        """
        raise NotImplementedError(
            "measure() is not implemented for the base Hologram class. "
            "Use FeedbackHologram or a subclass."
        )

    @staticmethod
    def set_mempool_limit(device=0, size=None, fraction=None):
        """
        Helper function to set the `cupy memory pool size
        <https://docs.cupy.dev/en/stable/reference/generated/cupy.cuda.MemoryPool.html#cupy.cuda.MemoryPool>`_.

        Parameters
        ----------
        device : int
            Which GPU to set the limit on. Passed to :meth:`cupy.cuda.Device()`.
        size : int
            Desired number of bytes in the pool. Passed to :meth:`cupy.cuda.MemoryPool.set_limit()`.
        fraction : float
            Fraction of available memory to use. Passed to :meth:`cupy.cuda.MemoryPool.set_limit()`.
        """
        if cp == np:
            raise ValueError("Cannot set mempool for numpy. Need cupy.")

        mempool = cp.get_default_memory_pool()

        with cp.cuda.Device(device):
            mempool.set_limit(size=size, fraction=fraction)

            logger.info("cupy memory pool limit set to %.2f GB.", mempool.get_limit() / (1024.0**3))

    @staticmethod
    def get_mempool_limit(device=0):
        """
        Helper function to get the `cupy memory pool size
        <https://docs.cupy.dev/en/stable/reference/generated/cupy.cuda.MemoryPool.html#cupy.cuda.MemoryPool>`_.

        Parameters
        ----------
        device : int
            Which GPU to set the limit on. Passed to :meth:`cupy.cuda.Device()`.

        Returns
        -------
        int
            Current memory pool limit in bytes
        """
        if cp == np:
            raise ValueError("Cannot get mempool for numpy. Need cupy.")

        mempool = cp.get_default_memory_pool()

        with cp.cuda.Device(device):
            return mempool.get_limit()
