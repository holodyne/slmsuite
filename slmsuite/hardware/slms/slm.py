"""
Abstract functionality for SLMs.
"""

import os
import time

import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = np
import inspect
import operator
import warnings
import weakref
from abc import ABC, abstractmethod
from typing import ClassVar

import matplotlib.pyplot as plt
from PIL import Image

from slmsuite import __version__
from slmsuite._plotting import _slmsuite_plt_show
from slmsuite.hardware._common import _Common
from slmsuite.holography import analysis, toolbox
from slmsuite.misc import fitfunctions
from slmsuite.misc.files import generate_path, latest_path, load_h5, save_h5
from slmsuite.misc.xp import as_backend, as_numpy, get_array_module, is_gpu_array

LUT_SIZE = 1 << 16  # Default number of entries in a phase lookup table.


class SLM(_Common, ABC):
    r"""
    Abstract class for SLMs.

    Attributes
    ----------
    name : str
        Name of the SLM.
    shape : (int, int)
        Stores ``(height, width)`` of the SLM in pixels, the same convention as :attr:`numpy.ndarray.shape`.
    bitdepth : int
        Depth of SLM pixel well in bits. This is useful for converting the floats which
        the user provides to the ``bitdepth``-bit ints that the SLM reads (see the
        private method :meth:`_phase2gray`).
    settle_time_s : float
        Delay in seconds to allow the SLM to settle. This is mostly useful for applications
        requiring high precision. This delay is applied if the user flags ``settle``
        in :meth:`set_phase()`. Defaults to .3 sec for precision.
    pitch_um : (float, float)
        Pixel pitch in microns.
    wav_um : float
        Operating wavelength targeted by the SLM in microns.
    wav_design_um : float
        Design wavelength for which the maximum settable value corresponds to a
        :math:`2\pi` phase shift.
        Defaults to :attr:`wav_um` if passed ``None``.

        Tip
        ~~~
        :attr:`wav_design_um` is useful for using, for instance, an SLM designed
        at 1064 nm for an application at 780 nm by using only a fraction (780/1064)
        of the full dynamic range. It is especially useful for SLMs which do not have builtin
        capability to change their voltage lookup tables (e.g. Thorlabs).
        Even so, the max lookup wavelength (:attr:`wav_design_um`) could be set larger
        than :attr:`wav_um` should the user want to have a phase range larger than
        :math:`2\pi`, for SLMs with lookup table capability.

    aperture : :class:`~slmsuite.holography.toolbox.Aperture`
        Aperture applied to the SLM's nearfield. Set with :meth:`set_aperture`
        or fitted to a measured amplitude with :meth:`fit_aperture`.
    source : dict
        Stores data describing measured, simulated, or estimated properties of the source,
        such as amplitude and phase.
        Typical keys include:

        ``"amplitude"`` : numpy.ndarray
            Source amplitude (with the dimensions of :attr:`shape`) measured on the SLM via
            :meth:`~slmsuite.hardware.cameraslms.FourierSLM.wavefront_calibrate()`.
            Also see :meth:`set_source_analytic()` to set without wavefront calibration.

        ``"phase"`` : numpy.ndarray
            Source phase (with the dimensions of :attr:`shape`) measured on the SLM via
            :meth:`~slmsuite.hardware.cameraslms.FourierSLM.wavefront_calibrate`.
            Also see :meth:`set_source_analytic()` to set without wavefront calibration.

        For a :class:`.SimulatedSLM`, ``"amplitude_sim"`` and ``"phase_sim"`` keywords
        store the true source properties (defined by the user) used to simulate the SLM's
        far-field.

        Arrays stored here are moved onto :attr:`xp`, so a host array may be assigned
        without stranding it on the wrong backend; see the note on :attr:`xp`.

    xp : module
        The array backend, :mod:`numpy` or :mod:`cupy`, that this SLM stores and processes
        data with. Selected by the ``gpu`` argument, which defaults to :mod:`cupy`
        whenever it is installed.

        Important
        ~~~~~~~~~
        Every array an SLM owns lives on :attr:`xp`: :attr:`phase`, :attr:`display`,
        :attr:`grid`, :attr:`aperture` (and so :attr:`aperture_mask`), and the arrays in
        :attr:`source`, which are moved onto :attr:`xp` as they are stored. Phase
        functions given the SLM (``blaze(slm, ...)``, ``zernike_sum(slm, ...)``, ...)
        therefore evaluate on :attr:`xp` and return arrays there too --- which is what
        lets a :mod:`cupy`-backed SLM synthesize its patterns on the GPU rather than on a
        host meshgrid and upload the result.

        The consequence is that a :mod:`cupy`-backed SLM hands back :mod:`cupy` arrays, and
        :mod:`cupy` refuses to combine those with host arrays. Where host memory is
        required --- plotting, :mod:`cv2`, :mod:`scipy`, or a Python scalar --- ask for it
        explicitly with :meth:`slmsuite.misc.xp.as_numpy`. Pass ``gpu=False`` to keep the
        SLM on :mod:`numpy` instead.
    phase : numpy.ndarray OR cupy.ndarray OR None
        The data last written by :meth:`set_phase`, in units of phase (radians), held on
        :attr:`xp`. If wavefront calibration (`phase_correct=True`) is used, this includes
        the calibration data. ``None`` while hardware frame memory is displayed
        (:meth:`set_phase` with ``frame=``), as that memory cannot be read back.
    display : numpy.ndarray OR cupy.ndarray OR None
        The data last written by :meth:`set_phase`, in discrete SLM units (integers), held
        on :attr:`xp`. This is the data that is actually displayed by the bit-limited
        hardware. If wavefront calibration (`phase_correct=True`) is used, this includes
        the calibration data. ``None`` while hardware frame memory is displayed.
    frame_memory : bool
        Whether :meth:`set_frame` stores to the memory of the hardware or, if ``False``,
        to the host. Defaults to whether the driver implements frame memory; a driver whose
        hardware may lack it sets this per instance.
    frame_count : int OR None
        Number of frames in the frame memory, set by drivers which know it; frames are
        numbered ``0`` to ``frame_count - 1``. ``None`` if unbounded or unknown, as for
        frames held on the host.
    gamma : numpy.ndarray OR cupy.ndarray OR None
        Measured phase response, in units of :math:`2\pi`, resampled onto every one of the
        :attr:`bitresolution` grayscale levels. Set by :meth:`set_gamma`.
    gamma_amplitude : array_like OR None
        Amplitude which each of the :attr:`bitresolution` grayscale levels imparts,
        beside its phase. If ``None`` (the default), every level has unit amplitude.
    lut : numpy.ndarray OR cupy.ndarray OR None
        Lookup table mapping phase onto the grayscale level which realizes it, inverted
        from :attr:`gamma` by :meth:`set_gamma`. If ``None`` (the default), the private
        method :meth:`_phase2gray` assumes the ideal linear phase response instead.
    pixel : :class:`~slmsuite.holography.toolbox.Pixel` OR None
        Element pattern of one pixel: the farfield envelope that its fill factor and
        reflectance impose. Assign anything that
        :meth:`~slmsuite.holography.toolbox.Pixel.resolve` accepts, such as a fill
        factor. If ``None`` (the default), the pixel is not modeled and the farfield is
        the discrete Fourier transform of the pixel phases. The fill is measured by
        :meth:`~slmsuite.hardware.cameraslms.FourierSLM.farfield_calibrate`; the phase
        response and crosstalk of
        :meth:`~slmsuite.hardware.cameraslms.FourierSLM.pixel_calibrate` are separate.
    settle : bool
        Default behavior for the ``settle`` argument of :meth:`set_phase()`. Defaults to ``False``.
    phase_correct : bool
        Default behavior for the ``phase_correct`` argument of :meth:`set_phase()`. Defaults to ``True``.
    """

    _pickle: ClassVar[list[str]] = [
        "name",
        "shape",
        "bitdepth",
        "bitresolution",
        "pitch_um",
        "pitch",
        "settle_time_s",
        "wav_um",
        "wav_design_um",
        "frame_memory",
        "frame_count",
        "phase_scaling",
        "aperture",
        "pixel",
        "gamma_amplitude",
        "_source_radius",
        "phase_correct",
        "settle",
    ]
    _pickle_data: ClassVar[list[str]] = [
        "source",
        "phase",
        "display",
    ]
    _gamma_sign = -1  # Increasing grayscale decreases phase delay; +1 for the reverse.
    gamma_amplitude = None

    @abstractmethod
    def __init__(
        self,
        resolution,
        bitdepth=8,
        name="",
        wav_um=1,
        wav_design_um=None,
        pitch_um=(8, 8),
        settle_time_s=0.3,
        gpu=None,
        pixel=None,
    ):
        """
        Initialize SLM.

        Parameters
        ----------
        resolution : (int, int)
            The width and height of the SLM in ``(width, height)`` form.

            Important
            ~~~~~~~~~
            This is the opposite of the numpy ``(height, width)``
            convention stored in :attr:`shape`.
        bitdepth : int
            See :attr:`bitdepth`. Defaults to 8.
        name : str
            See :attr:`name`.
        wav_um : float
            See :attr:`wav_um`.
        wav_design_um : float or None
            See :attr:`wav_design_um`.
        pitch_um : float OR (float, float)
            See :attr:`pitch_um`. Defaults to 8 micron square pixels.
        settle_time_s : float
            See :attr:`settle_time_s`.
        gpu : bool or None
            Whether to store and process data with :mod:`cupy` (see :attr:`xp`).
            Defaults to ``None``, which uses :mod:`cupy` if it is installed and
            :mod:`numpy` otherwise. ``gpu=False`` forces host (:mod:`numpy`) arrays;
            ``gpu=True`` forces :mod:`cupy` and raises if it is not installed.
            This governs the whole object --- grid, aperture, and source as well as the
            phase buffers --- so a :mod:`cupy`-backed SLM returns :mod:`cupy` arrays
            throughout; see the note on :attr:`xp`.
        pixel : Pixel OR float OR (float, float) OR dict OR None
            See :attr:`pixel`.
        """
        # Choose the array backend that this SLM will hold all of its data in.
        if gpu is None:
            self.xp = cp
        elif gpu:
            if cp is np:
                raise ImportError("gpu=True requested, but cupy is not installed.")
            self.xp = cp
        else:
            self.xp = np

        # Empty handles for the phase response and its lookup table (see set_gamma).
        self.gamma = None
        self.lut = None

        # Initialize the common hardware attributes.
        _Common.__init__(
            self,
            resolution=resolution,
            bitdepth=bitdepth,
            name=name,
            pitch_um=pitch_um,
            is_slm=True,
        )

        if self.bitdepth > 12:
            self.logger.warning(
                "Bitdepth %s is greater than 12 and some features "
                "(gamma/LUT, etc) may not be supported.",
                self.bitdepth,
            )

        if cp is not np:
            if self.xp is np:
                self.logger.warning(
                    "cupy is installed, but gpu=False, so this SLM runs (slowly) on the host (numpy)."
                )
            else:
                self.logger.info("Using GPU (cupy) backend.")

        # Phase and display caches for user reference.
        self._phase = self.xp.zeros(self.shape, dtype=np.float32)
        self._display = self.xp.zeros(self.shape, dtype=self.dtype)

        # By default, target wavelength is the design wavelength
        self.wav_um = float(wav_um)
        if wav_design_um is None:
            self.wav_design_um = float(wav_um)
        else:
            self.wav_design_um = float(wav_design_um)

        if not (0.3 < self.wav_um < 2):
            self.logger.warning(
                "SLM operation wavelength of %.2f um is unusual. Was this a typo?", self.wav_um
            )
        if not (0.3 < self.wav_design_um < 2):
            self.logger.warning(
                "SLM design wavelength of %.2f um is unusual. Was this a typo?", self.wav_design_um
            )

        self._pixel = toolbox.Pixel.resolve(self, pixel)

        # Make normalized coordinate grids. ``_grid_base`` is the immutable geometric
        # grid (centered on the SLM); the public ``grid`` property derives the
        # aperture-centered working frame from it (see the ``grid`` property).
        height, width = self.shape
        xpix = (width - 1) * np.linspace(-0.5, 0.5, width)
        ypix = (height - 1) * np.linspace(-0.5, 0.5, height)
        self._grid_base = [
            self.xp.asarray(g.astype(np.float32))
            for g in np.meshgrid(self.pitch[0] * xpix, self.pitch[1] * ypix)
        ]
        self._grid = None  # cache for the aperture-centered working grid
        self._grid_center = None  # aperture center the cache was built for

        # Aperture defaults to "cropped" (circumscribes the whole grid, so it
        # masks nothing until the user sets a real aperture). See set_aperture().
        self.aperture = toolbox.Aperture(self._grid_base, "cropped")
        self._source_radius = None  # None derives it from the aperture; see source_radius.

        # Source profile dictionary. Holds its arrays on self.xp; see _Source.
        self._source_blaze = {}  # cache for _get_source_blaze(); writes to source clear it
        self.source = _Source(self)

        # Now inspect the _set_phase_hw() method to see if it supports the execute and
        # block arguments. We need to do this in init because inspect is expensive.
        self._set_phase_hw_args = inspect.signature(self._set_phase_hw).parameters.keys()
        self._set_phase_hw_block = "block" in self._set_phase_hw_args
        self._set_phase_hw_execute = "execute" in self._set_phase_hw_args

        hooks = ("_set_frame_hw", "_set_phase_frame_hw")
        implemented = [getattr(type(self), hook) is not getattr(SLM, hook) for hook in hooks]
        if any(implemented) != all(implemented):
            raise TypeError(f"An SLM with frame memory implements both {hooks[0]} and {hooks[1]}.")
        self.frame_memory = all(implemented)
        self._frames = {}  # Frames held on the host, without frame memory.
        self.frame_count = None
        self._memory_displayed = False

        # Time to delay after writing (allows SLM to stabilize).
        self.settle_time_s = float(settle_time_s)

        # Default settle and phase_correct behavior for set_phase.
        self.phase_correct = True
        self.settle = False

    @property
    def pixel(self):
        # The pitch in wavelengths follows wav_um.
        if self._pixel is not None and not np.array_equal(self._pixel.pitch, self.pitch):
            self._pixel = toolbox.Pixel.resolve(self, self._pixel)
        return self._pixel

    @pixel.setter
    def pixel(self, pixel):
        self._pixel = toolbox.Pixel.resolve(self, pixel)

    # Aperture-derived properties
    @property
    def grid(self):
        r"""
        :math:`(x, y)` coordinate meshgrids of the SLM's pixels in normalized units
        (wavelengths), measured from the **aperture center**. This is the working
        coordinate frame that analytic phase functions (lenses, gratings, Zernike, ...)
        are generated in. Of size :attr:`shape`. Read-only: it is derived from the
        immutable geometric grid and the :attr:`aperture` center.

        Held on :attr:`xp`, so this is a :mod:`cupy` meshgrid for a :mod:`cupy`-backed SLM;
        pass it through :meth:`slmsuite.misc.xp.as_numpy` where host memory is required.
        See the note on :attr:`xp`.
        """
        center = (
            None if self.aperture.center is None else tuple(float(c) for c in self.aperture.center)
        )
        if self._grid is None or self._grid_center != center:
            if center is None:
                self._grid = self._grid_base
            else:
                self._grid = [
                    self._grid_base[0] - center[0],
                    self._grid_base[1] - center[1],
                ]
            self._grid_center = center
        return self._grid

    @property
    def aperture_mask(self):
        """
        Boolean mask (of :attr:`shape`) of the pixels inside :attr:`aperture`.
        """
        return self.aperture.mask

    @property
    def zernike_scaling(self):
        """
        The ``(x_scale, y_scale)`` lateral scaling mapping :attr:`grid` onto the Zernike
        unit disk, from :attr:`aperture`. Used by
        :meth:`~slmsuite.holography.toolbox.phase.zernike_sum`. This is the SLM-level name
        for the general :attr:`~slmsuite.holography.toolbox.Aperture.scale`.
        """
        return self.aperture.scale

    @property
    def source_radius(self):
        r"""
        The ``(x, y)`` :math:`1/e` field-amplitude source radius in normalized units, for
        structured beams such as :meth:`~slmsuite.holography.toolbox.phase.laguerre_gaussian`.
        Set independently of the pupil by :meth:`fit_aperture` or by
        :meth:`set_aperture` ``(radius=...)``. Otherwise, it is derived from the
        :attr:`aperture` scaling :math:`s` as :math:`1 / (2\,s)` along each axis.
        """
        if self._source_radius is not None:
            return self._source_radius
        return 1.0 / (2.0 * np.array(self.aperture.scale))

    def _unpickle(self, data):
        """
        Restores the pickled state which :meth:`__init__` does not take: the display
        defaults, the :attr:`aperture`, the measured phase response, and the displayed
        :attr:`phase`. See :meth:`~slmsuite._pickling._Picklable._unpickle`.

        :attr:`phase_scaling` is not restored, as it is derived from the wavelengths
        which the constructor already fixed. Neither are :attr:`gamma` and :attr:`lut`,
        which are rebuilt from the pixel calibration that measured them; see
        :meth:`~slmsuite.hardware.cameraslms.FourierSLM._pixel_calibration_apply_gamma`.
        """
        super()._unpickle(data)

        if "settle_time_s" in data:
            self.settle_time_s = float(data["settle_time_s"])
        if "phase_correct" in data:
            self.phase_correct = bool(data["phase_correct"])
        if "settle" in data:
            self.settle = bool(data["settle"])

        # The pickled center is already in normalized grid units, so build the Aperture
        # directly rather than through set_aperture(), which reads `center` as pixels.
        aperture = data.get("aperture", None)
        if aperture is not None:
            self.aperture = toolbox.Aperture(
                self._grid_base, aperture["spec"], center=aperture.get("center", None)
            )
            self._grid = None

        pixel = data.get("pixel", None)
        if isinstance(pixel, dict):
            self.pixel = pixel

        # None is written to .h5 as a bool.
        gamma_amplitude = data.get("gamma_amplitude", None)
        if gamma_amplitude is not None and not isinstance(gamma_amplitude, (bool, np.bool_)):
            self.gamma_amplitude = np.array(gamma_amplitude, dtype=float)

        # A None radius (derived from the aperture) is written to .h5 as a bool.
        source_radius = data.get("_source_radius", None)
        if source_radius is not None and not isinstance(source_radius, (bool, np.bool_)):
            self._source_radius = np.full(2, source_radius, dtype=float)

        # Last, as this renders through everything set above. The stored phase is
        # already corrected, so it must not be corrected a second time.
        phase = data.get("phase", None)
        if phase is not None:
            self.set_phase(phase, phase_correct=False, settle=False)

    @abstractmethod
    def close(self):
        """Abstract method to close the SLM and delete related objects."""
        raise NotImplementedError

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    @staticmethod
    def info(verbose=True):
        """
        Abstract method to load display information. Unsupported by this SLM.

        Parameters
        ----------
        verbose : bool
            Whether or not to print display information.

        Returns
        -------
        list
            An empty list.
        """
        if verbose:
            print(".info() NotImplemented.")
        return []

    def load_vendor_phase_correction(self, file_path):
        """
        Loads vendor-provided phase correction from file,
        setting :attr:`~slmsuite.hardware.slms.slm.SLM.source` ``["phase"]``.
        By default, this is interpreted as an image file and is padded or unpadded to
        the shape of the SLM.
        Subclasses should implement vendor-specific routines for loading and
        interpreting the file (e.g. :class:`Santec` loads a .csv).

        Parameters
        ----------
        file_path : str
            File path for the vendor-provided phase correction.

        Returns
        -------
        numpy.ndarray OR cupy.ndarray
            :attr:`~slmsuite.hardware.slms.slm.SLM.source` ``["phase"]``,
            the vendor-provided phase correction.
        """
        # Load an invert the image file (see phase sign convention rules in set_phase).
        phase_correction = self.bitresolution - 1 - np.array(Image.open(file_path), dtype=float)

        if phase_correction.ndim != 2:
            raise ValueError(f"Expected 2D image; found shape {phase_correction.shape}.")

        phase_correction *= 2 * np.pi / (self.phase_scaling * self.bitresolution)

        # Deal with correction shape
        # (this should be made into a toolbox method to supplement pad, unpad)
        file_shape_error = np.sign(np.array(phase_correction.shape) - np.array(self.shape))

        if np.any(np.abs(np.diff(file_shape_error)) > 1):
            raise ValueError(
                f"Note sure how to pad or unpad correction shape {phase_correction.shape} to SLM shape {self.shape}."
            )

        if np.any(file_shape_error > 0):
            self.source["phase"] = toolbox.unpad(phase_correction, self.shape)
        elif np.any(file_shape_error < 0):
            self.source["phase"] = toolbox.pad(phase_correction, self.shape)
        else:
            self.source["phase"] = phase_correction

        return self.source["phase"]

    def _plot_aperture(self, ax):
        """
        Overlay the current :attr:`aperture` on a pixel-coordinate axis: an outline, with
        the region outside faded to mark the light which the aperture masks off.
        Drawn only if the aperture actually crops the SLM (the default ``"cropped"``
        aperture, whose mask is all-True, draws nothing).
        """
        if not self.aperture.crops:
            return
        mask = as_numpy(self.aperture_mask)
        if np.all(mask):
            return

        # Fade the data itself outside the aperture. An overlay would tint the colors and
        # so misrepresent the colormap; per-pixel alpha leaves them as plotted.
        alpha = np.where(mask, 1.0, 0.75)
        for im in ax.get_images():
            array = im.get_array()
            if array is not None and array.shape[:2] == mask.shape:
                im.set_alpha(alpha)

        ax.contour(
            mask.astype(float),
            levels=[0.5],
            colors="red",
            linewidths=1,
        )

    def plot(self, phase=None, limits=None, title="Phase", ax=None, cbar=True, aperture=True):
        """
        Plots the provided phase.

        Parameters
        ----------
        phase : ndarray OR None
            Phase to be plotted. If ``None``, grabs the last written :attr:`phase` from the SLM.
        limits : None OR float OR [[float, float], [float, float]]
            Scales the limits by a given factor or uses the passed limits directly.
        title : str
            Title the axis.
        ax : matplotlib.pyplot.axis OR None
            Axis to plot upon.
        cbar : bool
            Also plot a colorbar. Does not work if ``ax`` is passed.
        aperture : bool
            If ``True`` (default), overlay the current :attr:`aperture` (when it crops the
            SLM): an outline, with the masked-off region faded.

        Returns
        -------
        matplotlib.pyplot.axis
            Axis of the plotted phase.
        """
        if phase is None:
            phase = self.phase
        if phase is None:
            raise ValueError("phase is undefined while hardware frame memory is displayed.")
        phase = as_numpy(phase)
        phase = np.mod(phase, 2 * np.pi) / np.pi

        (ax, cax, should_show) = self._plot(
            phase,
            limits,
            title,
            ax=ax,
            cbar=cbar,
            labels=("SLM $n$ [pix]", "SLM $m$ [pix]"),
            clim=[0, 2],
            cmap="twilight",
            interpolation="none",
        )

        if cax is not None:
            ticks = [0, 1, 2]
            cax.set_yticks(ticks)
            cax.set_yticklabels([f"${t}\\pi$" for t in ticks])

        if aperture and phase.shape == self.shape:
            self._plot_aperture(ax)

        if should_show:
            _slmsuite_plt_show(name="slm_plot")

        return ax

    @property
    def pitch(self):
        """
        Pixel pitch ``(x, y)`` normalized to wavelengths, ``pitch_um / wav_um``. This value
        is more useful than ``pitch_um`` when considering conversions to :math:`k`-space.
        """
        return self.pitch_um / self.wav_um

    # Phase scaling and LUT methods

    @property
    def phase_scaling(self):
        """
        Wavelength normalized to the phase range of the SLM, ``wav_um / wav_design_um``.
        See :attr:`wav_design_um`.
        """
        return self.wav_um / self.wav_design_um

    def _interpolate_gamma(self, gamma, levels):
        r"""
        Interpolates a phase response measured at some ``levels`` onto all
        :attr:`bitresolution` grayscale levels, for :meth:`set_gamma`. Levels
        outside the sampled range are closed circularly, at the curve's average slope.

        Parameters
        ----------
        gamma : array_like
            Measured phase response, in units of :math:`2\pi`. See :meth:`set_gamma`.
        levels : array_like
            The grayscale levels at which ``gamma`` was sampled, in any order.

        Returns
        -------
        numpy.ndarray
            ``gamma`` sampled at every grayscale level.
        """
        bitresolution = self.bitresolution
        gamma = np.ravel(np.array(as_numpy(gamma), dtype=float))
        levels = np.ravel(np.array(as_numpy(levels), dtype=float))

        if len(levels) != len(gamma):
            raise ValueError(f"Expected {len(gamma)} levels to pair with gamma; got {len(levels)}.")

        order = np.argsort(levels)
        (levels, gamma) = (levels[order], gamma[order])

        if len(gamma) < 2 or levels[0] == levels[-1]:
            raise ValueError("Expected gamma to sample at least two distinct levels.")
        if levels[-1] - levels[0] >= bitresolution:
            raise ValueError(
                f"Expected levels to span less than the bitresolution {bitresolution}; "
                f"got {levels[0]} to {levels[-1]}."
            )

        span = (gamma[-1] - gamma[0]) * bitresolution / (levels[-1] - levels[0])

        return np.interp(
            np.arange(bitresolution),
            np.concatenate(([levels[-1] - bitresolution], levels, [levels[0] + bitresolution])),
            np.concatenate(([gamma[-1] - span], gamma, [gamma[0] + span])),
        )

    def set_gamma(self, gamma=None, levels=None, lut_size=LUT_SIZE):
        r"""
        Sets :attr:`lut`, the lookup table mapping a desired phase onto the grayscale
        level which best realizes it, from a measured phase response ``gamma``.
        Measure ``gamma`` with
        :meth:`~slmsuite.hardware.cameraslms.FourierSLM.pixel_calibration_process`.
        Its sweep projects grayscale levels directly, so a previously-set :attr:`lut`
        does not disturb the measurement.

        Note
        ~~~~
        The lookup table supersedes :attr:`phase_scaling`, as a measured ``gamma`` already
        contains the phase range which the SLM achieves at :attr:`wav_um`. Phases outside
        this range are mapped to the nearest phase which the SLM can realize.

        Parameters
        ----------
        gamma : array_like OR None
            Magnitude of the phase realized by each of the :attr:`bitresolution` grayscale
            levels, in units of :math:`2\pi`, increasing with level for the usual SLM. Its
            sense is set per class, as most SLMs decrease phase delay with increasing level
            whereas a :class:`~slmsuite.hardware.slms.texasinstruments.PLM` increases it.
            Must be unwrapped, as an SLM with more than :math:`2\pi` of range spans more
            than one unit. ``None`` clears :attr:`lut`, restoring the ideal linear response.
        levels : array_like OR None
            The grayscale levels at which ``gamma`` was sampled, in any order. ``gamma`` is
            then interpolated onto every level, with levels outside the sampled range closed
            circularly at the curve's average slope. If ``None``, ``gamma`` must sample
            every level.
        lut_size : int
            Number of entries in :attr:`lut`. Must be a power of two.

        Returns
        -------
        numpy.ndarray OR cupy.ndarray OR None
            :attr:`lut`.
        """
        if gamma is None:
            self.gamma = self.lut = None
            return self.lut

        if lut_size < 1 or lut_size & (lut_size - 1):
            raise ValueError(f"Expected lut_size {lut_size} to be a positive power of two.")

        if levels is not None:
            gamma = self._interpolate_gamma(gamma, levels)
        gamma = np.ravel(np.array(as_numpy(gamma), dtype=float))

        if len(gamma) != self.bitresolution:
            raise ValueError(
                f"Expected gamma to span all {self.bitresolution} levels; got {len(gamma)}."
            )
        if not np.all(np.isfinite(gamma)):
            raise ValueError("Expected finite gamma; a degenerate fit may produce nan.")

        if self.phase_scaling != 1:
            self.logger.warning(
                "The gamma lookup table supersedes this SLM's phase_scaling of %s.",
                self.phase_scaling,
            )

        # Phase realized by each level, sorted and tiled to bucket phase circularly.
        phase = np.mod(self._gamma_sign * gamma * 2 * np.pi, 2 * np.pi)
        ranking = np.argsort(phase)
        tiled = np.concatenate(
            (phase[ranking] - 2 * np.pi, phase[ranking], phase[ranking] + 2 * np.pi)
        )

        # Assign each of the lut_size uniformly spaced phases to the nearest level.
        grid = np.arange(lut_size) * (2 * np.pi / lut_size)
        index = np.searchsorted((tiled[:-1] + tiled[1:]) / 2, grid, side="right")

        self.gamma = self.xp.asarray(gamma)
        self.lut = self.xp.asarray(ranking[np.mod(index, self.bitresolution)].astype(self.dtype))

        return self.lut

    def plot_gamma(self, gamma=None, ax=None, **kwargs):
        r"""
        Plots :attr:`gamma`, the measured phase response as a function of grayscale level.

        Parameters
        ----------
        gamma : array_like OR None
            Phase response to plot, in units of :math:`2\pi`. If ``None``, uses
            :attr:`gamma`.
        ax : matplotlib.axes.Axes OR None
            Axis to plot onto, if desired.

        Returns
        -------
        matplotlib.axes.Axes
            Axis handle for the generated plot.
        """
        if gamma is None:
            gamma = self.gamma
        if gamma is None:
            raise RuntimeError("No gamma to plot; call set_gamma() first or pass gamma directly.")

        gamma = as_numpy(gamma)

        should_show = False
        if ax is None:
            if len(plt.get_fignums()) == 0:
                plt.figure()
                should_show = True
            ax = plt.gca()
        else:
            plt.sca(ax)

        ax.scatter(np.arange(len(gamma)), gamma, **kwargs)
        ax.set_title("SLM Gamma")
        ax.set_xlabel("Bit Level")
        ax.set_ylabel(r"Phase [norm $2\pi$]")
        ax.set_xlim(0, len(gamma) - 1)
        # ax.set_ylim(-0.1, 1)
        ax.grid("on")

        if should_show:
            _slmsuite_plt_show(name="plot_gamma")

        return ax

    def plot_pixel(self, zones=1, axs=None):
        r"""
        Plots the element pattern of the :attr:`pixel`: its power over the farfield
        (left) and along each axis through its peak (right), against the spatial
        frequency of the displayed pattern in cycles per pixel. Past the first zone, the
        orders of a flat pattern are dotted at every integer.

        Parameters
        ----------
        zones : float
            Number of Nyquist zones to span along each axis. The first zone, which
            holograms address, is :math:`\pm 1/2` cycle per pixel.
        axs : (matplotlib.axes.Axes, matplotlib.axes.Axes) OR None
            Axes to plot onto, if desired.

        Returns
        -------
        (matplotlib.axes.Axes, matplotlib.axes.Axes)
            Axes of the generated plots.

        Raises
        ------
        RuntimeError
            If there is no :attr:`pixel` to plot.
        """
        if self.pixel is None:
            raise RuntimeError("No pixel to plot; set slm.pixel first.")

        should_show = axs is None
        if should_show:
            (_, axs) = plt.subplots(1, 2, figsize=(10, 4))

        freq = np.linspace(-zones / 2, zones / 2, 257)
        power = self.pixel.power(np.array(np.meshgrid(freq, freq)) / self.pitch[:, None, None])
        extent = (freq[0], freq[-1], freq[-1], freq[0])

        image = axs[0].imshow(power, extent=extent, vmin=0)
        self.pixel._plot(axs[0], power, extent)
        if zones > 1:
            axs[0].add_patch(plt.Rectangle((-0.5, -0.5), 1, 1, ec="w", fc="none", ls=":"))
            orders = np.arange(np.ceil(freq[0]), np.floor(freq[-1]) + 1)
            axs[0].scatter(*np.meshgrid(orders, orders), s=4, c="w")
        axs[0].set_title("Pixel Power")
        axs[0].set_xlabel(r"$f_x$ [cycles/pixel]")
        axs[0].set_ylabel(r"$f_y$ [cycles/pixel]")
        plt.colorbar(image, ax=axs[0])

        (row, column) = np.unravel_index(np.argmax(power), power.shape)
        axs[1].plot(freq, power[row], label="$x$")
        axs[1].plot(freq, power[:, column], label="$y$")
        for edge in (-0.5, 0.5):
            axs[1].axvline(edge, c="gray", ls=":", lw=1)
        axs[1].set_title("Pixel Power along Each Axis")
        axs[1].set_xlabel("Spatial frequency [cycles/pixel]")
        axs[1].set_xlim(freq[0], freq[-1])
        axs[1].set_ylim(0, None)
        axs[1].grid("on")
        axs[1].legend()

        if should_show:
            plt.tight_layout()
            _slmsuite_plt_show(name="plot_pixel")

        return axs

    @property
    def _phase_to_lut(self):
        """Scale factor from phase in radians onto an index of :attr:`lut`."""
        return np.float64(self.lut.size / (2 * np.pi))

    def _phase2lut(self, phase):
        r"""
        Helper function to index :attr:`lut` with phase in radians, wrapping modulo
        :math:`2\pi`.
        """
        xp = self.xp
        return xp.floor(phase * self._phase_to_lut).astype(xp.int64) & (self.lut.size - 1)

    def _phase2gray(self, phase, out=None):
        r"""
        Helper function to convert an array of phases (in radians) to an array of
        :attr:`~slmsuite.hardware.slms.slm.SLM.bitresolution` -scaled and -cropped integers.
        This is used by :meth:`set_phase()`. See special cases described in :meth:`set_phase()`.
        If :attr:`lut` is set, the conversion is a lookup into the measured phase response
        rather than the ideal linear scaling.

        Parameters
        ----------
        phase : numpy.ndarray or cupy.ndarray
            Array of phases in radians.
        out : numpy.ndarray or cupy.ndarray
            Array to store integer values scaled to SLM voltage, i.e. for in-place
            operations.
            If ``None``, an appropriate array will be allocated.

        Returns
        -------
        out
        """
        xp = self.xp

        if out is None:
            out = xp.zeros(self.shape, dtype=self.dtype)

        if self.lut is not None:
            return xp.take(self.lut, self._phase2lut(phase), out=out)

        if self.phase_scaling == 1:
            # Prepare the 2pi -> integer conversion factor and convert.
            factor = self._gamma_sign * (self.bitresolution / 2 / np.pi)
            phase *= factor

            # Cast via signed integers; cupy clamps negative floats cast to unsigned.
            xp.rint(phase, out=phase)
            index = phase.astype(xp.int32)

            # Restore phase (usually self.phase) as these operations are in-place.
            phase *= 1 / factor

            # Shift by one so that phase=0 --> display=max. That way, phase will be more continuous.
            index -= 1

            # This implements modulo much faster than xp.mod().
            if self.bitresolution & (self.bitresolution - 1) == 0:
                active_bits_mask = int(self.bitresolution - 1)
                xp.bitwise_and(index, active_bits_mask, out=index)
            else:
                # Slow backup using xp.mod().
                xp.mod(index, self.bitresolution, out=index)

            # Copy and cast the data to the output (usually self.display)
            xp.copyto(out, index, casting="unsafe")
        else:
            # The bounds and truncation below are written for decreasing phase delay.
            if self._gamma_sign != -1:
                raise NotImplementedError(
                    "An SLM with increasing phase delay must use a gamma lookup table "
                    "(see set_gamma) when phase_scaling is not one."
                )

            # phase_scaling is not included in the scaling. Scale a copy, so phase keeps the data.
            factor = -(self.bitresolution * self.phase_scaling / 2 / np.pi)
            phase = phase * factor

            # Only if necessary, modulo the phase to remain within SLM bounds.
            if xp.amin(phase) <= -self.bitresolution or xp.amax(phase) > 0:
                # Minus 1 is to conform with the in-bound case.
                phase -= 1
                # xp.mod is the slowest step. It could maybe be faster if phase is converted to
                # an integer beforehand, but there is an amount of risk for overflow.
                # For instance, a standard double can represent numbers far larger than
                # even a 64 bit integer. If this optimization is implemented, take care to
                # generate checks for the conversion to long integer / etc before the final
                # conversion to dtype of uint8 or uint16.
                xp.mod(phase, self.bitresolution * self.phase_scaling, out=phase)
                phase += self.bitresolution * (1 - self.phase_scaling)

                # Set values still out of range to the maximum.
                if self.phase_scaling > 1:
                    phase[phase < 0] = self.bitresolution - 1
            else:
                # Go from negative to positive.
                phase += self.bitresolution - 1

            # Copy and cast the data to the output (usually self.display)
            xp.copyto(out, phase, casting="unsafe")

        return out

    def _gray2phase(self, gray):
        r"""
        The inverse of :meth:`_phase2gray`: the phase, in :math:`[0, 2\pi)`, that
        :meth:`_phase2gray` maps onto each grayscale level in ``gray``.

        Parameters
        ----------
        gray : numpy.ndarray or cupy.ndarray
            Integer grayscale levels.

        Returns
        -------
        numpy.ndarray or cupy.ndarray
            Float32 phase in radians, on the SLM's backend.
        """
        xp = self.xp
        if self.lut is not None:
            level_phase = self._gamma_sign * 2 * np.pi * xp.asarray(self.gamma, dtype=xp.float32)
            return xp.mod(level_phase, 2 * np.pi)[gray]

        gray = xp.asarray(gray).astype(xp.float32)
        if self.phase_scaling == 1:
            # _phase2gray shifts by one level so that phase zero lands on the top level.
            realized = (gray + 1) * (self._gamma_sign * 2 * np.pi / self.bitresolution)
        else:
            realized = (gray - (self.bitresolution - 1)) * (
                -2 * np.pi / (self.bitresolution * self.phase_scaling)
            )
        return xp.mod(realized, 2 * np.pi).astype(xp.float32)

    def _gray2field(self, gray):
        """
        The complex field which each grayscale level in ``gray`` imparts: the phase of
        :meth:`_gray2phase`, with the amplitude of :attr:`gamma_amplitude` if there is one.
        """
        xp = self.xp
        field = xp.exp(1j * self._gray2phase(gray))
        if self.gamma_amplitude is not None:
            field = field * xp.asarray(self.gamma_amplitude, dtype=xp.float32)[gray]
        return field

    def get_realized_phase(self, phase=None):
        r"""
        The phase the SLM shows for ``phase``: quantized to its :attr:`bitresolution`
        levels exactly as :meth:`set_phase` quantizes it (through :attr:`lut` when a
        gamma is set), in radians wrapped to :math:`[0, 2\pi)`.

        A 4-bit SLM realizes only 16 phases; this is what it displays, where
        :attr:`phase` is what was asked of it.

        Parameters
        ----------
        phase : array_like OR None
            Phase in radians, of any shape. Defaults to :attr:`phase`, the last phase
            written (including any wavefront correction).

        Returns
        -------
        numpy.ndarray OR cupy.ndarray
            Float32 phase in radians, on the SLM's backend.
        """
        xp = self.xp
        if phase is None and self.phase is None:
            raise ValueError("phase is undefined while hardware frame memory is displayed.")
        # A copy: _phase2gray scales its input in place.
        phase = xp.array(as_backend(self.phase if phase is None else phase, xp), dtype=xp.float32)
        gray = self._phase2gray(phase, out=xp.empty(phase.shape, dtype=self.dtype))
        return self._gray2phase(gray)

    def get_realized_field(self, phase=None):
        r"""
        The complex field the SLM imparts for ``phase``: quantized as
        :meth:`get_realized_phase` describes, each level contributing its phase with the
        amplitude of :attr:`gamma_amplitude`, if there is one.

        Parameters
        ----------
        phase : array_like OR None
            Phase in radians, of any shape. Integer data is read as grayscale levels,
            as :meth:`set_phase` displays it. Defaults to :attr:`phase`, the last phase
            written (including any wavefront correction).

        Returns
        -------
        numpy.ndarray OR cupy.ndarray
            Complex field, on the SLM's backend.
        """
        xp = self.xp
        if phase is None and self.phase is None:
            raise ValueError("phase is undefined while hardware frame memory is displayed.")
        phase = as_backend(self.phase if phase is None else phase, xp)
        if xp.issubdtype(phase.dtype, xp.integer):
            return self._gray2field(phase)
        # A copy: _phase2gray scales its input in place.
        phase = xp.array(phase, dtype=xp.float32)
        return self._gray2field(
            self._phase2gray(phase, out=xp.empty(phase.shape, dtype=self.dtype))
        )

    # Writing methods

    @abstractmethod
    def _set_phase_hw(self, display):
        """
        Low-level hardware interface to project integer data onto the SLM.
        When the user calls the :meth:`.SLM.set_phase` method of
        :class:`.SLM`, the ``phase`` argument is error-checked and processed into
        the integer array ``display`` that is passed to :meth:`_set_phase_hw()`.
        When integer data is passed to :meth:`set_phase` instead of floating point, it
        is passed directly to :meth:`_set_phase_hw()` as ``display``.
        We call this parameter ``display`` to distinguish it from the (potentially)
        floating point ``phase`` parameter of :meth:`set_phase`.

        Parameters
        ----------
        display
            Integer data to display on the SLM.
        """
        raise NotImplementedError("SLM subclasses must implement _set_phase_hw().")

    def _set_frame_hw(self, display, frame):
        """
        **(Not supported by this SLM.)**
        Low-level hardware interface to store integer data in hardware frame memory
        without displaying it. ``display`` is formatted as for :meth:`_set_phase_hw`.

        Parameters
        ----------
        display
            Integer data to store.
        frame : int
            Frame to write.
        """
        raise NotImplementedError("This SLM does not have hardware frame memory.")

    def _set_frames_hw(self, displays, frames):
        """
        Low-level hardware interface to store several frames at once. Stores them one by
        one with :meth:`_set_frame_hw`; subclasses with a faster batch upload override it.

        Parameters
        ----------
        displays : list
            Integer data to store, one array per frame.
        frames : list of int
            Frames to write.
        """
        for display, frame in zip(displays, frames):
            self._set_frame_hw(display, frame)

    def _set_phase_frame_hw(self, frame, repeat=1):
        """
        **(Not supported by this SLM.)**
        Low-level hardware interface to display frames stored by :meth:`_set_frame_hw`.
        Subclasses with hardware frame memory implement both; without :attr:`frame_memory`,
        frames are held on the host and displayed through :meth:`_set_phase_hw`. Accepts
        the ``execute``, ``block`` and other keyword arguments of the subclass's
        :meth:`_set_phase_hw`.

        Parameters
        ----------
        frame : int OR numpy.ndarray
            Frame to display and hold, or a 1D integer array of frames to play in order.
            SLMs which play no sequences raise a ``ValueError`` for an array.
        repeat : int
            Passes of ``frame``; ``0`` plays until the next write. SLMs which play no
            sequences raise a ``ValueError`` unless it is 1.
        """
        raise NotImplementedError("This SLM does not have hardware frame memory.")

    def _format_phase_hw(self, phase):
        """
        Formats the phase data for hardware-specific requirements prior to calling
        :meth:`_set_phase_hw`. By default, performs grayscale conversion via
        :meth:`_phase2gray`. Override in subclasses for custom formatting
        (e.g. converting phase to an electrode bitmap for :class:`.texasinstruments.PLM`).

        Parameters
        ----------
        phase : numpy.ndarray
             See :meth:`set_phase`.

        Returns
        -------
        numpy.ndarray
            Formatted phase data for :meth:`_set_phase_hw`.
        """
        return self._phase2gray(phase, out=self._display)

    def _gray2display(self, gray):
        """
        Helper function to send integer data to a format understood by the SLM.
        For most SLMs, this is a no-op, but for some SLMs (e.g. :class:`.texasinstruments.PLM`),
        this is a more complicated step to convert from grayscale to an electrode bitmap.
        """
        self.xp.copyto(self._display, gray)
        return self._display

    def _phase2display(self, phase, phase_correct=None):
        """
        Checks, crops, corrects and quantizes ``phase`` into :attr:`phase` and
        :attr:`display`, as :meth:`set_phase` and :meth:`set_frame` share.

        Parameters
        ----------
        phase : numpy.ndarray OR cupy.ndarray OR Hologram OR None
            See :meth:`set_phase`.
        phase_correct : bool OR None
            See :meth:`set_phase`.

        Returns
        -------
        numpy.ndarray OR cupy.ndarray
            The integer data, for :attr:`display`.
        """
        xp = self.xp

        if hasattr(phase, "get_phase"):
            phase = phase.get_phase()

        if phase is not None:
            # Move the data onto this SLM's backend; numpy cannot read GPU memory.
            phase = as_backend(phase, xp)

        if phase is not None and np.issubdtype(phase.dtype, np.integer):
            # Integer data is passed to the SLM directly, without quantizing or wrapping.
            if phase.dtype != self.dtype:
                raise TypeError(f"Unexpected integer type {phase.dtype}. Expected {self.dtype}.")
            if xp.any(phase >= self.bitresolution):
                raise TypeError(
                    f"Integer data must be within the bitdepth ({self.bitdepth}-bit) of the SLM."
                )
            if phase.shape != self.shape:
                phase = toolbox.unpad(phase, self.shape)

            display = self._gray2display(phase)

            # Record the phase that the integer data realizes.
            if self.gamma is None:
                realized = self._gray2phase(phase)
            else:
                realized = self._gamma_sign * 2 * np.pi * self.gamma[phase]
            xp.copyto(self._phase, xp.mod(realized, 2 * np.pi))
        else:
            if phase is None:
                self._phase.fill(0)
            else:
                if phase.shape != self.shape:
                    phase = toolbox.unpad(phase, self.shape)
                xp.copyto(self._phase, phase)

            if phase_correct is None:
                phase_correct = self.phase_correct
            if phase_correct and ("phase" in self.source):
                self._phase += as_backend(self._get_source_phase(), xp)

            display = self._format_phase_hw(self._phase)

        return display

    @property
    def phase(self):
        return None if self._memory_displayed else self._phase

    @phase.setter
    def phase(self, value):
        self._phase = value

    @property
    def display(self):
        return None if self._memory_displayed else self._display

    @display.setter
    def display(self, value):
        self._display = value

    @property
    def _viewer_frame(self):
        """The current phase in the gray levels that the viewer's color range spans."""
        factor = self.phase_scaling * self.bitresolution / (2 * np.pi)
        return as_numpy((self._phase * factor % self.bitresolution).astype(self.dtype))

    def set_amplitude(self, amplitude, **kwargs):
        r"""
        Displays an amplitude, as an imaging system which does not resolve the pixels
        sees it.

        A phase SLM displays a checkerboard of phase :math:`\pm\arccos a`, which leaves
        the amplitude :math:`a` undiffracted and sends the rest outside of the aperture
        of the imaging system. An SLM with a :attr:`gamma_amplitude` of off and on
        displays the mask of :meth:`~slmsuite.holography.toolbox.binarize`.

        Parameters
        ----------
        amplitude : array_like OR NearfieldHologram
            Amplitude in :math:`[0, 1]` for each pixel, of shape :attr:`shape`, or a
            :class:`~slmsuite.holography.algorithms.NearfieldHologram` to take it from.
        **kwargs
            Passed to :meth:`set_phase`.

        Raises
        ------
        NotImplementedError
            If there are more than two levels with a :attr:`gamma_amplitude`.
        """
        if hasattr(amplitude, "get_amplitude"):
            amplitude = amplitude.get_amplitude()
        amplitude = np.clip(as_numpy(amplitude), 0, 1)

        if self.gamma_amplitude is None:
            (y, x) = np.indices(self.shape)
            pattern = (np.arccos(amplitude) * (1 - 2 * ((x + y) % 2))).astype(np.float32)
        elif self.bitresolution == 2:
            pattern = toolbox.binarize(amplitude=amplitude).astype(self.dtype)
        else:
            raise NotImplementedError("Amplitudes are only encoded onto two levels.")

        return self.set_phase(pattern, **kwargs)

    def set_phase(
        self,
        phase=None,
        phase_correct: bool | None = None,
        settle: bool | float | None = None,
        execute: bool | None = None,
        block: bool | None = None,
        frame=None,
        repeat: int = 1,
        **kwargs,
    ):
        r"""
        Checks, cleans, and adds to data, then sends the data to the SLM and
        potentially waits for ``settle_time_s`` seconds. This method calls the
        SLM-specific private method :meth:`_format_phase_hw()` (if implemented)
        to format the phase data before calling :meth:`_set_phase_hw()` which
        transfers the data to the SLM. With ``frame`` given instead of data, frames
        stored by :meth:`set_frame` are displayed.

        Warning
        ~~~~~~~
        Subclasses implementing vendor-specific software *should not* overwrite this
        method. Subclasses *should* overwrite :meth:`_set_phase_hw()` (and
        :meth:`_format_phase_hw()` if required) instead.

        Caution
        ~~~~~~~
        The sign on ``phase`` is flipped before converting to integer data.
        This is to convert between the 'increasing value ==> increasing voltage
        (= decreasing phase delay)' convention in most SLMs and
        :mod:`slmsuite`'s 'increasing value ==> increasing phase delay'
        convention. As a result, zero phase will appear entirely white (255 for
        an 8-bit SLM), and increasing phase will darken the displayed pattern.
        If integer data is passed, this data is displayed directly and the sign
        is *not* flipped.

        Important
        ~~~~~~~~~
        The user does not need to wrap (e.g. ``numpy.mod(data, 2*numpy.pi)``)
        the passed phase data, unless they are pre-caching data
        for speed (see below). :meth:`.set_phase()` uses optimized routines to
        wrap the phase (see the private method :meth:`_phase2gray()`). When a
        measured phase response is loaded with :meth:`set_gamma()`, phase is
        instead wrapped and converted by lookup into :attr:`lut`. Otherwise,
        which routine is used depends on :attr:`phase_scaling`:

        -  :attr:`phase_scaling` is one.
            Fast bitwise integer modulo is used. Much faster than the other
            routines which depend on :meth:`numpy.mod()`.

        -  :attr:`phase_scaling` is less than one.
            In this case, the SLM has **more phase tuning range** than
            necessary. If the data is within the SLM range ``[0,
            2*pi/phase_scaling]``, then the data is passed directly. Otherwise,
            the data is wrapped by :math:`2\pi` using the very slow
            :meth:`numpy.mod()`. Try to avoid this in applications where speed
            is important.

        -  :attr:`phase_scaling` is more than one.
            In this case, the SLM has **less phase tuning range** than
            necessary. Processed the same way as the :attr:`phase_scaling` is
            less than one case, with the important exception that phases (after
            wrapping) between ``2*pi/phase_scaling`` and ``2*pi`` are set to
            zero. For instance, a sawtooth blaze would be truncated at the
            tips.

        Caution
        ~~~~~~~
        With :attr:`phase_scaling` equal to one, phase is rounded to the nearest
        level. Otherwise, the scaled data is truncated to integers by ``np.copyto``,
        and with a :attr:`lut`, phase is floored onto one of its entries. Where this
        matters, pass integer data to :meth:`set_phase()` directly.

        Parameters
        ----------
        phase : numpy.ndarray OR cupy.ndarray OR
                slmsuite.holography.algorithms.Hologram OR None
            Phase data to display, in radians, unless the passed
            data is of integer type and the data is applied directly.

            -  If ``None`` (the default) is passed to :meth:`.set_phase()`, data is zeroed.
            -  If a :class:`~slmsuite.holography.algorithms.Hologram` is passed,
               the phase is grabbed from
               :meth:`~slmsuite.holography.algorithms.Hologram.get_phase()`.
            -  If the array has a larger shape than the SLM shape, then the data is
               cropped to size in a centered manner
               (:meth:`~slmsuite.holography.toolbox.unpad`).
            -  If integer data is passed with the same type as :attr:`display`
               (``np.uint8`` for <=8-bit SLMs, ``np.uint16`` otherwise),
               then this data is **directly** passed to the
               SLM, without going through the "phase delay to grayscale" conversion
               defined in the private method :meth:`_phase2gray`. In this situation,
               ``phase_correct`` is **ignored**.
               This is error-checked such that bits with greater significance than the
               bitdepth of the SLM are zero (e.g. the final 6 bits of 16 bit data for a
               10-bit SLM). Integer data with type different from :attr:`display` leads
               to a TypeError.

            Usually, an **exact** stored copy of the data passed by the user
            under ``phase`` is stored in the attribute :attr:`phase`. When
            :attr:`phase_scaling` is one and no :attr:`lut` is set, this copy is
            rounded to a whole number of levels. If the data was cropped, then the
            cropped data is stored, etc. If integer data was passed, the equivalent
            floating point phase is computed and stored in the attribute :attr:`phase`.
        phase_correct : bool OR None
            Whether to add wavefront correction to the pattern. This correction
            is stored in
            :attr:`~slmsuite.hardware.slms.slm.SLM.source` ``["phase"]``. If
            ``None``, defaults to :attr:`phase_correct` (which defaults to
            ``True``).
        settle : bool OR float OR None
            Whether to sleep for
            :attr:`~slmsuite.hardware.slms.slm.SLM.settle_time_s`, or any number (integers
            included) of seconds to sleep instead. If ``None``, defaults to :attr:`settle`
            (which defaults to ``False``).
            If ``block=False``, this parameter is ignored.
        execute : bool OR None
            Whether to actually send the image to the SLM. Most SLMs do not
            support this feature, and will error if ``execute`` is not
            ``None``. Otherwise, ``None`` must default to ``True``. Use case:
            if ``execute=False`` and ``block=True``, only the block is enforced
            and no new data is written.

            Important
            ~~~~~~~~~
            New phase/display data is always
            calculated regardless of the value of ``execute``, unless ``frame`` is given.
        block : bool OR None
            Some SLM subclasses support non-blocking writes that are triggered
            externally. This parameter will determine whether to block the
            thread until the image is fully written. Most SLMs do not support
            this feature, and will error if ``block`` is not ``None``.
            Otherwise, ``None`` must default to ``True``. Use case: if
            ``execute=True`` and ``block=False``, the write is non-blocking.
        frame : int OR array_like of int OR None
            Frame, or 1D sequence of frames, stored by :meth:`set_frame` to display in
            place of ``phase``. A sequence plays in order,
            each frame for the frame time (:meth:`set_frametime`); the last frame is
            held. SLMs which play no sequences accept only an ``int``.
        repeat : int
            Passes through ``frame``; ``0`` loops until the next :meth:`set_phase`.
            Applies only with ``frame``, on SLMs which play sequences.
        **kwargs
            Passed to the SLM in case the subclass needs to do something
            special. For instance, some SLMs support a ``timeout`` parameter
            that determines how long to wait for the SLM commands to execute
            before raising an error.

        Returns
        -------
        numpy.ndarray OR cupy.ndarray OR None
           :attr:`~slmsuite.hardware.slms.slm.SLM.display`: the integer data sent to the
           SLM, or ``None`` while hardware frame memory is displayed.

        Raises
        ------
        TypeError
            If integer data is incompatible with the bitdepth or if the passed
            phase is otherwise incompatible (not a 2D array or smaller than the
            SLM shape, etc).
        ValueError
            If ``execute`` or ``block`` is given to an SLM that does not support it,
            ``frame`` is given with ``phase`` or ``phase_correct`` or is not integers, or
            a sequence or ``repeat`` is given to an SLM which displays one stored frame at
            a time.
        IndexError
            If ``frame`` is outside the frame memory or, for frames held on the host, was
            never stored.
        """
        # Parse execute and block arguments.
        if execute is not None:
            if self._set_phase_hw_execute:
                kwargs["execute"] = bool(execute)
            else:
                raise ValueError("This SLM does not support the execute argument in set_phase.")

        if block is None:
            block = True
        else:
            if self._set_phase_hw_block:
                kwargs["block"] = bool(block)
            else:
                raise ValueError("This SLM does not support the block argument in set_phase.")

        # Write!
        repeat = operator.index(repeat)
        if frame is None:
            if repeat != 1:
                raise ValueError("repeat applies to displaying stored frames (frame=...).")
            self._display = self._phase2display(phase, phase_correct)
            self._set_phase_hw(self._display, **kwargs)
            self._memory_displayed = False
        else:
            if phase is not None or phase_correct is not None:
                raise ValueError("phase and phase_correct belong to set_frame, not frame=.")
            if repeat < 0:
                raise ValueError(f"repeat must be non-negative; got {repeat}.")
            frame = np.array(frame)
            if frame.ndim > 1 or frame.size == 0 or not np.issubdtype(frame.dtype, np.integer):
                raise ValueError("frame must be an int or a non-empty 1D sequence of ints.")
            count = self.frame_count
            if np.any(frame < 0) or (count is not None and np.any(frame >= count)):
                raise IndexError(
                    f"Frames {frame.min()}..{frame.max()} are outside the frame memory"
                    + ("." if count is None else f" of {count} frames.")
                )
            if frame.ndim == 0:
                frame = int(frame)

            if self.frame_memory:
                self._set_phase_frame_hw(frame, repeat, **kwargs)
                self._memory_displayed = True
            else:
                if repeat != 1 or np.ndim(frame):
                    raise ValueError("This SLM displays one stored frame at a time.")
                if frame not in self._frames:
                    raise IndexError(f"Frame {frame} has not been stored.")
                (stored_phase, stored_display) = self._frames[frame]
                self.xp.copyto(self._phase, stored_phase)
                self.xp.copyto(self._display, stored_display)
                self._set_phase_hw(self._display, **kwargs)
                self._memory_displayed = False

        # For accurate settle, reset the time to be after the data has actually been sent to the SLM.
        t0 = time.perf_counter()

        # Maybe some of that time will be spent rendering the data in the viewer...
        if not self._memory_displayed and self.viewer is not None:
            self.viewer.render(self._viewer_frame)

        # Optional delay.
        if settle is None:
            settle = self.settle
        if block and settle:
            if isinstance(settle, (bool, np.bool_)):
                settle = self.settle_time_s
            time_elapsed = time.perf_counter() - t0
            time_remaining = float(settle) - time_elapsed
            if time_remaining > 0:
                time.sleep(time_remaining)

        return self.display

    def write(
        self,
        phase,
        phase_correct=True,
        settle=False,
        **kwargs,
    ):
        """Backwards-compatibility alias for :meth:`set_phase()`."""
        warnings.warn(
            "The backwards-compatible alias SLM.write will be deprecated "
            "in favor of SLM.set_phase in a future release."
        )

        return self.set_phase(phase, phase_correct, settle, **kwargs)

    def set_frame(self, frame, phase, phase_correct=None):
        """
        Stores phase patterns in the SLM's frame memory without displaying them.
        Each ``phase`` is checked, cropped, corrected and quantized exactly as
        :meth:`set_phase` would display it, so :meth:`set_phase` with ``frame=frame``
        later shows the same pattern. What is displayed does not change.
        SLMs without hardware frame memory hold the frames on the host.

        Parameters
        ----------
        frame : int OR array_like of int
            Frame to write, below :attr:`frame_count`, or a 1D sequence of frames.
        phase : numpy.ndarray OR cupy.ndarray OR Hologram OR None
            See :meth:`set_phase`. With a sequence of frames, a stack or sequence of one
            such pattern per frame.
        phase_correct : bool OR None
            See :meth:`set_phase`.

        Raises
        ------
        ValueError
            If a sequence of frames is not given one pattern per frame.
        IndexError
            If ``frame`` is outside the frame memory.
        """
        if np.ndim(frame) == 0:
            (frames, phases) = ([operator.index(frame)], [phase])
        else:
            (frames, phases) = ([operator.index(f) for f in frame], phase)
            if phases is None or len(phases) != len(frames):
                raise ValueError("A sequence of frames takes one phase pattern per frame.")
        count = self.frame_count
        if min(frames) < 0 or (count is not None and max(frames) >= count):
            raise IndexError(
                f"Frames {min(frames)}..{max(frames)} are outside the frame memory"
                + ("." if count is None else f" of {count} frames.")
            )

        # Process into fresh buffers, leaving what is displayed in phase and display.
        held = (self._phase, self._display)
        stored = []
        try:
            for phase in phases:
                if not (stored and self.frame_memory):  # Hardware memory keeps no phase.
                    self._phase = self.xp.empty_like(held[0])
                self._display = self.xp.zeros_like(held[1])  # Formatters may skip a margin.
                display = self._phase2display(phase, phase_correct)
                stored.append((self._phase, display))
        finally:
            (self._phase, self._display) = held

        if self.frame_memory:
            self._set_frames_hw([display for (_, display) in stored], frames)
        else:
            self._frames.update(zip(frames, stored))

    # File saving methods

    def save_phase(self, path=".", name=None):
        """
        Saves :attr:`~slmsuite.hardware.slms.slm.SLM.phase` and
        :attr:`~slmsuite.hardware.slms.slm.SLM.display`
        to a file like ``"path/name_id.h5"``.

        Parameters
        ----------
        path : str
            Path to directory to save in. Default is current directory.
        name : str OR None
            Name of the save file. If ``None``, will use :attr:`name` + ``'_phase'``.

        Returns
        -------
        str
            The file path that the phase was saved to.
        """
        if name is None:
            name = self.name + "_phase"
        if self.phase is None:
            raise ValueError("phase is undefined while hardware frame memory is displayed.")
        file_path = generate_path(path, name, extension="h5")
        save_h5(
            file_path,
            {
                "__version__": __version__,
                "phase": self.phase,
                "display": self.display,
            },
        )

        self.logger.info("Saved phase to '%s'.", file_path)

        return file_path

    def load_phase(self, file_path=None, settle=False):
        """
        Loads :attr:`~slmsuite.hardware.slms.slm.SLM.display`
        from a file and writes to the SLM. Logs a warning if the stored
        :attr:`~slmsuite.hardware.slms.slm.SLM.phase` does not reproduce the stored display.

        Parameters
        ----------
        file_path : str OR None
            Full path to the phase file. If ``None``, will
            search the current directory for a file with a name like
            :attr:`name` + ``'_phase'``.
        settle : bool OR float
            Whether to sleep for :attr:`~slmsuite.hardware.slms.slm.SLM.settle_time_s`, or any
            number (integers included) of seconds to sleep instead.

        Returns
        -------
        str
            The file path that the phase was loaded from.

        Raises
        ------
        FileNotFoundError
            If a file is not found.
        """
        if file_path is None:
            path = os.path.abspath(".")
            name = self.name + "_phase"
            file_path = latest_path(path, name, extension="h5")
            if file_path is None:
                raise FileNotFoundError(
                    f"Unable to find a phase file like\n{os.path.join(path, name)}"
                )

        data = load_h5(file_path)

        display = self.xp.asarray(data["display"])
        self._phase = self.xp.asarray(data["phase"], dtype=np.float32)

        self._set_phase_hw(display)
        self._memory_displayed = False

        self.logger.info("Loaded phase from '%s'.", file_path)

        # Verify the file's display against one recomputed from its phase.
        if not self.xp.all(self.xp.isclose(display, self._format_phase_hw(self._phase))):
            self.logger.warning("Integer data in 'display' does not match 'phase' for this SLM.")

        self._display = display

        # Optional delay.
        if settle:
            if isinstance(settle, (bool, np.bool_)):
                settle = self.settle_time_s
            if float(settle) > 0:
                time.sleep(float(settle))

        return file_path

    # Triggering

    def set_input_trigger(self, on: bool = False):
        r"""
        **(Not supported by this SLM.)**
        Configures the input trigger of the SLM, where an external electronic signal can
        synchronize the time at which the SLM updates its display.

        Parameters
        ----------
        on : bool
            Subclasses *must* support a boolean configuration argument, but can
            also accept other datatypes or parameters as needed.
        """
        raise NotImplementedError("This SLM does not support input triggering.")

    def set_output_trigger(self, on: bool = False):
        r"""
        **(Not supported by this SLM.)**
        Configures the output trigger of the SLM, where the SLM can send an electronic
        signal upon updating its display.

        Parameters
        ----------
        on : bool
            Subclasses *must* support a boolean configuration argument, but can
            also accept other datatypes or parameters as needed.
        """
        raise NotImplementedError("This SLM does not support output triggering.")

    # Frame timing

    def set_frametime(self, frametime_s):
        """
        **(Not supported by this SLM.)**
        Sets the time that each frame of a stored sequence is displayed for; see
        :meth:`set_phase` with ``frame=``.

        Parameters
        ----------
        frametime_s : float
            Frame time in seconds. The hardware rounds it to its clock.

        Returns
        -------
        float
            The resulting frame time in seconds, from :meth:`get_frametime`.
        """
        raise NotImplementedError("This SLM does not support frame timing.")

    def get_frametime(self):
        """
        **(Not supported by this SLM.)**
        Reads the frame time of stored sequences from the hardware.

        Returns
        -------
        float
            Frame time in seconds.
        """
        raise NotImplementedError("This SLM does not support frame timing.")

    def set_framerate(self, framerate_hz):
        """
        Sets the frame time of stored sequences as a rate; see :meth:`set_frametime`.

        Parameters
        ----------
        framerate_hz : float
            Frames per second.

        Returns
        -------
        float
            The resulting frame rate in hertz.
        """
        return 1 / self.set_frametime(1 / framerate_hz)

    def get_framerate(self):
        """
        Reads the frame rate of stored sequences in hertz; see :meth:`get_frametime`.
        """
        return 1 / self.get_frametime()

    # Segmentation

    def segment(
        self,
        shape,
    ):
        """
        Splits the area of the SLM into a number of segments.

        Parameters
        ----------
        shape : int OR (int, int)
            Segmentation pattern in ``(rows, columns)``.
            If a single integer is passed, this is assumed to be the number of columns,
            i.e. ``(1, shape)``.
        """
        # Parse shape
        if np.isscalar(shape):
            shape = int(np.rint(shape))
            shape = (1, shape)

        shape = toolbox.format_shape(shape)

        # Get width and height of segments in pixels.
        h, w = segment_shape = [s // p for s, p in zip(self.shape, shape)]

        # Shift the grid so that extra area is on the edges.
        y0, x0 = [((s - p * sp) // 2) for s, p, sp in zip(self.shape, shape, segment_shape)]

        # Import here to avoid circular imports.
        from slmsuite.hardware.slms.segmented import SegmentedSLM

        # Now make all the children and return.
        children = []

        for xi in range(shape[1]):
            for yi in range(shape[0]):
                x = x0 + xi * w
                y = y0 + yi * h

                # The last SLM should handle updates by default.
                child = SegmentedSLM(
                    parent=self,
                    window=(x, w, y, h),
                    name=f"{self.name}_segment_{x}_{y}",
                    refresh=(xi == shape[1] - 1 and yi == shape[0] - 1),
                )

                children.append(child)

        return children

    # Source and calibration methods

    def set_source_analytic(
        self, fit_function="gaussian2d", units="norm", phase_offset=0, sim=False, **kwargs
    ):
        """
        In the absence of a proper wavefront calibration, sets
        :attr:`~slmsuite.hardware.slms.slm.SLM.source` amplitude and phase using a
        ``fit_function`` from :mod:`~slmsuite.holography.analysis.fitfunctions`.

        Note
        ~~~~
        :class:`~slmsuite.hardware.cameraslms.FourierSLM` includes
        capabilities for wavefront calibration via
        :meth:`~slmsuite.hardware.cameraslms.FourierSLM.wavefront_calibrate`.
        This process also measures the amplitude of the source on the SLM
        and stores this in :attr:`source`. :attr:`source` keywords
        are also used for better refinement of holograms during numerical
        optimization. If unable to run
        :meth:`~slmsuite.hardware.cameraslms.FourierSLM.wavefront_calibrate`,
        this method allows the user to set an approximation of the complex source.

        Parameters
        ----------
        fit_function : str OR lambda
            Function name from :mod:`~slmsuite.holography.analysis.fitfunctions` used to set the
            source profile. The function can also be passed directly.
            Defaults to ``"gaussian2d"``.
        units : str in {"norm", "frac", "nm", "um", "mm", "m"}
            Units for the :math:`(x,y)` grid passed to ``fit_function``: ``"norm"``
            (normalized to wavelengths), ``"frac"`` (each axis divided by the full extent of
            the SLM along it, so the grid spans :math:`[-1/2, 1/2]`), or a physical length.
            A ``"frac"`` radius here is thus a fraction of the full extent, which is where
            :meth:`set_aperture` places the pupil for the same ``"frac"`` ``radius``.
        phase_offset : float OR numpy.ndarray OR cupy.ndarray
            Additional phase (of shape :attr:`shape`) added to :attr:`source`.
        sim : bool
            Sets the simulated source distribution if ``True`` or the approximate
            experimental source distribution (in absence of wavefront calibration)
            if ``False``.
        **kwargs
            Arguments passed to ``fit_function`` in addition to the SLM grid in the
            requested ``units``. If the ``fit_function`` is ``"gaussian2d"`` and no
            keyword arguments have been passed, the radius defaults to a quarter of the
            smaller of the two SLM dimensions.

        Returns
        -------
        dict
            :attr:`~slmsuite.hardware.slms.slm.SLM.source`.
        """
        # The fit functions are host-only (numpy rejects device arrays), so evaluate
        # on the host grid and move the result onto this SLM's backend at the end.
        grid = [as_numpy(g) for g in self.grid]

        # Wavelength normalized
        if units == "norm":
            scaling = (1, 1)
        # Fractions of the display
        elif units == "frac":
            scaling = [g.max() - g.min() for g in grid]
        # Physical units
        else:
            if units in toolbox.LENGTH_FACTORS:
                factor = toolbox.LENGTH_FACTORS[units]
            else:
                raise RuntimeError(f"Did not recognize units '{units}'")
            scaling = [factor / self.wav_um, factor / self.wav_um]

        xy = [g / s for g, s in zip(grid, scaling)]

        if len(kwargs) == 0 and isinstance(fit_function, str) and fit_function == "gaussian2d":
            w = np.min([np.amax(xy[0]), np.amax(xy[1])]) / 2
            kwargs = {"x0": 0, "y0": 0, "a": 1, "c": 0, "wx": w, "wy": w}

        if isinstance(fit_function, str):
            fit_function = getattr(fitfunctions, fit_function)

        source = fit_function(xy, **kwargs)

        # The fit ran on the host, so phase_offset joins it there
        self.source["amplitude_sim" if sim else "amplitude"] = np.abs(source)
        self.source["phase_sim" if sim else "phase"] = np.angle(source) + as_numpy(phase_offset)

        return self.source

    def _center_pix_to_norm(self, center_pix):
        """Convert a ``(x, y)`` pixel coordinate to the grid's normalized units."""
        center_pix = np.array(center_pix, dtype=float).ravel()
        return self.pitch * (center_pix - (np.flip(self.shape) - 1) / 2.0)

    def _fit_source_radius(self, power, method):
        """
        The ``(x, y)`` pixel center and the ``(x, y)`` :math:`1/e` field-amplitude radius, in
        the grid's normalized units, of a source ``power`` distribution. Analyzed by moment
        calculations (``"moments"``, faster) or by a least-squares Gaussian ``"fit"`` (more
        accurate).
        """
        if method == "fit":
            # The fit is on the amplitude; gaussian2d depends on the widths only through
            # their squares, so drop the sign.
            result = analysis.image_fit(np.sqrt(power), plot=False)
            center = np.array([result[0, 1], result[0, 2]])
            radius = np.sqrt(2) * np.abs(np.array([result[0, 5], result[0, 6]]))
        elif method == "moments":
            center = analysis.image_positions(power)
            radius = np.sqrt(4 * analysis.image_variances(power, centers=center)[:2])
        else:
            raise ValueError(f"method '{method}' not recognized; use 'moments' or 'fit'.")

        # Both return coordinates relative to the image center, which analysis.image_moment
        # defines as (N - 1) / 2 (matching the SLM grid and _center_pix_to_norm). Use the
        # same convention to recover absolute pixels.
        center_pix = np.squeeze(center) + (np.flip(self.shape) - 1) / 2.0

        return (center_pix, self.pitch * np.squeeze(radius))

    def _length_to_norm(self, length, units):
        """
        Convert a ``length`` or ``(x, y)`` pair in ``units`` to the grid's normalized units.
        A scalar in ``"pix"`` counts pixel widths; a pair counts pixels along each axis.
        ``units`` is one of ``"norm"``, ``"frac"``, ``"pix"``, or a key of
        :attr:`~slmsuite.holography.toolbox.LENGTH_FACTORS`.
        """
        if units == "norm":
            factor = 1.0
        elif units == "frac":
            # Fraction of the half-extent (the smaller of the two half-dimensions).
            # Reduce on the grid's own backend, then compare as Python floats: numpy
            # cannot reduce over a list of device scalars.
            xp = self.xp
            factor = min(
                float(xp.nanmax(self._grid_base[0])),
                float(xp.nanmax(self._grid_base[1])),
            )
        elif units == "pix":
            factor = self.pitch if np.size(length) == 2 else self.pitch[0]
        elif units in toolbox.LENGTH_FACTORS:
            factor = toolbox.LENGTH_FACTORS[units] / self.wav_um
        else:
            raise RuntimeError(f"Did not recognize units '{units}'")
        return np.asarray(length, dtype=float) * factor

    def set_aperture(self, spec=None, *, radius=None, center=None, units="norm"):
        r"""
        Sets the SLM's :attr:`aperture` which defines the working
        coordinate frame (:attr:`grid` centering), the Zernike lateral scaling
        (:attr:`zernike_scaling`), the in-use mask (:attr:`aperture_mask`), and the
        effective (masked) source amplitude and phase.

        Setting an aperture **always** applies it to the source amplitude and phase: the
        region outside the aperture is masked off everywhere the source is used (e.g.
        holography, :meth:`set_phase`'s wavefront correction). The default aperture
        (``"cropped"``) circumscribes the whole grid and so masks nothing.

        Parameters
        ----------
        spec : :class:`~slmsuite.holography.toolbox.Aperture` OR spec OR None
            The aperture shape/scaling, as accepted by
            :class:`~slmsuite.holography.toolbox.Aperture`
            (``"circular"`` / ``"elliptical"`` / ``"cropped"`` / ``float`` /
            ``(float, float)`` / an :class:`~slmsuite.holography.toolbox.Aperture`).
            Mutually exclusive with ``radius``. If both ``spec`` and ``radius`` are
            ``None``, the current aperture's spec is kept.
        radius : float OR (float, float) OR None
            Shorthand for a circular aperture of the given source (:math:`1/e`) radius, or
            an elliptical one for an ``(x, y)`` pair,
            interpreted in ``units`` and stored as :attr:`source_radius`. The
            aperture/pupil itself extends to twice this radius (the lateral scaling is
            :math:`1 / (2\,r)`). Passing a new ``spec`` instead drops any stored source
            radius, so :attr:`source_radius` is again derived from the aperture.
        center : (float, float) OR None
            The ``(x, y)`` pixel the aperture is centered on. ``None`` (the default)
            centers the aperture on the geometric center of the SLM.
        units : str
            Units for ``radius``: ``"norm"`` (normalized to wavelengths, the default),
            ``"frac"`` (fraction of the smaller half-extent of the SLM), ``"pix"`` (pixel
            widths for a scalar, as :meth:`~slmsuite.holography.analysis.image_aperture_fit()`
            returns; pixels along each axis for a pair), or a physical length (``"um"``,
            ``"mm"``, ...).
            As the pupil extends to twice ``radius``, a ``"frac"`` ``radius`` puts the pupil
            at that fraction of the full extent of the shorter axis, as in
            :meth:`set_source_analytic`.

        Returns
        -------
        :class:`~slmsuite.holography.toolbox.Aperture`
            The new :attr:`aperture`.
        """
        source_radius = None
        if radius is not None:
            if spec is not None:
                raise ValueError("Provide either spec or radius, not both.")
            source_radius = np.full(2, np.ravel(self._length_to_norm(radius, units)))
            spec = 1.0 / (2.0 * source_radius)
            spec = float(spec[0]) if spec[0] == spec[1] else tuple(spec)

        # An Aperture may be passed directly; take its spec, and its (already
        # normalized) center unless an explicit pixel ``center`` overrides it.
        spec_center_norm = None
        if isinstance(spec, toolbox.Aperture):
            spec_center_norm = spec.center
            spec = spec.spec

        if spec is None:
            # Keeping the current shape keeps its source radius too.
            spec = self.aperture.spec
            source_radius = self._source_radius

        center_norm = spec_center_norm if center is None else self._center_pix_to_norm(center)

        self.aperture = toolbox.Aperture(self._grid_base, spec, center=center_norm)
        self._source_radius = source_radius
        self._grid = None
        return self.aperture

    def fit_aperture(self, method="moments", edge_level=0.1):
        r"""
        Fits the SLM's :attr:`aperture` to the measured source amplitude distribution in
        :attr:`source` ``["amplitude"]``.

        Two radii are fit independently:

        -   The circular aperture (pupil), which sets :attr:`aperture_mask` and
            :attr:`zernike_scaling`, is fit to the **rolloff** of the measured source power
            with :meth:`~slmsuite.holography.analysis.image_aperture_fit()`: its center is
            that of the circle which best fits the edge where the power falls off, and its
            radius is where the power has fallen to ``edge_level``. The circle is physical,
            an ellipse in the pixels of a rectangular-pixel SLM. Unlike the power
            centroid, this is not pulled toward bright regions inside the aperture, and edges
            which do not belong to the circle (such as a straight clip) are rejected.
        -   The :attr:`source_radius`: the :math:`1/e` field-amplitude radius
            (:math:`1/e^2` in intensity) of the measured amplitude, analyzed via
            ``"moments"`` or least-squares ``"fit"``.

        If no rolloff is found (for instance, for an unclipped Gaussian beam), the aperture
        is instead centered by ``method``, and the pupil is placed where a Gaussian's power
        falls to ``edge_level`` of its peak (:math:`\sqrt{\ln(1 / \text{edge\_level}) / 2}`
        source radii, :math:`\approx 1.07` for the default). A clip where the power has
        already fallen below about a tenth of its peak (for a Gaussian, beyond about 1.1
        source radii) is not found as a rolloff; set such an aperture with
        :meth:`set_aperture` instead.

        If no source amplitude has been measured, the aperture is set to a circular
        aperture of source radius equal to a quarter of the smallest SLM extent.

        Parameters
        ----------
        method : str {"fit", "moments"}
            Whether to use moment calculations (``"moments"``, faster) or a least-squares
            ``"fit"`` (more accurate) to determine the source radius, and the center when no
            rolloff is found.
        edge_level : float
            Where on the rolloff to place the pupil edge, as a fraction in :math:`(0, 1)` of
            the way from the background to the power inside the aperture. Smaller values give
            a larger pupil which includes more of the rolloff; values near :math:`0.5` place it
            near the steepest descent. The center does not depend on ``edge_level``.

        Returns
        -------
        :class:`~slmsuite.holography.toolbox.Aperture`
            The fitted :attr:`aperture`.
        """
        if not 0 < edge_level < 1:
            raise ValueError(f"edge_level must be in (0, 1); got {edge_level}.")

        if "amplitude" not in self.source:
            # No measured amplitude: guess a circular aperture from the grid extent.
            radius_norm = np.full(2, 0.25 * float(np.min(np.flip(self.shape) * self.pitch)))
            (center_norm, pupil_norm) = (None, 2.0 * radius_norm[0])
        else:
            power = np.square(np.abs(as_numpy(self.source["amplitude"])), dtype=float)
            (center_pix, radius_norm) = self._fit_source_radius(power, method)

            # Fit the pupil to the rolloff of the source power, not its centroid, which
            # bright regions inside the aperture pull off center.
            rolloff = analysis.image_aperture_fit(
                power,
                edge_level=edge_level,
                aspect=self.pixel_aspect,
            )

            if rolloff is None:
                # With no edge, place the pupil where a Gaussian's power falls to edge_level.
                center_norm = self._center_pix_to_norm(center_pix)
                pupil_norm = float(np.sqrt(np.log(1 / edge_level) / 2 * np.prod(radius_norm)))
            else:
                (edge_center, edge_radius) = rolloff
                center_norm = self._center_pix_to_norm(edge_center)
                pupil_norm = float(edge_radius * self.pitch[0])

        for name, radius in (("source", radius_norm), ("aperture", pupil_norm)):
            if not np.all(np.isfinite(radius)) or np.any(radius <= 0):
                raise RuntimeError(
                    f"fit_aperture found a degenerate {name} radius ({radius}); the "
                    "measured source amplitude carries no usable signal."
                )

        self.aperture = toolbox.Aperture(self._grid_base, 1.0 / pupil_norm, center=center_norm)
        self._source_radius = radius_norm
        self._grid = None
        return self.aperture

    def fit_source_amplitude(self, method="moments", extent_threshold=0.1, force=True):
        """
        Deprecated. Forwards to :meth:`fit_aperture`; ``extent_threshold`` and ``force``
        are ignored.
        """
        warnings.warn(
            "fit_source_amplitude is deprecated in favor of fit_aperture and "
            "will be removed in a future release."
        )
        self.fit_aperture(method=method)

    def _get_source_amplitude(self):
        """
        The effective source amplitude: the measured amplitude (or unity if unmeasured)
        masked by the :attr:`aperture`.
        """
        if self.source.get("amplitude") is not None:
            amp = self.source["amplitude"]
            if not self.aperture.crops:
                # No cropping: skip the all-True mask multiply. Copy so callers may
                # mutate the result without corrupting self.source["amplitude"].
                return amp.copy()
        else:
            amp = self.xp.ones(self.shape)
            if not self.aperture.crops:
                return amp  # Already a fresh, independent array.
        return amp * as_backend(self.aperture_mask, get_array_module(amp))

    def _get_source_phase(self):
        """
        The effective source phase: the measured phase (or zero if unmeasured) masked by
        the :attr:`aperture`.
        """
        if self.source.get("phase") is not None:
            phase = self.source["phase"]
            if not self.aperture.crops:
                # No cropping: skip the all-True mask multiply. Copy so callers may
                # mutate the result without corrupting self.source["phase"].
                return phase.copy()
        else:
            phase = self.xp.zeros(self.shape)
            if not self.aperture.crops:
                return phase  # Already a fresh, independent array.
        return phase * as_backend(self.aperture_mask, get_array_module(phase))

    def _get_source_blaze(self, sim=False):
        r"""
        The tilt of the source wavefront as a ``"kxy"`` vector: the mean phase gradient
        between neighboring pixels, weighted by their amplitudes.

        Parameters
        ----------
        sim : bool
            Whether to read the simulated wavefront (``"amplitude_sim"``, ``"phase_sim"``)
            in place of the measured correction.

        Returns
        -------
        numpy.ndarray
            ``(x, y)`` tilt.
        """
        # The measured source is masked by the aperture, so the cache is built for one.
        (aperture, blaze) = self._source_blaze.get(sim, (None, None))
        if blaze is not None and (sim or aperture is self.aperture):
            return blaze

        if sim:
            (amp, phase) = (self.source["amplitude_sim"], self.source["phase_sim"])
        elif self.source.get("phase") is None:
            (amp, phase) = (None, None)
        else:
            (amp, phase) = (self._get_source_amplitude(), self._get_source_phase())

        if phase is None:
            blaze = np.zeros(2)
        else:
            xp = self.xp
            field = (amp * xp.exp(1j * phase)).astype(xp.complex64)
            steps = xp.stack(
                (
                    xp.vdot(field[:, :-1], field[:, 1:]),
                    xp.vdot(field[:-1], field[1:]),
                )
            )
            blaze = as_numpy(xp.angle(steps)).astype(float) / (2 * np.pi * self.pitch)

        self._source_blaze[sim] = (self.aperture, blaze)
        return blaze

    def plot_source(self, source=None, sim=False, power=False, aperture=True):
        """
        Plots measured or simulated amplitude and phase distribution
        of the SLM illumination. Also plots the rsquared goodness of fit value if available.
        Pixels are drawn at their physical aspect ratio.

        Parameters
        ----------
        source : dict OR None
            The data to plot. If ``None``, uses :attr:`source`.
        sim : bool
            Plots the simulated source distribution if ``True`` or the measured
            source distribution if ``False``.
        power : bool
            If ``True``, plot the power (amplitude squared) instead of the amplitude.
        aperture : bool
            If ``True`` (default), overlay the current :attr:`aperture` (when it crops the
            SLM) on the phase and amplitude panels: an outline, with the masked-off region
            faded. The data plotted is always the raw source, so that illumination the
            aperture discards stays visible.

        Returns
        -------
        matplotlib.axes.Axes
            Axis handles for the generated plot.
        """
        if source is None:
            source = self.source

        # Check if proper source keywords are present.
        if sim and not np.all([k in source for k in ("amplitude_sim", "phase_sim")]):
            raise RuntimeError("Simulated amplitude and/or phase keywords missing from slm.source!")
        elif not sim and not np.all([k in source for k in ("amplitude", "phase")]):
            raise RuntimeError(
                "'amplitude' or 'phase' keywords missing from slm.source! Run "
                ".wavefront_calibrate() or .set_source_analytic() to set a source profile."
            )

        # Handle whether we're going to plot the R^2.
        plot_r2 = not sim and "r2" in source
        r2_full_shape = plot_r2 and source["r2"].shape == self.shape
        plot_r2_contour = plot_r2 and "r2_threshold" in source

        phase_raw = as_numpy(source["phase_sim" if sim else "phase"])
        amplitude_raw = as_numpy(source["amplitude_sim" if sim else "amplitude"])
        r2_raw = as_numpy(source["r2"]) if plot_r2 else None

        # Make the subplots.
        _, axs = plt.subplots(1, 3 if plot_r2 else 2, figsize=(10, 6))
        aspect = self.pixel_aspect

        # Panel 1: Phase
        im = axs[0].imshow(
            np.mod(phase_raw, 2 * np.pi),
            cmap=plt.get_cmap("twilight"),
            interpolation="none",
            aspect=aspect,
        )
        if aperture:
            self._plot_aperture(axs[0])
        axs[0].set_title("Simulated Source Phase" if sim else "Source Phase")
        axs[0].set_xlabel("SLM $x$ [pix]")
        axs[0].set_ylabel("SLM $y$ [pix]")
        im.set_clim([0, 2 * np.pi])
        plt.colorbar(im, cax=axs[0].inset_axes([1.03, 0, 0.05, 1]))

        # Panel 2: Amplitude or Power
        if power:
            im = axs[1].imshow(np.square(amplitude_raw), clim=(0, 1), aspect=aspect)
            axs[1].set_title("Simulated Source Power" if sim else "Source Power")
        else:
            im = axs[1].imshow(amplitude_raw, clim=(0, 1), aspect=aspect)
            axs[1].set_title("Simulated Source Amplitude" if sim else "Source Amplitude")
        if aperture:
            self._plot_aperture(axs[1])
        axs[1].set_xlabel("SLM $x$ [pix]")
        axs[1].set_ylabel("SLM $y$ [pix]")
        plt.colorbar(im, cax=axs[1].inset_axes([1.03, 0, 0.05, 1]))

        # Panel 3: R^2
        if plot_r2:
            im = axs[2].imshow(r2_raw, clim=(0, 1), aspect=aspect)
            if plot_r2_contour:
                axs[2].contour(
                    r2_raw,
                    levels=[source["r2_threshold"]],
                    colors="red",
                    linewidths=1,
                )
            axs[2].set_title("Cal Fitting $R^2$")
            if r2_full_shape:
                axs[2].set_xlabel("SLM $x$ [pix]")
                axs[2].set_ylabel("SLM $y$ [pix]")
            else:
                axs[2].set_xlabel("SLM $x$ [superpix]")
                axs[2].set_ylabel("SLM $y$ [superpix]")
            plt.colorbar(im, cax=axs[2].inset_axes([1.03, 0, 0.05, 1]))

        # Finalize the plot and return the axes.
        plt.tight_layout()
        _slmsuite_plt_show(name="plot_source")

        return axs

    def get_point_spread_function_knm(self, padded_shape=None):
        """
        Fourier transforms the wavefront calibration's measured amplitude to directly compute
        the expected diffraction-limited performance of the system in ``"knm"`` space.

        Parameters
        ----------
        padded_shape : (int, int) OR None
            The point spread function changes in resolution depending on the padding.
            Use this variable to provide this padding.
            If ``None``, do not pad.

        Returns
        -------
        numpy.ndarray OR cupy.ndarray
            The point spread function of shape ``padded_shape``, on the SLM's backend.
        """
        nearfield = toolbox.pad(self._get_source_amplitude(), padded_shape)
        farfield = np.abs(np.fft.fftshift(np.fft.fft2(np.fft.fftshift(nearfield), norm="ortho")))

        return farfield

    def get_efficiency(self, phase=None, kxy=(0, 0)):
        r"""
        The fraction of the source power that ``phase`` sends to each point ``kxy`` of
        the farfield, as a diffraction-limited spot there would collect it.

        The phase is quantized as :meth:`get_realized_phase` does, projected onto the
        plane wave leaving toward ``kxy``, and weighted by the :attr:`pixel`'s element
        pattern. Without a :attr:`pixel`, the loss is that of quantization alone. Levels
        with a :attr:`gamma_amplitude` contribute by that amplitude.

        Parameters
        ----------
        phase : array_like OR None
            Phase in radians, of shape :attr:`shape`, without the wavefront correction:
            the correction is added as :meth:`set_phase` adds it. Integer data is read
            as grayscale levels. Defaults to :attr:`phase`, the phase on display.
        kxy : array_like
            Points of the farfield in the ``"kxy"`` basis, of shape ``(2, N)``. The
            orders of a blaze toward ``vector`` sit at its integer multiples.

        Returns
        -------
        numpy.ndarray
            Efficiencies of shape ``(N,)``.
        """
        xp = self.xp
        kxy = toolbox.format_2vectors(kxy)
        correction = self._get_source_phase()
        if phase is not None:
            phase = as_backend(phase, xp)
            if not xp.issubdtype(phase.dtype, xp.integer):
                phase = phase + correction
        power = self._get_source_amplitude() ** 2

        # The field left once the correction has canceled the aberration it measured.
        field = power * self.get_realized_field(phase) * xp.exp(-1j * correction)
        field = (field / xp.sum(power)).astype(xp.complex64)

        # The grid is separable, so every plane wave is a product of two 1D phasors.
        (kx, ky) = xp.asarray(-2 * np.pi * kxy, dtype=xp.float32)[:, :, np.newaxis]
        (x_grid, y_grid) = self.grid
        phasors_x = xp.exp(1j * kx * x_grid[:1, :])
        phasors_y = xp.exp(1j * ky * y_grid[:, 0])

        efficiency = np.abs(as_numpy(xp.sum((phasors_y @ field) * phasors_x, axis=1))) ** 2

        if self.pixel is not None:
            blaze = self._get_source_blaze()[:, np.newaxis]
            efficiency = efficiency * self.pixel.power(kxy + blaze)

        return efficiency

    def get_spot_radius_kxy(self):
        r"""
        Approximates the :math:`1/e` amplitude (:math:`1/e^2` power) radius of farfield
        spots in the ``"kxy"`` basis: :math:`1 / (\pi w)` along each axis for a Gaussian
        source of :math:`1/e` amplitude radius :math:`w =` :attr:`source_radius`.

        Returns
        -------
        numpy.ndarray
            ``(x, y)`` radius of the farfield spot.
        """
        return 1 / (np.pi * self.source_radius)

    # Self-test method to test everything above.

    def test(self):
        """
        Test that the hardware behind this :class:`SLM` responds to every core method.

        Each step is named, so a failure reports which feature is broken. Correctness of
        the phase mapping is the business of the test suite, not of a hardware check.
        """
        self.logger.info("Testing %s.", self.name)

        orig_phase = self._phase.copy()
        count = 20
        phase = np.random.rand(count, *self.shape) * 2 * np.pi

        try:
            with self._test_step("write a phase"):
                self.set_phase(phase[0], phase_correct=False)

            with self._test_step("write a wavefront-corrected phase"):
                self.set_phase(phase[1], phase_correct=True)

            for trigger in (self.set_input_trigger, self.set_output_trigger):
                try:
                    with self._test_step(f"toggle {trigger.__name__}"):
                        trigger(True)
                        trigger(False)
                except AssertionError as error:
                    if not isinstance(error.__cause__, NotImplementedError):
                        raise
                    self.logger.info("%s; unsupported by this SLM.", error)

            with self._test_step("enumerate the connected displays with info"):
                self.info(verbose=False)

            t0 = time.perf_counter()
            for i in range(count):
                self.set_phase(phase[i], phase_correct=False)
            elapsed = time.perf_counter() - t0
            self.logger.info(
                "set_phase: %.1f Hz (%.2f ms/frame)", count / elapsed, 1e3 * elapsed / count
            )
        finally:
            self.set_phase(orig_phase, phase_correct=False)

        return True


class _Source(dict):
    """
    The :attr:`~slmsuite.hardware.slms.slm.SLM.source` dictionary, which holds every
    stored array on its SLM's :attr:`~slmsuite.hardware.slms.slm.SLM.xp` backend.

    An SLM's arrays all live on one backend (see :attr:`.SLM.xp`); ``source`` is the one
    part of that state which arbitrary code writes into --- a wavefront calibration, a
    vendor correction file, a reloaded ``.h5``, or the user. Coercing on write means a
    caller can store a host array without stranding a later ``source["phase"] + zernike_sum(slm, ...)``
    across two backends, which :mod:`cupy` refuses to evaluate.

    Non-array values (``"r2_threshold"``, fit metadata, ...) pass through untouched.

    Note
    ~~~~
    Every way of storing into a :class:`dict` has to be routed through
    :meth:`__setitem__`: ``update`` and ``|=`` (``__ior__``) are C-level slots that would
    otherwise write past the override and strand an array on the wrong backend.
    """

    def __init__(self, slm, *args, **kwargs):
        super().__init__()
        # Weak, so that the source does not keep its SLM alive through a reference cycle.
        self._slm = weakref.ref(slm)
        self.update(*args, **kwargs)

    def _to_backend(self, value):
        slm = self._slm()
        if slm is None or not (isinstance(value, np.ndarray) or is_gpu_array(value)):
            return value
        return as_backend(value, slm.xp)

    def _changed(self):
        """Drops what the SLM derived from the source. Writes into a stored array are not seen."""
        slm = self._slm()
        if slm is not None:
            slm._source_blaze.clear()

    def __setitem__(self, key, value):
        super().__setitem__(key, self._to_backend(value))
        self._changed()

    def __delitem__(self, key):
        super().__delitem__(key)
        self._changed()

    def pop(self, *args):
        value = super().pop(*args)
        self._changed()
        return value

    def popitem(self):
        item = super().popitem()
        self._changed()
        return item

    def clear(self):
        super().clear()
        self._changed()

    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def __ior__(self, other):
        self.update(other)
        return self

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]
