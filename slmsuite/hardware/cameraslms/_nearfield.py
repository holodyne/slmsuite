import matplotlib.pyplot as plt
import numpy as np

from slmsuite._plotting import _slmsuite_plt_show
from slmsuite.holography import analysis
from slmsuite.holography.analysis import Affine
from slmsuite.holography.toolbox import format_2vectors
from slmsuite.misc.xp import as_numpy

# Fractions of each side of the SLM between which the calibration blocks are spread.
_ARRAY_SPAN = (0.2, 0.8)
# Fraction of a frame's peak below which light is not counted toward a block's centroid.
_BLOCK_THRESHOLD = 0.25


class _NearfieldCalibration:
    """
    Hidden superclass with nearfield calibration methods
    (SLM pixel-space to camera-space conversion).
    """

    ### Nearfield Calibration ###

    def nearfield_calibrate(self, array_shape=3, width=None, plot=False):
        r"""
        Fits the affine transformation from SLM pixels to camera pixels, by lighting one
        block of SLM pixels after another (see
        :meth:`~slmsuite.hardware.slms.slm.SLM.set_amplitude`) and finding each on the
        camera.

        Parameters
        ----------
        array_shape : int OR (int, int)
            Number of blocks ``(nx, ny)`` in the grid which spans the middle of the SLM.
        width : int OR None
            Side of each block in SLM pixels. Defaults to a twentieth of the shorter side
            of the SLM.
        plot : bool
            Whether to plot the fit positions over the sum of the measured images.

        Returns
        -------
        dict
            :attr:`~slmsuite.hardware.cameraslms.NearfieldSLM.calibrations` ``["nearfield"]``

        Raises
        ------
        ValueError
            If the grid has fewer than two blocks along either axis.
        RuntimeError
            If a block is not visible on the camera.
        """
        (h, w) = self.slm.shape
        (nx, ny) = np.broadcast_to(array_shape, (2,))
        if nx < 2 or ny < 2:
            raise ValueError(f"Expected at least two blocks along each axis; got {(nx, ny)}.")
        if width is None:
            width = max(2, min(h, w) // 20)

        (lo, hi) = _ARRAY_SPAN
        centers = np.array(
            np.meshgrid(
                np.rint(np.linspace(lo * w, hi * w, nx)), np.rint(np.linspace(lo * h, hi * h, ny))
            )
        ).reshape(2, -1)

        self.slm.set_amplitude(np.zeros((h, w)), settle=True)
        background = as_numpy(self.cam.get_image()).astype(float)

        xy = []
        ij = []
        total = np.zeros_like(background)
        for cx, cy in centers.T.astype(int):
            amplitude = np.zeros((h, w))
            block = (
                slice(cy - width // 2, cy + (width + 1) // 2),
                slice(cx - width // 2, cx + (width + 1) // 2),
            )
            amplitude[block] = 1
            self.slm.set_amplitude(amplitude, settle=True)
            image = np.clip(as_numpy(self.cam.get_image()) - background, 0, None)
            total += image

            image[image < _BLOCK_THRESHOLD * image.max()] = 0
            if image.sum() == 0:
                raise RuntimeError(
                    f"The block at SLM pixel {(cx, cy)} is not visible on the camera."
                )
            ij.append(analysis.image_positions(image).ravel() + (np.flip(image.shape) - 1) / 2)
            xy.append((np.mean(np.arange(w)[block[1]]), np.mean(np.arange(h)[block[0]])))

        (xy, ij) = (np.transpose(xy), np.transpose(ij))
        fit = analysis.fit_affine(xy, ij)
        residual = np.sqrt(np.mean(np.sum((fit["M"] @ xy + fit["b"] - ij) ** 2, axis=0)))
        self.logger.info("Nearfield calibration residual: %.3g camera pixels rms.", residual)

        if plot:
            (_, ax) = plt.subplots()
            ax.imshow(total)
            ax.scatter(*ij, s=40, ec="w", fc="none")
            ax.set_title("Nearfield Calibration")
            _slmsuite_plt_show(name="nearfield_calibrate")

        return self.nearfield_calibrate_analytic(fit["M"], fit["b"])

    def nearfield_calibrate_analytic(self, M, b):
        r"""
        Sets the nearfield calibration to a user-supplied affine transformation
        :math:`\vec{y} = M\vec{x} + \vec{b}` from SLM pixel indices ``(x, y)`` to camera
        image coordinates (``"ij"``). It is stored in raw sensor coordinates, so it
        remains valid if the WOI, binning, or orientation of the camera change.

        Parameters
        ----------
        M : array_like
            2x2 affine matrix mapping SLM pixels to camera image pixels.
        b : array_like
            Length-2 translation vector (camera image pixel coordinates).

        Returns
        -------
        dict
            :attr:`~slmsuite.hardware.cameraslms.NearfieldSLM.calibrations` ``["nearfield"]``
        """
        M = np.squeeze(M)
        if np.any(M.shape != (2, 2)):
            raise ValueError("Expected a 2x2 matrix for M.")

        xyslm_to_ijraw = self.cam._get_ijcam_to_ijraw() @ Affine(M, format_2vectors(b))
        self.calibrations["nearfield"] = xyslm_to_ijraw.to_dict()
        self.calibrations["nearfield"].update(self._get_calibration_metadata())

        return self.calibrations["nearfield"]

    @property
    def nearfield_affine(self):
        """
        Affine transformation from SLM pixel indices ``(x, y)`` to camera pixel space
        (``"ij"``), accounting for the camera's current WOI, binning, and orientation.

        Returns
        -------
        affine : :class:`~slmsuite.holography.analysis.Affine`

        Raises
        ------
        RuntimeError
            If the nearfield calibration does not exist.
        """
        if "nearfield" not in self.calibrations:
            raise RuntimeError("Nearfield calibration must exist to be used.")

        calibration = self.calibrations["nearfield"]
        return self.cam._get_ijraw_to_ijcam() @ Affine(
            calibration["M"], calibration["b"], calibration["a"]
        )

    def xyslm_to_ijcam(self, xy):
        """
        Converts SLM pixel indices ``(x, y)`` to camera pixel space (``"ij"``).

        Parameters
        ----------
        xy : array_like
            Vectors of shape ``(2, N)``.

        Returns
        -------
        numpy.ndarray
            Vectors of shape ``(2, N)``.
        """
        return self.nearfield_affine @ format_2vectors(xy).astype(float)

    def ijcam_to_xyslm(self, ij):
        """
        Converts camera pixel space (``"ij"``) to SLM pixel indices ``(x, y)``.

        Parameters
        ----------
        ij : array_like
            Vectors of shape ``(2, N)``.

        Returns
        -------
        numpy.ndarray
            Vectors of shape ``(2, N)``.
        """
        return self.nearfield_affine.inv @ format_2vectors(ij).astype(float)
