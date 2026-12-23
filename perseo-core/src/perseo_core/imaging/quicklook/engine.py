# SPDX-FileCopyrightText: Aresys S.r.l. <info@aresys.it>
# SPDX-License-Identifier: MIT

"""Utilities for spatially filtering and downsampling raster data.

The filtering and the output transformation are injected, so that different kernels and
transformations can be combined without modifying this module. The data is prepared by
the transformation (e.g. magnitude extraction for amplitude-based transformations),
then spatially filtered by the kernel according to an explicit output grid, and finally
transformed by the transformation into the quick look.

The output grid is defined in the ``grid`` module: output samples lie on a global
lattice, independently of how the input raster is split into windows. See that module
for the definitions of window, selected output samples, ``count`` and filter support.

The quick look is a **filtered raster, not a georeferenced product**. Orientation
belongs to export (e.g. KML/PNG) or to a separate presentation step; the default
transformation returns linear amplitudes so that tiles and strips can be stored and
stretched globally at draw time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from perseo_core.imaging.models import SARDataModel, raise_on_invalid_sar_data
from perseo_core.imaging.quicklook.kernels import BoxKernel, QuicklookKernel
from perseo_core.imaging.quicklook.transforms import MagnitudeTransform, OutputRepresentation, OutputTransform

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    from perseo_core.imaging.quicklook.grid import QuicklookGrid, QuicklookLayout

__all__ = [
    "DEFAULT_KERNEL",
    "DEFAULT_TRANSFORM",
    "QuicklookResult",
    "quicklook_rendering",
]

DEFAULT_KERNEL: QuicklookKernel = BoxKernel()
DEFAULT_TRANSFORM: OutputTransform = MagnitudeTransform()


@dataclass(frozen=True, slots=True)
class QuicklookResult:
    """Result of a quick-look generation call.

    Attributes
    ----------
    data : SARDataModel
        filtered and downsampled data model
    layout : QuicklookLayout
        resolved output layout, with explicit output indexes and positions
    domain : OutputRepresentation
        what ``data`` represents: ``"amplitude"``, ``"power"`` or ``"phase"``
    dtype : numpy.dtype
        dtype of the returned raster values

    """

    data: SARDataModel
    layout: QuicklookLayout
    domain: OutputRepresentation
    dtype: np.dtype


def quicklook_rendering(
    data: SARDataModel,
    grid: QuicklookGrid,
    *,
    kernel: QuicklookKernel = DEFAULT_KERNEL,
    transform: OutputTransform | None = DEFAULT_TRANSFORM,
    dtype: npt.DTypeLike | None = None,
) -> QuicklookResult:
    """Generate a quick look of a SAR data model on an explicit output grid.

    The returned quick look is a filtered raster, not a georeferenced product: no
    geographic orientation, flip or display stretch is applied. Callers building a
    tiled or strip-wise cache can pass a ``QuicklookGrid`` with the global input window
    start and an optional output count so that independently processed windows land on
    a single global output lattice (see ``AxisGrid`` and ``QuicklookGrid``).

    Parameters
    ----------
    data : SARDataModel
        SAR data model to be filtered, with ``azimuth`` and ``range`` dimensions
    grid : QuicklookGrid
        requested output sampling describing the input window start, subsampling
        factors and optional explicit output counts
    kernel : QuicklookKernel, optional
        filtering kernel, by default ``BoxKernel()``
    transform : OutputTransform or None, optional
        output transformation applied around the spatial filtering; ``None`` selects
        ``MagnitudeTransform``, i.e. linear amplitudes with no display transform, by
        default ``MagnitudeTransform()``. Note that ``ClipPercentileTransform``
        computes percentiles on the array passed to the call, so it is only meaningful
        when the call covers the whole image
    dtype : numpy dtype-like or None, optional
        dtype of the returned raster values; None keeps the kernel output dtype, by
        default None

    Returns
    -------
    QuicklookResult
        filtered data model, resolved output layout, output representation and raster dtype

    Raises
    ------
    ValueError
        if ``data`` is not a valid SAR data model or the grid does not fit the input
        shape

    """
    raise_on_invalid_sar_data(data)
    resolved_transform = DEFAULT_TRANSFORM if transform is None else transform
    layout = grid.resolve(*data.shape)

    prepared_data = resolved_transform.pre_filter(data)
    filtered_data = kernel.apply(prepared_data, layout)
    result_data = resolved_transform.post_filter(filtered_data)

    if dtype is not None:
        result_data = result_data.astype(dtype)

    return QuicklookResult(
        data=result_data,
        layout=layout,
        domain=resolved_transform.output_domain,
        dtype=result_data.dtype,
    )
