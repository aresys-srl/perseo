# SPDX-FileCopyrightText: Aresys S.r.l. <info@aresys.it>
# SPDX-License-Identifier: MIT

"""Filtering kernels for quick-look generation.

Kernels honor the QuicklookKernel contract: they filter and downsample a SAR data
model along the azimuth (lines) and range (samples) dimensions according to a
``QuicklookGrid``, returning a new data model with the grid output shape and axis
coordinates interpolated at the output positions. How each kernel accomplishes this is
an implementation detail; the kernels shipped here happen to be separable, but any
filtering strategy is allowed as long as the apply() contract is honored.

``edge_mode`` controls how samples outside the raster are treated by all kernels:

- ``"constant"``: samples outside the raster count as zero; the box kernel divides by
  the nominal window width, so border pixels are attenuated;
- ``"nearest"``: samples outside the raster take the value of the nearest edge sample;
- ``"reflect"``: the raster is mirrored about its edges, repeating the edge sample
  (scipy ``reflect``, numpy ``symmetric``).

``nan_policy`` controls how NaN values are handled:

- ``"propagate"``: NaNs propagate to every output whose window contains them;
- ``"ignore"``: NaNs are excluded from the average and the weights are renormalised on
  the valid samples (an output whose window is all NaN is set to zero).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias

import numpy as np
import xarray as xr
from scipy import sparse
from scipy.ndimage import uniform_filter1d

from perseo_core.imaging.models import (
    AZIMUTH_DIM,
    RANGE_DIM,
    SARDataModel,
    interpolate_axis_coords,
    raise_on_invalid_sar_data,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy.typing as npt

    from perseo_core.imaging.quicklook.grid import QuicklookGrid

__all__ = [
    "BoxKernel",
    "DecimationKernel",
    "GaussianKernel",
    "PreparedDecimationFilter",
    "PreparedSeparableFilter",
    "QuicklookKernel",
    "Uniform1DKernel",
]

EdgeMode: TypeAlias = Literal["constant", "nearest", "reflect"]
NanPolicy: TypeAlias = Literal["propagate", "ignore"]

_EDGE_MODES = ("constant", "nearest", "reflect")
_NAN_POLICIES = ("propagate", "ignore")


class QuicklookKernel(Protocol):
    """Contract for quick-look filtering kernels.

    A kernel filters and downsamples a SAR data model along the azimuth (lines) and
    range (samples) dimensions according to a ``QuicklookGrid``. It returns a new data
    model with the output shape given by the grid and axis coordinates at the output
    positions; where a kernel snaps positions to whole input pixels, both values and
    coordinates refer to the snapped position. Dimensions and attributes are preserved.
    """

    def apply(self, data: SARDataModel, grid: QuicklookGrid) -> SARDataModel:
        """Filter and downsample a SAR data model.

        Parameters
        ----------
        data : SARDataModel
            two-dimensional SAR data model, with ``azimuth`` and ``range`` dimensions
        grid : QuicklookGrid
            output grid; the output shape is ``grid.shape(*data.shape)``

        Returns
        -------
        SARDataModel
            filtered and downsampled data model

        """
        ...


@dataclass(frozen=True)
class PreparedSeparableFilter:
    """Precomputed axis filters of a separable kernel for a given input and grid.

    Attributes
    ----------
    azimuth : scipy.sparse.csr_matrix
        filter matrix mapping the input azimuth samples to the output ones
    range_t : scipy.sparse.csr_matrix
        transposed filter matrix mapping the input range samples to the output ones
    grid : QuicklookGrid
        resolved output grid the filters were built for
    lines_positions : npt.NDArray
        local input positions of the output lines, used for coordinate interpolation
    samples_positions : npt.NDArray
        local input positions of the output samples, used for coordinate interpolation

    """

    azimuth: sparse.csr_matrix
    range_t: sparse.csr_matrix
    grid: QuicklookGrid
    lines_positions: npt.NDArray
    samples_positions: npt.NDArray


@dataclass(frozen=True)
class PreparedDecimationFilter:
    """Precomputed pixel selection of the decimation kernel for a given input and grid.

    Attributes
    ----------
    line_indexes : npt.NDArray
        input line index selected by each output line
    sample_indexes : npt.NDArray
        input sample index selected by each output sample
    grid : QuicklookGrid
        resolved output grid the filter was built for
    lines_positions : npt.NDArray
        snapped local input positions of the output lines
    samples_positions : npt.NDArray
        snapped local input positions of the output samples
    input_shape : tuple of int
        shape of the input raster the filter was built for

    """

    line_indexes: npt.NDArray
    sample_indexes: npt.NDArray
    grid: QuicklookGrid
    lines_positions: npt.NDArray
    samples_positions: npt.NDArray
    input_shape: tuple[int, int]


AxisFilterBuilder: TypeAlias = "Callable[[int, npt.NDArray], sparse.csr_matrix]"


def _validate_edge_mode(edge_mode: str) -> None:
    """Check that the edge mode is one of the supported ones."""
    if edge_mode not in _EDGE_MODES:
        msg = f"Unknown edge_mode {edge_mode!r}. Supported modes are {_EDGE_MODES}."
        raise ValueError(msg)


def _validate_nan_policy(nan_policy: str) -> None:
    """Check that the NaN policy is one of the supported ones."""
    if nan_policy not in _NAN_POLICIES:
        msg = f"Unknown nan_policy {nan_policy!r}. Supported policies are {_NAN_POLICIES}."
        raise ValueError(msg)


def _filter_dtype(values: npt.NDArray) -> np.dtype:
    """Return the real dtype used for filter matrices, matching the raster precision."""
    real_dtype = values.real.dtype if np.iscomplexobj(values) else values.dtype
    if np.issubdtype(real_dtype, np.floating):
        return np.dtype(np.float64) if real_dtype.itemsize > 4 else np.dtype(np.float32)
    return np.dtype(np.float64)


def _reflect_indexes(indexes: npt.NDArray, n_pixels: int) -> npt.NDArray:
    """Mirror input indexes about the raster edges, repeating the edge samples."""
    period = 2 * n_pixels
    mirrored = np.mod(indexes, period)
    return np.where(mirrored < n_pixels, mirrored, period - 1 - mirrored)


def _uniform_window_size(subsampling_factor: float) -> int:
    """Window size of the uniform filter matching the box kernel width."""
    return 2 * int(np.floor(subsampling_factor / 2)) + 1


def _snap_positions(positions: npt.NDArray, n_pixels: int) -> npt.NDArray:
    """Snap fractional pixel positions to the nearest in-range input pixel."""
    return np.clip(np.rint(positions), 0, n_pixels - 1)


def _build_result(
    values: npt.NDArray,
    data: SARDataModel,
    lines_positions: npt.NDArray,
    samples_positions: npt.NDArray,
) -> SARDataModel:
    """Build the output data model with coordinates at the used output positions."""
    return xr.DataArray(
        values,
        dims=(AZIMUTH_DIM, RANGE_DIM),
        coords={
            AZIMUTH_DIM: interpolate_axis_coords(data[AZIMUTH_DIM].values, lines_positions),
            RANGE_DIM: interpolate_axis_coords(data[RANGE_DIM].values, samples_positions),
        },
        attrs=data.attrs,
    )


def _banded_axis_filter(
    n_in: int,
    positions: npt.NDArray,
    *,
    threshold: float,
    weight_fn: Callable[[npt.NDArray], npt.NDArray] | None,
    normalize_rows: bool,
    nominal_denominator: float,
    edge_mode: EdgeMode,
) -> sparse.csr_matrix:
    """Build a sparse axis filter mapping full-resolution samples to output positions.

    Each output row averages the input samples within ``threshold`` pixels of the output
    position. The filter is assembled from per-row sample bounds, so its size is
    ``O(n_out * threshold)`` and no dense ``n_out x n_in`` intermediate is created.
    """
    n_out = positions.size
    if n_out == 0:
        return sparse.csr_matrix((0, n_in), dtype=float)

    lower = np.floor(positions - threshold).astype(int)
    upper = np.ceil(positions + threshold).astype(int)
    counts = np.maximum(upper - lower + 1, 0)
    rows = np.repeat(np.arange(n_out), counts)
    offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    cols = np.repeat(lower, counts) + offsets
    mask = np.abs(positions[rows] - cols) < threshold
    rows, cols = rows[mask], cols[mask]

    distances = np.abs(positions[rows] - cols)
    if edge_mode == "constant":
        in_range = (cols >= 0) & (cols < n_in)
        rows, cols, distances = rows[in_range], cols[in_range], distances[in_range]
    elif edge_mode == "nearest":
        cols = np.clip(cols, 0, n_in - 1)
    else:
        cols = _reflect_indexes(cols, n_in)

    weights = np.ones(rows.size, dtype=float) if weight_fn is None else np.asarray(weight_fn(distances), dtype=float)

    if normalize_rows:
        row_sums = np.bincount(rows, weights=weights, minlength=n_out)
        row_sums[row_sums == 0] = 1.0
        weights = weights / row_sums[rows]
    else:
        weights = weights / nominal_denominator
    return sparse.csr_matrix((weights, (rows, cols)), shape=(n_out, n_in))


def _prepare_separable(
    n_lines: int,
    n_samples: int,
    grid: QuicklookGrid,
    *,
    lines_builder: AxisFilterBuilder,
    samples_builder: AxisFilterBuilder,
) -> PreparedSeparableFilter:
    """Build the prepared axis filters for a separable kernel."""
    resolved = grid.resolved(n_lines, n_samples)
    lines_positions = resolved.lines.local_positions(n_lines)
    samples_positions = resolved.samples.local_positions(n_samples)
    azimuth = lines_builder(n_lines, lines_positions)
    range_filter = samples_builder(n_samples, samples_positions)
    return PreparedSeparableFilter(
        azimuth=azimuth,
        range_t=range_filter.T.tocsr(),
        grid=resolved,
        lines_positions=lines_positions,
        samples_positions=samples_positions,
    )


def _separable_product(prepared: PreparedSeparableFilter, raster: npt.NDArray) -> npt.NDArray:
    """Apply the prepared separable filter to a raster."""
    # pyrefly: ignore [bad-return]
    return prepared.azimuth @ raster @ prepared.range_t


def _validate_prepared_shape(data: SARDataModel, expected_shape: tuple[int, int]) -> None:
    """Check that the data shape matches the one the filter was prepared for."""
    if data.shape != expected_shape:
        msg = f"Prepared filter does not match the input data shape: got {data.shape}, expected {expected_shape}."
        raise ValueError(msg)


def _apply_separable(data: SARDataModel, prepared: PreparedSeparableFilter, *, nan_policy: NanPolicy) -> SARDataModel:
    """Apply prepared axis filters to the data, honoring the NaN policy."""
    raise_on_invalid_sar_data(data)
    _validate_prepared_shape(data, (prepared.azimuth.shape[1], prepared.range_t.shape[0]))

    raster = data.values
    if nan_policy == "ignore":
        valid = ~np.isnan(raster)
        valid_weights = valid.astype(prepared.azimuth.dtype, copy=False)
        numerator = _separable_product(prepared, np.where(valid, raster, 0))
        denominator = _separable_product(prepared, valid_weights)
        with np.errstate(divide="ignore", invalid="ignore"):
            filtered = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)
    else:
        filtered = _separable_product(prepared, raster)
    return _build_result(filtered, data, prepared.lines_positions, prepared.samples_positions)


class BoxKernel:
    """Averaging kernel: each output pixel is the mean of the input pixels within a window.

    The window is centered on the output position on the global lattice, so fractional
    positions are supported and the output positions match the grid exactly. Samples
    outside the raster are handled according to ``edge_mode``; NaNs according to
    ``nan_policy``.
    """

    def __init__(self, *, edge_mode: EdgeMode = "nearest", nan_policy: NanPolicy = "propagate") -> None:
        """Initialize the box kernel.

        Parameters
        ----------
        edge_mode : {"constant", "nearest", "reflect"}, optional
            how samples outside the raster are treated, by default "nearest"
        nan_policy : {"propagate", "ignore"}, optional
            how NaN values are handled, by default "propagate"

        """
        _validate_edge_mode(edge_mode)
        _validate_nan_policy(nan_policy)
        self.edge_mode = edge_mode
        self.nan_policy = nan_policy

    def _axis_builder(self, factor: float) -> AxisFilterBuilder:
        """Return the axis filter builder for the given subsampling factor."""
        threshold = int(np.floor(factor / 2)) + 1
        return partial(
            _banded_axis_filter,
            threshold=float(threshold),
            weight_fn=None,
            normalize_rows=self.edge_mode != "constant",
            nominal_denominator=float(2 * threshold - 1),
            edge_mode=self.edge_mode,
        )

    def prepare(self, n_lines: int, n_samples: int, grid: QuicklookGrid) -> PreparedSeparableFilter:
        """Precompute the sparse axis filters for an input shape and grid.

        Parameters
        ----------
        n_lines : int
            number of input lines
        n_samples : int
            number of input samples
        grid : QuicklookGrid
            output grid

        Returns
        -------
        PreparedSeparableFilter
            axis filters reusable with
            [`apply_prepared`][perseo_core.imaging.quicklook.kernels.BoxKernel.apply_prepared]

        """
        return _prepare_separable(
            n_lines,
            n_samples,
            grid,
            lines_builder=self._axis_builder(grid.lines.factor),
            samples_builder=self._axis_builder(grid.samples.factor),
        )

    def apply_prepared(self, data: SARDataModel, prepared: PreparedSeparableFilter) -> SARDataModel:
        """Apply previously prepared axis filters to the input data."""
        return _apply_separable(data, prepared, nan_policy=self.nan_policy)

    def apply(self, data: SARDataModel, grid: QuicklookGrid) -> SARDataModel:
        """Filter and downsample the data model by separable averaging along both dimensions."""
        raise_on_invalid_sar_data(data)
        n_lines, n_samples = data.shape
        return self.apply_prepared(data, self.prepare(n_lines, n_samples, grid))


class GaussianKernel:
    """Gaussian kernel: weighted average within a centered gaussian window.

    Weights decay as a gaussian of the distance from the output position and each output
    is normalized by the actual sum of its weights. Samples outside the raster are
    handled according to ``edge_mode``; NaNs according to ``nan_policy``.
    """

    def __init__(self, *, edge_mode: EdgeMode = "nearest", nan_policy: NanPolicy = "propagate") -> None:
        """Initialize the gaussian kernel.

        Parameters
        ----------
        edge_mode : {"constant", "nearest", "reflect"}, optional
            how samples outside the raster are treated, by default "nearest"
        nan_policy : {"propagate", "ignore"}, optional
            how NaN values are handled, by default "propagate"

        """
        _validate_edge_mode(edge_mode)
        _validate_nan_policy(nan_policy)
        self.edge_mode = edge_mode
        self.nan_policy = nan_policy

    def _axis_builder(self, factor: float) -> AxisFilterBuilder:
        """Return the axis filter builder for the given subsampling factor."""
        threshold = float(int(np.floor(factor / 2)) + 1)
        sigma = factor / 2
        return partial(
            _banded_axis_filter,
            threshold=threshold,
            weight_fn=lambda distance: np.exp(-0.5 * (distance / sigma) ** 2),
            normalize_rows=True,
            nominal_denominator=1.0,
            edge_mode=self.edge_mode,
        )

    def prepare(self, n_lines: int, n_samples: int, grid: QuicklookGrid) -> PreparedSeparableFilter:
        """Precompute the sparse axis filters for an input shape and grid.

        Parameters
        ----------
        n_lines : int
            number of input lines
        n_samples : int
            number of input samples
        grid : QuicklookGrid
            output grid

        Returns
        -------
        PreparedSeparableFilter
            axis filters reusable with
            [`apply_prepared`][perseo_core.imaging.quicklook.kernels.GaussianKernel.apply_prepared]

        """
        return _prepare_separable(
            n_lines,
            n_samples,
            grid,
            lines_builder=self._axis_builder(grid.lines.factor),
            samples_builder=self._axis_builder(grid.samples.factor),
        )

    def apply_prepared(self, data: SARDataModel, prepared: PreparedSeparableFilter) -> SARDataModel:
        """Apply previously prepared axis filters to the input data."""
        return _apply_separable(data, prepared, nan_policy=self.nan_policy)

    def apply(self, data: SARDataModel, grid: QuicklookGrid) -> SARDataModel:
        """Filter and downsample the data model by separable gaussian averaging along both dimensions."""
        raise_on_invalid_sar_data(data)
        n_lines, n_samples = data.shape
        return self.apply_prepared(data, self.prepare(n_lines, n_samples, grid))


class Uniform1DKernel:
    """Averaging kernel based on ``scipy.ndimage.uniform_filter1d``.

    Each output pixel is the mean of the input pixels within a centered window of
    ``2 * floor(factor / 2) + 1`` pixels, matching the BoxKernel window width. Filtering
    is performed by two ``uniform_filter1d`` passes, one per axis with the second
    in-place: the kernel is O(n) per call, holds no matrices to rebuild and is the
    supported path for streaming strip-by-strip processing. Fractional grid positions
    are snapped to the nearest input pixel: both the value and the coordinate refer to
    the snapped pixel.
    """

    def __init__(self, *, edge_mode: EdgeMode = "nearest", nan_policy: NanPolicy = "propagate") -> None:
        """Initialize the uniform 1-D kernel.

        Parameters
        ----------
        edge_mode : {"constant", "nearest", "reflect"}, optional
            how samples outside the raster are treated, by default "nearest"
        nan_policy : {"propagate", "ignore"}, optional
            how NaN values are handled, by default "propagate"

        """
        _validate_edge_mode(edge_mode)
        _validate_nan_policy(nan_policy)
        self.edge_mode = edge_mode
        self.nan_policy = nan_policy

    def _filter(self, raster: npt.NDArray, grid: QuicklookGrid) -> npt.NDArray:
        """Apply the two in-place uniform passes along both axes."""
        filtered = uniform_filter1d(
            raster,
            size=_uniform_window_size(grid.lines.factor),
            axis=0,
            mode=self.edge_mode,
            cval=0.0,
        )
        uniform_filter1d(
            filtered,
            size=_uniform_window_size(grid.samples.factor),
            axis=1,
            mode=self.edge_mode,
            cval=0.0,
            output=filtered,
        )
        return filtered

    def apply(self, data: SARDataModel, grid: QuicklookGrid) -> SARDataModel:
        """Filter and downsample the data model by separable uniform averaging."""
        raise_on_invalid_sar_data(data)
        resolved = grid.resolved(*data.shape)
        n_lines, n_samples = data.shape
        line_positions = _snap_positions(resolved.lines.local_positions(n_lines), n_lines)
        sample_positions = _snap_positions(resolved.samples.local_positions(n_samples), n_samples)
        line_indexes = line_positions.astype(int)
        sample_indexes = sample_positions.astype(int)

        raster = data.values
        filtered = self._filter(raster, resolved)
        if self.nan_policy == "ignore":
            valid = ~np.isnan(raster)
            valid_weights = valid.astype(_filter_dtype(raster), copy=False)
            numerator = self._filter(np.where(valid, raster, 0), resolved)
            denominator = self._filter(valid_weights, resolved)
            with np.errstate(divide="ignore", invalid="ignore"):
                filtered = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)

        values = filtered[np.ix_(line_indexes, sample_indexes)]
        return _build_result(values, data, line_positions, sample_positions)


class DecimationKernel:
    """Decimation kernel: each output pixel selects the nearest full resolution pixel, without averaging.

    Fractional grid positions are snapped to the nearest input pixel: both the value and
    the coordinate refer to the snapped pixel.
    """

    def prepare(self, n_lines: int, n_samples: int, grid: QuicklookGrid) -> PreparedDecimationFilter:
        """Precompute the selected input indexes for an input shape and grid.

        Parameters
        ----------
        n_lines : int
            number of input lines
        n_samples : int
            number of input samples
        grid : QuicklookGrid
            output grid

        Returns
        -------
        PreparedDecimationFilter
            index selection reusable with
            [`apply_prepared`][perseo_core.imaging.quicklook.kernels.DecimationKernel.apply_prepared]

        """
        resolved = grid.resolved(n_lines, n_samples)
        lines_positions = _snap_positions(resolved.lines.local_positions(n_lines), n_lines)
        samples_positions = _snap_positions(resolved.samples.local_positions(n_samples), n_samples)
        return PreparedDecimationFilter(
            line_indexes=lines_positions.astype(int),
            sample_indexes=samples_positions.astype(int),
            grid=resolved,
            lines_positions=lines_positions,
            samples_positions=samples_positions,
            input_shape=(n_lines, n_samples),
        )

    def apply_prepared(self, data: SARDataModel, prepared: PreparedDecimationFilter) -> SARDataModel:
        """Apply a previously prepared index selection to the input data."""
        raise_on_invalid_sar_data(data)
        _validate_prepared_shape(data, prepared.input_shape)
        values = data.values[np.ix_(prepared.line_indexes, prepared.sample_indexes)]
        return _build_result(values, data, prepared.lines_positions, prepared.samples_positions)

    def apply(self, data: SARDataModel, grid: QuicklookGrid) -> SARDataModel:
        """Filter and downsample the data model by separable decimation along both dimensions."""
        raise_on_invalid_sar_data(data)
        n_lines, n_samples = data.shape
        return self.apply_prepared(data, self.prepare(n_lines, n_samples, grid))
