# SPDX-FileCopyrightText: Aresys S.r.l. <info@aresys.it>
# SPDX-License-Identifier: MIT

"""SAR data model based on xarray.

The model associates a two-dimensional raster with its two axes, conventionally named
``azimuth`` and ``range``. Coordinate values are unconstrained: they can be acquisition
times, slant or ground range coordinates, geographic coordinates, frequencies, and so
on. Only the order of the samples along each axis matters for positional operations.

The azimuth axis may be non-monotonically increasing, as in TOPS/ScanSAR acquisitions,
where consecutive bursts overlap in time, causing the next burst to start before the
previous one ends: only positional operations (e.g. ``isel``, slicing) are safe on such
axes, label-based selection and interpolation must be avoided.
"""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
import numpy.typing as npt
import xarray as xr

__all__ = [
    "AZIMUTH_DIM",
    "RANGE_DIM",
    "SARDataModel",
    "create_sar_data_model",
    "interpolate_axis_coords",
    "raise_on_invalid_sar_data",
]

AZIMUTH_DIM = "azimuth"
RANGE_DIM = "range"

SARDataModel: TypeAlias = xr.DataArray


def create_sar_data_model(
    raster_data: npt.NDArray,
    azimuth_times: npt.NDArray,
    range_coords: npt.NDArray,
) -> SARDataModel:
    """Create the SAR data model from a raster and its axis coordinates.

    Parameters
    ----------
    raster_data : npt.NDArray
        two-dimensional raster data, with shape (azimuth, range)
    azimuth_times : npt.NDArray
        azimuth coordinate of each raster row, one per row
    range_coords : npt.NDArray
        range coordinate of each raster column, one per column

    Returns
    -------
    SARDataModel
        data model with ``azimuth`` and ``range`` dimensions and matching coordinates

    Raises
    ------
    ValueError
        if the raster is not two-dimensional or the coordinate counts do not match the
        raster shape

    """
    if raster_data.ndim != 2:
        msg = f"Raster data must be two-dimensional, got shape {raster_data.shape}."
        raise ValueError(msg)
    if azimuth_times.size != raster_data.shape[0]:
        msg = (
            f"Azimuth coordinates count ({azimuth_times.size}) must match the raster azimuth "
            f"dimension ({raster_data.shape[0]})."
        )
        raise ValueError(msg)
    if range_coords.size != raster_data.shape[1]:
        msg = (
            f"Range coordinates count ({range_coords.size}) must match the raster range "
            f"dimension ({raster_data.shape[1]})."
        )
        raise ValueError(msg)

    return xr.DataArray(
        raster_data,
        dims=(AZIMUTH_DIM, RANGE_DIM),
        coords={AZIMUTH_DIM: azimuth_times, RANGE_DIM: range_coords},
    )


def raise_on_invalid_sar_data(data: xr.DataArray) -> None:
    """Validate the structure of a SAR data model, raising on invalid data.

    Checks that ``data`` has the conventional ``azimuth`` and ``range`` dimensions, each
    with a matching one-dimensional coordinate. Coordinate values and dtypes are not
    constrained: any axis (e.g. times, ranges, geographic coordinates, frequencies) is
    accepted.

    Parameters
    ----------
    data : xr.DataArray
        data to validate

    Raises
    ------
    ValueError
        if the data does not match the SAR data model structure

    """
    if data.dims != (AZIMUTH_DIM, RANGE_DIM):
        msg = f"Data must have dimensions ({AZIMUTH_DIM}, {RANGE_DIM}), got {data.dims}."
        raise ValueError(msg)
    for dim in (AZIMUTH_DIM, RANGE_DIM):
        if dim not in data.coords:
            msg = f"Missing {dim} coordinate."
            raise ValueError(msg)
        if data[dim].dims != (dim,):
            msg = f"{dim} coordinate must be one-dimensional along {dim}, got dimensions {data[dim].dims}."
            raise ValueError(msg)


def interpolate_axis_coords(coords: npt.NDArray, positions: npt.NDArray) -> npt.NDArray:
    """Interpolate axis coordinates at fractional pixel positions.

    Positions are in pixel units, relative to the first sample of the axis. They are
    clamped to ``[0, coords.size - 1]``, so positions outside the axis return the first
    or last coordinate (constant extrapolation). On a single-sample axis every position
    maps to that sample. Integer positions select the coordinate exactly; the returned
    array always has the same length as ``positions``.

    Interpolation is linear in the axis values. Float and ``datetime64`` axes are
    interpolated numerically; object-dtype axes (e.g. ``PreciseDateTime``) are converted
    to a float offset from the first coordinate through their own arithmetic and
    converted back afterwards. When the axis is non-monotonic (burst overlaps), the
    interpolated value linearly bridges the overlap: this is an approximation, but the
    positional linkage between pixels and coordinates is preserved either way.

    Parameters
    ----------
    coords : npt.NDArray
        axis coordinates, one per pixel
    positions : npt.NDArray
        pixel positions within the axis, clamped to ``[0, coords.size - 1]`` when outside

    Returns
    -------
    npt.NDArray
        coordinates interpolated at the input positions

    Raises
    ------
    ValueError
        if the axis has no coordinates

    """
    if coords.size == 0:
        msg = "Cannot interpolate coordinates of an empty axis."
        raise ValueError(msg)

    clamped = np.clip(positions, 0.0, coords.size - 1)
    if np.array_equal(clamped, np.floor(clamped)):
        return coords[clamped.astype(int)]

    origin = coords[0]
    relative = (coords - origin).astype(float)
    values: npt.NDArray = np.asarray(np.interp(clamped, np.arange(coords.size), relative), dtype=float)
    if coords.dtype == object:
        return np.array([origin + float(delta) for delta in values], dtype=object)
    if np.issubdtype(coords.dtype, np.datetime64):
        unit, _ = np.datetime_data(coords.dtype)
        return (origin + np.rint(values).astype(f"timedelta64[{unit}]")).astype(coords.dtype)
    if np.issubdtype(coords.dtype, np.floating):
        return (origin + values).astype(coords.dtype, copy=False)
    return origin + values
