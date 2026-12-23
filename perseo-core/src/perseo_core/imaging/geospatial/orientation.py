# SPDX-FileCopyrightText: Aresys S.r.l. <info@aresys.it>
# SPDX-License-Identifier: MIT

"""Geographical orientation, footprint and cells of SAR data models.

The utilities in this module relate a SAR data model to the ground through the sensor
trajectory, without modifying the quick-look generation pipeline:

- [`compute_sar_data_model_footprint`][perseo_core.imaging.geospatial.orientation.compute_sar_data_model_footprint]
  computes the ground coordinates of the four image corners, in clockwise order starting from the top-left corner;
- [`compute_square_cell_factors`][perseo_core.imaging.geospatial.orientation.compute_square_cell_factors]
  converts a requested subsampling factor into azimuth and range factors producing square ground cells;
- [`orient_geographically`][perseo_core.imaging.geospatial.orientation.orient_geographically] flips the raster axes
  so that the image faces the cardinal points, and is meant for export/presentation only.

Geographic flips are never applied by ``quicklook_rendering``: a quick look is a
filtered raster on an explicit grid, and flipping it would make the image disagree with
the grid and with any overlay expressed in channel pixels. Call
`orient_geographically` on an export/presentation copy instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypeAlias

import numpy as np
import numpy.typing as npt
from scipy.constants import speed_of_light

from perseo_core.geometry.angles import compute_incidence_angles, compute_look_angles
from perseo_core.geometry.coordinates.conversions import xyz2llh
from perseo_core.geometry.coordinates.ellipsoid import WGS84
from perseo_core.geometry.geocoding.direct import SensorLookDirection, direct_geocoding_monostatic
from perseo_core.geometry.velocities import compute_ground_velocity
from perseo_core.imaging.models import AZIMUTH_DIM, RANGE_DIM, SARDataModel, raise_on_invalid_sar_data

if TYPE_CHECKING:
    from perseo_core.geometry.navigation.trajectory import Trajectory
    from perseo_core.timing.precise_datetime import PreciseDateTime

__all__ = [
    "Projection",
    "SquareCellFactors",
    "compute_sar_data_model_footprint",
    "compute_square_cell_factors",
    "orient_geographically",
]

Projection: TypeAlias = Literal["GROUND RANGE", "SLANT RANGE"]
_VALID_PROJECTIONS = ("GROUND RANGE", "SLANT RANGE")

# Corner indexes in the documented clockwise [top-left, top-right, bottom-right, bottom-left] order.
_TOP_LEFT, _TOP_RIGHT, _BOTTOM_RIGHT, _BOTTOM_LEFT = 0, 1, 2, 3


@dataclass(frozen=True, slots=True)
class SquareCellFactors:
    """Subsampling factors producing square ground resolution cells.

    Attributes
    ----------
    azimuth : int
        integer subsampling factor along the azimuth (lines) axis
    range : float
        subsampling factor along the range (samples) axis, generally fractional
    cell_size_m : float
        square ground cell size in meters along both axes

    """

    azimuth: int
    range: float
    cell_size_m: float


def compute_sar_data_model_footprint(
    data: SARDataModel,
    trajectory: Trajectory,
    side_looking: SensorLookDirection,
    *,
    to_llh: bool = False,
) -> npt.NDArray[np.floating]:
    """Compute the footprint of a SAR data model on the ground.

    The four corners of the SAR data model are geocoded at altitude zero over the
    WGS84 ellipsoid using the provided trajectory. The returned corners follow the
    clockwise order top-left, top-right, bottom-right, bottom-left.

    Parameters
    ----------
    data : SARDataModel
        input SAR data model
    trajectory : Trajectory
        sensor trajectory related to the data model
    side_looking : SensorLookDirection
        sensor side looking direction, ``"LEFT"`` or ``"RIGHT"``
    to_llh : bool, optional
        if True, output corners are converted to (lat, lon, h) in degrees; otherwise
        ECEF (x, y, z) coordinates are returned, by default False

    Returns
    -------
    npt.NDArray[np.floating]
        ground coordinates of the four corners of the SAR data model, with shape
        (4, 3), in top-left, top-right, bottom-right, bottom-left order

    Raises
    ------
    ValueError
        if ``data`` is not a valid SAR data model or either axis is empty

    """
    raise_on_invalid_sar_data(data)
    azimuth_times = data[AZIMUTH_DIM].values
    range_times = data[RANGE_DIM].values
    if azimuth_times.size == 0 or range_times.size == 0:
        msg = "Cannot compute the footprint of a SAR data model with an empty axis."
        raise ValueError(msg)

    # Clockwise upper corners, top-left then top-right.
    upper_corners = direct_geocoding_monostatic(
        sensor_positions=trajectory.position(azimuth_times[0]),
        sensor_velocities=trajectory.velocity(azimuth_times[0]),
        range_times=np.array([range_times[0], range_times[-1]]),
        look_direction=side_looking,
        doppler_frequencies=0,
        wavelength=1,
        altitude=0,
    )
    # Clockwise lower corners, bottom-right then bottom-left.
    lower_corners = direct_geocoding_monostatic(
        sensor_positions=trajectory.position(azimuth_times[-1]),
        sensor_velocities=trajectory.velocity(azimuth_times[-1]),
        range_times=np.array([range_times[-1], range_times[0]]),
        look_direction=side_looking,
        doppler_frequencies=0,
        wavelength=1,
        altitude=0,
    )
    if to_llh:
        upper_corners = xyz2llh(upper_corners, radians=False)
        lower_corners = xyz2llh(lower_corners, radians=False)
    return np.r_[upper_corners, lower_corners]


def compute_square_cell_factors(
    trajectory: Trajectory,
    mid_azimuth_time: PreciseDateTime,
    mid_range_time: float,
    lines_step: float,
    samples_step: float,
    look_direction: SensorLookDirection,
    projection: Projection,
    subsampling_factor: int = 1,
) -> SquareCellFactors:
    """Compute azimuth and range subsampling factors for square ground cells.

    The range factor is chosen so that the ground spacing between output range samples
    equals the ground spacing between output azimuth lines, which is the azimuth
    sampling step times the integer azimuth factor. The requested
    ``subsampling_factor`` is an integer number of input azimuth lines; it is raised to
    ``max(requested, ceil(1 / aspect))`` when needed so that the range factor is at
    least one (no range upsampling) while keeping square ground cells. The returned
    ``azimuth`` may therefore be larger than the requested factor.

    The returned factors describe a single global output lattice. Compute them once and
    reuse them for any multi-tile layout, passing each window's global start through
    ``QuicklookGrid.from_factors(..., lines_start=..., samples_start=...)`` rather than
    recomputing the factors for each window.

    Parameters
    ----------
    trajectory : Trajectory
        channel trajectory
    mid_azimuth_time : PreciseDateTime
        mid-swath azimuth time
    mid_range_time : float
        mid-swath range time
    lines_step : float
        azimuth lines step, in seconds and strictly positive
    samples_step : float
        range samples step, in meters for ``"GROUND RANGE"`` projection or in seconds
        for ``"SLANT RANGE"`` projection, strictly positive
    look_direction : SensorLookDirection
        sensor side looking direction, ``"LEFT"`` or ``"RIGHT"``
    projection : Projection
        data projection, ``"GROUND RANGE"`` or ``"SLANT RANGE"``
    subsampling_factor : int, optional
        requested integer subsampling factor along azimuth, at least 1, by default 1

    Returns
    -------
    SquareCellFactors
        integer azimuth factor, fractional range factor and square ground cell size in
        meters

    Raises
    ------
    TypeError
        if ``subsampling_factor`` is not an integer
    ValueError
        if ``subsampling_factor`` is smaller than 1, if a sampling step is not a
        positive finite number, or if ``projection`` is not supported

    """
    requested = _validate_subsampling_factor(subsampling_factor)
    if not (np.isfinite(lines_step) and lines_step > 0):
        msg = f"lines_step must be a positive finite number, got {lines_step}."
        raise ValueError(msg)
    if not (np.isfinite(samples_step) and samples_step > 0):
        msg = f"samples_step must be a positive finite number, got {samples_step}."
        raise ValueError(msg)
    if projection not in _VALID_PROJECTIONS:
        msg = f"Invalid projection: {projection}. Must be one of {_VALID_PROJECTIONS}."
        raise ValueError(msg)

    look_angle = compute_look_angles(
        trajectory=trajectory,
        azimuth_time=mid_azimuth_time,
        range_times=mid_range_time,
        look_direction=look_direction,
    )
    incidence_angle = compute_incidence_angles(
        trajectory=trajectory,
        azimuth_time=mid_azimuth_time,
        range_times=mid_range_time,
        look_direction=look_direction,
    )
    ground_velocity = compute_ground_velocity(
        trajectory=trajectory,
        azimuth_time=mid_azimuth_time,
        look_angles_rad=look_angle,
    )
    az_sampling_step_m = float(ground_velocity) * lines_step
    if not (np.isfinite(az_sampling_step_m) and az_sampling_step_m > 0):
        msg = f"Ground azimuth sampling step must be a positive finite number, got {az_sampling_step_m}."
        raise ValueError(msg)

    if projection == "SLANT RANGE":
        rng_sampling_step_m = samples_step / np.sin(float(incidence_angle)) * speed_of_light / 2
    else:
        rng_sampling_step_m = samples_step
    aspect_ratio = az_sampling_step_m / rng_sampling_step_m
    if not (np.isfinite(aspect_ratio) and aspect_ratio > 0):
        msg = f"Ground sampling aspect ratio must be a positive finite number, got {aspect_ratio}."
        raise ValueError(msg)

    azimuth = max(requested, math.ceil(1.0 / aspect_ratio))
    return SquareCellFactors(
        azimuth=azimuth,
        range=aspect_ratio * azimuth,
        cell_size_m=az_sampling_step_m * azimuth,
    )


def orient_geographically(data: SARDataModel, corners: npt.NDArray[np.floating]) -> SARDataModel:
    """Orient a SAR data model along cardinal points using its corner coordinates.

    The raster keeps its original azimuth and range axes, oriented along the orbit
    heading; only the flips needed to align the axes with the cardinal points are
    applied, so that the image faces north-up and east-right. The actual geographical
    display is delegated to georeferencing tools (e.g. KML/KMZ viewers) using the
    corner coordinates.

    This is an export/presentation helper and must not be used during quick-look cache
    generation: flipping a quick look would make its pixel grid disagree with the
    generation grid and with overlays expressed in channel pixels.

    Parameters
    ----------
    data : SARDataModel
        SAR data model with ``azimuth`` and ``range`` dimensions
    corners : npt.NDArray[np.floating]
        (lat, lon) [deg] pairs of the pixels at current image corner positions
        ``[top-left, top-right, bottom-right, bottom-left]``

    Returns
    -------
    SARDataModel
        data with the required flips applied to both raster values and axis
        coordinates, preserving attributes

    Raises
    ------
    ValueError
        if ``data`` does not match the SARDataModel structure or the corners are not a
        (4, 2) array of valid (lat, lon) pairs

    """
    raise_on_invalid_sar_data(data)
    corner_array = np.asarray(corners, dtype=float)
    _validate_corners(corner_array)

    flip_azimuth, flip_range = _required_flips(corner_array)
    if flip_azimuth:
        data = data.isel({AZIMUTH_DIM: slice(None, None, -1)})
    if flip_range:
        data = data.isel({RANGE_DIM: slice(None, None, -1)})
    return data


def _validate_subsampling_factor(subsampling_factor: object) -> int:
    """Validate and normalize the requested integer subsampling factor."""
    if isinstance(subsampling_factor, bool) or not isinstance(subsampling_factor, (int, np.integer)):
        msg = f"subsampling_factor must be an integer, got {subsampling_factor!r}."
        raise TypeError(msg)
    requested = int(subsampling_factor)
    if requested < 1:
        msg = f"subsampling_factor must be at least 1, got {requested}."
        raise ValueError(msg)
    return requested


def _validate_corners(corners: npt.NDArray[np.floating]) -> None:
    """Validate lat/lon corner coordinates."""
    if corners.shape != (4, 2):
        msg = f"Corners must be a (4, 2) array of (lat, lon) pairs, got shape {corners.shape}."
        raise ValueError(msg)
    latitudes, longitudes = corners[:, 0], corners[:, 1]
    if not np.all((latitudes >= -90.0) & (latitudes <= 90.0)):
        msg = f"Latitudes must be within [-90, 90], got {latitudes}."
        raise ValueError(msg)
    if not np.all((longitudes >= -180.0) & (longitudes <= 180.0)):
        msg = f"Longitudes must be within [-180, 180], got {longitudes}."
        raise ValueError(msg)


def _required_flips(corners: npt.NDArray[np.floating]) -> tuple[bool, bool]:
    """Derive the flips needed to align the raster axes with the cardinal points.

    The image ``up`` direction is the average azimuth of the two vertical edges, while
    the image ``right`` direction is the average azimuth of the two horizontal edges.
    A flip is needed when the up direction has a southward component (negative north
    component) or the right direction has a westward component (negative east
    component).
    """
    top_left = corners[_TOP_LEFT]
    top_right = corners[_TOP_RIGHT]
    bottom_left = corners[_BOTTOM_LEFT]
    bottom_right = corners[_BOTTOM_RIGHT]

    up_azimuth = _vector_mean_azimuth((bottom_left, top_left), (bottom_right, top_right))
    right_azimuth = _vector_mean_azimuth((top_left, top_right), (bottom_left, bottom_right))

    flip_azimuth = np.cos(np.deg2rad(up_azimuth)) < 0.0
    flip_range = np.sin(np.deg2rad(right_azimuth)) < 0.0
    return flip_azimuth, flip_range


def _vector_mean_azimuth(
    *segments: tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]],
) -> float:
    """Average the forward azimuths of the input segments, robust to the 0/360 wrap-around."""
    sin_sum = 0.0
    cos_sum = 0.0
    for start, end in segments:
        # WGS84.inv takes (lon, lat) and returns the forward azimuth in degrees,
        # measured clockwise from north.
        azimuth = WGS84.inv(start[1], start[0], end[1], end[0])[0]
        sin_sum += np.sin(np.deg2rad(azimuth))
        cos_sum += np.cos(np.deg2rad(azimuth))
    return float(np.rad2deg(np.arctan2(sin_sum, cos_sum)) % 360.0)
