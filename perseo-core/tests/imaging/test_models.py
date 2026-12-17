# SPDX-FileCopyrightText: Aresys S.r.l. <info@aresys.it>
# SPDX-License-Identifier: MIT

"""Tests for the SAR data model."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from perseo_core.imaging.models import (
    SARDataModel,
    create_sar_data_model,
    interpolate_axis_coords,
    raise_on_invalid_sar_data,
)
from perseo_core.timing.precise_datetime import PreciseDateTime


def _azimuth_times(count: int, step: float = 1.0) -> np.ndarray:
    base = PreciseDateTime.from_numeric_datetime(2024, 1, 1)
    return np.array([base + index * step for index in range(count)], dtype=object)


class TestCreateSarDataModel:
    def test_creates_sar_data_model(self) -> None:
        raster = np.arange(6, dtype=float).reshape(2, 3)
        azimuth_times = _azimuth_times(2)
        range_coords = np.array([0.0, 2.5, 5.0])
        data = create_sar_data_model(raster, azimuth_times, range_coords)
        assert isinstance(data, xr.DataArray)
        assert isinstance(data, SARDataModel)
        assert data.dims == ("azimuth", "range")
        assert data.shape == (2, 3)
        assert data.azimuth.dtype == object
        assert data.azimuth.values[1] == azimuth_times[1]
        np.testing.assert_allclose(data.range.values, range_coords)

    def test_accepts_non_time_axes(self) -> None:
        raster = np.ones((2, 3))
        data = create_sar_data_model(raster, np.array([45.0, 45.1]), np.array([9.0, 9.1, 9.2]))
        assert data.azimuth.dtype == np.float64
        raise_on_invalid_sar_data(data)

    def test_rejects_non_2d_raster(self) -> None:
        with pytest.raises(ValueError, match="two-dimensional"):
            create_sar_data_model(np.zeros(3), _azimuth_times(3), np.zeros(3))

    def test_rejects_mismatched_azimuth(self) -> None:
        with pytest.raises(ValueError, match="Azimuth coordinates count"):
            create_sar_data_model(np.zeros((2, 3)), _azimuth_times(3), np.zeros(3))

    def test_rejects_mismatched_range(self) -> None:
        with pytest.raises(ValueError, match="Range coordinates count"):
            create_sar_data_model(np.zeros((2, 3)), _azimuth_times(2), np.zeros(2))


class TestRaiseOnInvalidSarData:
    def test_accepts_valid_model(self) -> None:
        data = create_sar_data_model(np.zeros((2, 2)), _azimuth_times(2), np.zeros(2))
        raise_on_invalid_sar_data(data)

    def test_accepts_any_coordinate_dtype(self) -> None:
        data = xr.DataArray(
            np.zeros((2, 2)),
            dims=("azimuth", "range"),
            coords={"azimuth": np.array([10.0, 20.0]), "range": np.array([0, 1])},
        )
        raise_on_invalid_sar_data(data)

    def test_rejects_wrong_dims(self) -> None:
        data = xr.DataArray(np.zeros((2, 2)), dims=("x", "y"))
        with pytest.raises(ValueError, match="dimensions"):
            raise_on_invalid_sar_data(data)

    def test_rejects_missing_azimuth_coord(self) -> None:
        data = xr.DataArray(np.zeros((2, 2)), dims=("azimuth", "range"), coords={"range": np.zeros(2)})
        with pytest.raises(ValueError, match="Missing azimuth"):
            raise_on_invalid_sar_data(data)

    def test_rejects_missing_range_coord(self) -> None:
        data = xr.DataArray(np.zeros((2, 2)), dims=("azimuth", "range"), coords={"azimuth": np.zeros(2)})
        with pytest.raises(ValueError, match="Missing range"):
            raise_on_invalid_sar_data(data)


class TestInterpolateAxisCoords:
    def test_float_interpolation(self) -> None:
        coords = np.array([0.0, 10.0])
        positions = np.array([0.0, 0.25, 0.5, 1.0])
        np.testing.assert_allclose(interpolate_axis_coords(coords, positions), [0.0, 2.5, 5.0, 10.0])

    def test_integer_positions_select_exact_coordinates(self) -> None:
        coords = np.array([3.0, 7.0, 11.0])
        result = interpolate_axis_coords(coords, np.array([0.0, 2.0]))
        np.testing.assert_array_equal(result, [3.0, 11.0])

    def test_integer_positions_keep_object_instances(self) -> None:
        coords = _azimuth_times(3)
        result = interpolate_axis_coords(coords, np.array([0.0, 2.0]))
        assert result[0] is coords[0]
        assert result[1] is coords[2]

    def test_precise_datetime_interpolation(self) -> None:
        start = PreciseDateTime.from_numeric_datetime(2024, 1, 1)
        end = PreciseDateTime.from_numeric_datetime(2024, 1, 2)
        coords = np.array([start, end], dtype=object)
        result = interpolate_axis_coords(coords, np.array([0.5]))
        assert result[0] == start + 0.5 * (end - start)

    def test_datetime64_interpolation(self) -> None:
        coords = np.array(["2024-01-01T00:00:00", "2024-01-01T00:00:10"], dtype="datetime64[s]")
        result = interpolate_axis_coords(coords, np.array([0.5]))
        assert result[0] == np.datetime64("2024-01-01T00:00:05", "s")

    def test_float32_axis_keeps_dtype(self) -> None:
        coords = np.array([0.0, 10.0], dtype=np.float32)
        result = interpolate_axis_coords(coords, np.array([0.25]))
        assert result.dtype == np.float32
        np.testing.assert_allclose(result, [2.5])

    def test_single_coordinate(self) -> None:
        coords = np.array([5.0])
        result = interpolate_axis_coords(coords, np.array([0.0, 2.5]))
        np.testing.assert_allclose(result, [5.0, 5.0])
        assert result.size == 2

    def test_positions_are_clamped_to_axis(self) -> None:
        coords = np.array([0.0, 10.0])
        result = interpolate_axis_coords(coords, np.array([-1.0, 0.5, 4.0]))
        np.testing.assert_allclose(result, [0.0, 5.0, 10.0])

    def test_empty_positions(self) -> None:
        result = interpolate_axis_coords(np.array([0.0, 10.0]), np.array([]))
        assert result.shape == (0,)

    def test_empty_axis_raises(self) -> None:
        with pytest.raises(ValueError, match="empty axis"):
            interpolate_axis_coords(np.array([]), np.array([0.0]))

    def test_non_monotonic_burst_overlap(self) -> None:
        coords = np.array([0.0, 2.0, 1.0], dtype=float)
        positions = np.array([0.5, 1.5])
        np.testing.assert_allclose(interpolate_axis_coords(coords, positions), [1.0, 1.5])
