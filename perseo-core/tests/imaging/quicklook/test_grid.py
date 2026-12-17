# SPDX-FileCopyrightText: Aresys S.r.l. <info@aresys.it>
# SPDX-License-Identifier: MIT

"""Tests for the quicklook output grid."""

from __future__ import annotations

import numpy as np
import pytest

from perseo_core.imaging.quicklook.grid import AxisGrid, QuicklookGrid
from perseo_core.timing.precise_datetime import PreciseDateTime


class TestAxisGridValidation:
    @pytest.mark.parametrize("factor", [0.0, -1.0, np.inf, np.nan])
    def test_rejects_invalid_factor(self, factor: float) -> None:
        with pytest.raises(ValueError, match="Subsampling factor"):
            AxisGrid(factor=factor)

    @pytest.mark.parametrize("start", [-1.0, np.inf, np.nan])
    def test_rejects_invalid_start(self, start: float) -> None:
        with pytest.raises(ValueError, match="Window start"):
            AxisGrid(factor=2.0, start=start)

    def test_rejects_negative_count(self) -> None:
        with pytest.raises(ValueError, match="Output count"):
            AxisGrid(factor=2.0, count=-1)


class TestAxisGrid:
    def test_global_lattice_positions(self) -> None:
        grid = AxisGrid(factor=2.0)
        assert grid.size(5) == 3
        np.testing.assert_array_equal(grid.indexes(5), [0, 1, 2])
        np.testing.assert_array_equal(grid.global_positions(5), [0.0, 2.0, 4.0])
        np.testing.assert_array_equal(grid.local_positions(5), [0.0, 2.0, 4.0])

    def test_fractional_factor_positions(self) -> None:
        grid = AxisGrid(factor=2.5)
        assert grid.size(5) == 2
        np.testing.assert_allclose(grid.global_positions(5), [0.0, 2.5])
        np.testing.assert_allclose(grid.local_positions(5), [0.0, 2.5])

    def test_start_shifts_global_indexes_and_local_positions(self) -> None:
        grid = AxisGrid(factor=2.0, start=4.0)
        assert grid.size(4) == 2
        np.testing.assert_array_equal(grid.indexes(4), [2, 3])
        np.testing.assert_array_equal(grid.global_positions(4), [4.0, 6.0])
        np.testing.assert_array_equal(grid.local_positions(4), [0.0, 2.0])

    def test_unaligned_start_keeps_global_lattice(self) -> None:
        grid = AxisGrid(factor=2.0, start=3.0)
        # lattice positions inside [3, 8) are 4 and 6, i.e. global output 2 and 3
        assert grid.size(5) == 2
        np.testing.assert_array_equal(grid.indexes(5), [2, 3])
        np.testing.assert_array_equal(grid.global_positions(5), [4.0, 6.0])
        np.testing.assert_array_equal(grid.local_positions(5), [1.0, 3.0])

    def test_explicit_count_truncates_output(self) -> None:
        grid = AxisGrid(factor=2.0, start=0.0, count=2)
        assert grid.size(10) == 2
        np.testing.assert_array_equal(grid.indexes(10), [0, 1])

    def test_count_larger_than_window_raises(self) -> None:
        grid = AxisGrid(factor=2.0, count=3)
        with pytest.raises(ValueError, match="Requested 3 output samples"):
            grid.size(4)

    def test_negative_window_length_raises(self) -> None:
        with pytest.raises(ValueError, match="Window length"):
            AxisGrid(factor=2.0).size(-1)

    def test_empty_window_has_no_output(self) -> None:
        grid = AxisGrid(factor=4.0, start=1.0)
        assert grid.size(2) == 0
        assert grid.global_positions(2).size == 0

    def test_coords_interpolate_at_local_positions(self) -> None:
        grid = AxisGrid(factor=2.0, start=4.0)
        coords = np.array([10.0, 11.0, 12.0, 13.0])
        np.testing.assert_allclose(grid.coords(coords, 4), [10.0, 12.0])

    def test_coords_fractional_positions(self) -> None:
        grid = AxisGrid(factor=2.5)
        coords = np.arange(5, dtype=float) * 10.0
        np.testing.assert_allclose(grid.coords(coords, 5), [0.0, 25.0])

    def test_coords_datetime_axis(self) -> None:
        grid = AxisGrid(factor=2.0)
        coords = np.array(["2024-01-01T00:00:00", "2024-01-01T00:00:10", "2024-01-01T00:00:20"], dtype="datetime64[s]")
        result = grid.coords(coords, 3)
        np.testing.assert_array_equal(result, coords[[0, 2]])

    def test_coords_object_axis(self) -> None:
        base = PreciseDateTime.from_numeric_datetime(2024, 1, 1)
        coords = np.array([base + index for index in range(3)], dtype=object)
        grid = AxisGrid(factor=2.0)
        result = grid.coords(coords, 3)
        assert result[0] == coords[0]
        assert result[1] == coords[2]

    def test_coords_wrong_length_raises(self) -> None:
        with pytest.raises(ValueError, match="Axis coordinates count"):
            AxisGrid(factor=2.0).coords(np.zeros(3), 4)


class TestQuicklookGrid:
    def test_from_factors(self) -> None:
        grid = QuicklookGrid.from_factors(
            1.0,
            5.9,
            lines_start=10.0,
            samples_start=20.0,
            lines_out=2,
            samples_out=3,
            cell_size_m=14.0,
        )
        assert grid.lines_factor == 1.0
        assert grid.samples_factor == 5.9
        assert grid.lines == AxisGrid(factor=1.0, start=10.0, count=2)
        assert grid.samples == AxisGrid(factor=5.9, start=20.0, count=3)
        assert grid.cell_size_m == 14.0

    def test_shape(self) -> None:
        grid = QuicklookGrid.from_factors(1.0, 5.9)
        assert grid.shape(20000, 20000) == (20000, 3390)

    def test_resolved_fills_counts(self) -> None:
        grid = QuicklookGrid.from_factors(2.0, 2.5)
        resolved = grid.resolved(5, 5)
        assert resolved.lines.count == 3
        assert resolved.samples.count == 2
        assert resolved.shape(5, 5) == (3, 2)
        assert resolved.cell_size_m == grid.cell_size_m

    def test_resolved_can_be_called_again(self) -> None:
        resolved = QuicklookGrid.from_factors(2.0, 2.5).resolved(5, 5)
        assert resolved.resolved(5, 5) == resolved

    def test_resolved_keeps_explicit_count(self) -> None:
        grid = QuicklookGrid.from_factors(2.0, 2.0, lines_out=1, samples_out=2)
        resolved = grid.resolved(10, 10)
        assert resolved.lines.count == 1
        assert resolved.samples.count == 2

    @pytest.mark.parametrize("cell_size_m", [0.0, -1.0, np.inf, np.nan])
    def test_rejects_invalid_cell_size(self, cell_size_m: float) -> None:
        with pytest.raises(ValueError, match="Cell size"):
            QuicklookGrid.from_factors(1.0, 1.0, cell_size_m=cell_size_m)

    def test_adjacent_windows_cover_global_lattice_without_drift(self) -> None:
        factor = 5.9
        n_pixels = 20000
        full = AxisGrid(factor=factor)
        full_indexes = full.indexes(n_pixels)

        strip = 512
        starts = list(range(0, n_pixels, strip))
        indexes = []
        positions = []
        for start in starts:
            length = min(strip, n_pixels - start)
            window = AxisGrid(factor=factor, start=float(start))
            window_indexes = window.indexes(length)
            indexes.append(window_indexes)
            positions.append(window.global_positions(length))
        np.testing.assert_array_equal(np.concatenate(indexes), full_indexes)
        np.testing.assert_array_equal(np.concatenate(positions), full.global_positions(n_pixels))
