# SPDX-FileCopyrightText: Aresys S.r.l. <info@aresys.it>
# SPDX-License-Identifier: MIT

"""Tests for the quicklook output grid."""

from __future__ import annotations

import numpy as np
import pytest

from perseo_core.imaging.quicklook.grid import AxisGrid, QuicklookGrid


class TestAxisGridValidation:
    @pytest.mark.parametrize("factor", [0.0, -1.0, np.inf, np.nan])
    def test_rejects_invalid_factor(self, factor: float) -> None:
        with pytest.raises(ValueError, match="Subsampling factor"):
            AxisGrid(factor=factor)

    @pytest.mark.parametrize("start", [-1.0, -0.5, np.inf, -np.inf, np.nan])
    def test_rejects_invalid_start(self, start: float) -> None:
        with pytest.raises(ValueError, match="Window start"):
            AxisGrid(factor=2.0, start=start)

    @pytest.mark.parametrize("count", [-1, -5])
    def test_rejects_negative_count(self, count: int) -> None:
        with pytest.raises(ValueError, match="Output count"):
            AxisGrid(factor=2.0, count=count)


class TestAxisGrid:
    def test_global_lattice_positions(self) -> None:
        grid = AxisGrid(factor=2.0)
        layout = grid.resolve(5)
        assert grid.size(5) == 3
        assert layout.factor == 2.0
        assert layout.start == 0.0
        np.testing.assert_array_equal(layout.indexes, [0, 1, 2])
        np.testing.assert_array_equal(layout.global_positions, [0.0, 2.0, 4.0])
        np.testing.assert_array_equal(layout.local_positions, [0.0, 2.0, 4.0])

    def test_fractional_factor_positions(self) -> None:
        grid = AxisGrid(factor=2.5)
        assert grid.size(5) == 2
        layout = grid.resolve(5)
        np.testing.assert_allclose(layout.global_positions, [0.0, 2.5])
        np.testing.assert_allclose(layout.local_positions, [0.0, 2.5])

    def test_start_shifts_global_indexes_and_local_positions(self) -> None:
        grid = AxisGrid(factor=2.0, start=4.0)
        assert grid.size(4) == 2
        layout = grid.resolve(4)
        np.testing.assert_array_equal(layout.indexes, [2, 3])
        np.testing.assert_array_equal(layout.global_positions, [4.0, 6.0])
        np.testing.assert_array_equal(layout.local_positions, [0.0, 2.0])

    def test_unaligned_start_keeps_global_lattice(self) -> None:
        grid = AxisGrid(factor=2.0, start=3.0)
        # lattice positions inside [3, 8) are 4 and 6, i.e. global output 2 and 3
        assert grid.size(5) == 2
        layout = grid.resolve(5)
        np.testing.assert_array_equal(layout.indexes, [2, 3])
        np.testing.assert_array_equal(layout.global_positions, [4.0, 6.0])
        np.testing.assert_array_equal(layout.local_positions, [1.0, 3.0])

    def test_explicit_count_truncates_output(self) -> None:
        grid = AxisGrid(factor=2.0, start=0.0, count=2)
        assert grid.size(10) == 2
        np.testing.assert_array_equal(grid.resolve(10).indexes, [0, 1])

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
        assert grid.resolve(2).global_positions.size == 0

    def test_zero_count_selects_no_output(self) -> None:
        grid = AxisGrid(factor=2.0, count=0)
        assert grid.size(10) == 0
        assert grid.resolve(10).indexes.size == 0


class TestAxisGridProperties:
    def test_lattice_selection_invariants(self) -> None:
        rng = np.random.default_rng(20261222)
        for _ in range(200):
            factor = 10 ** rng.uniform(-1.0, 1.5)
            start = rng.uniform(0.0, 50.0)
            n_pixels = int(rng.integers(0, 60))
            grid = AxisGrid(factor=factor, start=start)

            layout = grid.resolve(n_pixels)
            indexes = layout.indexes
            global_positions = layout.global_positions
            local_positions = layout.local_positions

            assert layout.factor == factor
            assert layout.start == start
            assert grid.size(n_pixels) == indexes.size
            assert np.all(indexes >= 0)
            assert np.all(np.diff(indexes) > 0)
            np.testing.assert_array_equal(global_positions, indexes * factor)
            np.testing.assert_array_equal(local_positions, global_positions - start)

            if indexes.size:
                first = int(indexes[0])
                last = int(indexes[-1])
                assert first * factor >= start
                assert (first - 1) * factor < start
                assert last * factor < start + n_pixels
                assert (last + 1) * factor >= start + n_pixels

    def test_explicit_count_keeps_prefix_without_moving_samples(self) -> None:
        rng = np.random.default_rng(20261223)
        for _ in range(200):
            factor = 10 ** rng.uniform(-1.0, 1.5)
            start = rng.uniform(0.0, 50.0)
            n_pixels = int(rng.integers(0, 60))
            full = AxisGrid(factor=factor, start=start)
            available = full.size(n_pixels)
            count = int(rng.integers(0, max(available, 1) + 1))
            if count > available:
                continue

            capped = AxisGrid(factor=factor, start=start, count=count)
            capped_layout = capped.resolve(n_pixels)
            full_layout = full.resolve(n_pixels)
            indexes = capped_layout.indexes
            assert capped.size(n_pixels) == count
            assert indexes.size == count
            np.testing.assert_array_equal(indexes, full_layout.indexes[:count])
            np.testing.assert_array_equal(capped_layout.global_positions, full_layout.global_positions[:count])
            np.testing.assert_array_equal(capped_layout.local_positions, full_layout.local_positions[:count])

    def test_adjacent_windows_concatenate_to_combined_window(self) -> None:
        rng = np.random.default_rng(20261224)
        for _ in range(200):
            factor = 10 ** rng.uniform(-1.0, 1.5)
            start = rng.uniform(0.0, 50.0)
            n_pixels = int(rng.integers(1, 60))
            split = int(rng.integers(0, n_pixels + 1))

            whole = AxisGrid(factor=factor, start=start)
            left = AxisGrid(factor=factor, start=start)
            right = AxisGrid(factor=factor, start=start + split)

            combined = np.concatenate([left.resolve(split).indexes, right.resolve(n_pixels - split).indexes])
            np.testing.assert_array_equal(combined, whole.resolve(n_pixels).indexes)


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
        assert grid.lines.factor == 1.0
        assert grid.samples.factor == 5.9
        assert grid.lines == AxisGrid(factor=1.0, start=10.0, count=2)
        assert grid.samples == AxisGrid(factor=5.9, start=20.0, count=3)
        assert grid.cell_size_m == 14.0

    def test_shape(self) -> None:
        grid = QuicklookGrid.from_factors(1.0, 5.9)
        assert grid.shape(20000, 20000) == (20000, 3390)

    def test_resolve_fills_layout(self) -> None:
        grid = QuicklookGrid.from_factors(2.0, 2.5, cell_size_m=14.0)
        layout = grid.resolve(5, 5)
        assert layout.lines.indexes.size == 3
        assert layout.samples.indexes.size == 2
        assert layout.lines.factor == 2.0
        assert layout.samples.factor == 2.5
        assert layout.lines.start == 0.0
        assert layout.samples.start == 0.0
        assert layout.cell_size_m == 14.0

    def test_resolve_is_repeatable(self) -> None:
        grid = QuicklookGrid.from_factors(2.0, 2.5)
        first = grid.resolve(5, 5)
        second = grid.resolve(5, 5)
        np.testing.assert_array_equal(first.lines.indexes, second.lines.indexes)
        np.testing.assert_array_equal(first.samples.indexes, second.samples.indexes)
        np.testing.assert_array_equal(first.lines.local_positions, second.lines.local_positions)
        np.testing.assert_array_equal(first.samples.local_positions, second.samples.local_positions)

    def test_resolve_keeps_explicit_count(self) -> None:
        grid = QuicklookGrid.from_factors(2.0, 2.0, lines_out=1, samples_out=2)
        layout = grid.resolve(10, 10)
        assert layout.lines.indexes.size == 1
        assert layout.samples.indexes.size == 2

    def test_adjacent_windows_cover_global_lattice_without_drift(self) -> None:
        factor = 5.9
        n_pixels = 20000
        full = AxisGrid(factor=factor)
        full_layout = full.resolve(n_pixels)

        strip = 512
        starts = list(range(0, n_pixels, strip))
        indexes = []
        positions = []
        for start in starts:
            length = min(strip, n_pixels - start)
            window = AxisGrid(factor=factor, start=float(start))
            window_layout = window.resolve(length)
            indexes.append(window_layout.indexes)
            positions.append(window_layout.global_positions)
        np.testing.assert_array_equal(np.concatenate(indexes), full_layout.indexes)
        np.testing.assert_array_equal(np.concatenate(positions), full_layout.global_positions)
