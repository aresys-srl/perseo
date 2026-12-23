# SPDX-FileCopyrightText: Aresys S.r.l. <info@aresys.it>
# SPDX-License-Identifier: MIT

"""Tests for quicklook kernels."""

from __future__ import annotations

import tracemalloc
from typing import Literal

import numpy as np
import pytest

from perseo_core.imaging.models import SARDataModel, create_sar_data_model
from perseo_core.imaging.quicklook.grid import AxisGrid, QuicklookGrid, QuicklookLayout
from perseo_core.imaging.quicklook.kernels import (
    BoxKernel,
    DecimationKernel,
    GaussianKernel,
    QuicklookKernel,
    Uniform1DKernel,
)
from perseo_core.timing.precise_datetime import PreciseDateTime

DATA_4X4 = np.arange(1, 17, dtype=float).reshape(4, 4)


def _make_data(
    raster: np.ndarray,
    azimuth_step: float = 1.0,
    range_step: float = 1.0,
) -> SARDataModel:
    azimuth_times = np.array(
        [PreciseDateTime.from_numeric_datetime(2024, 1, 1) + index * azimuth_step for index in range(raster.shape[0])],
        dtype=object,
    )
    range_coords = np.arange(raster.shape[1], dtype=float) * range_step
    return create_sar_data_model(raster, azimuth_times, range_coords)


def _grid(
    lines_factor: float,
    samples_factor: float,
    *,
    lines_start: float = 0.0,
    samples_start: float = 0.0,
    lines_out: int | None = None,
    samples_out: int | None = None,
    cell_size_m: float | None = None,
) -> QuicklookGrid:
    return QuicklookGrid.from_factors(
        lines_factor,
        samples_factor,
        lines_start=lines_start,
        samples_start=samples_start,
        lines_out=lines_out,
        samples_out=samples_out,
        cell_size_m=cell_size_m,
    )


def _resolve(
    data: SARDataModel,
    lines_factor: float,
    samples_factor: float,
    *,
    lines_start: float = 0.0,
    samples_start: float = 0.0,
    lines_out: int | None = None,
    samples_out: int | None = None,
    cell_size_m: float | None = None,
) -> QuicklookLayout:
    grid = _grid(
        lines_factor,
        samples_factor,
        lines_start=lines_start,
        samples_start=samples_start,
        lines_out=lines_out,
        samples_out=samples_out,
        cell_size_m=cell_size_m,
    )
    return grid.resolve(*data.shape)


def _apply(
    kernel: QuicklookKernel,
    data: SARDataModel,
    lines_factor: float,
    samples_factor: float,
    *,
    lines_start: float = 0.0,
    samples_start: float = 0.0,
    lines_out: int | None = None,
    samples_out: int | None = None,
    cell_size_m: float | None = None,
) -> SARDataModel:
    layout = _resolve(
        data,
        lines_factor,
        samples_factor,
        lines_start=lines_start,
        samples_start=samples_start,
        lines_out=lines_out,
        samples_out=samples_out,
        cell_size_m=cell_size_m,
    )
    return kernel.apply(data, layout)


class TestBoxKernel:
    def test_known_values_constant_edges(self) -> None:
        result = _apply(BoxKernel(edge_mode="constant"), _make_data(DATA_4X4), 2.0, 2.0)
        # window covers 3 pixels with nominal normalization, edges are attenuated
        np.testing.assert_allclose(result.values, [[14 / 9, 10 / 3], [19 / 3, 11]])

    def test_nearest_edges_preserve_constant_raster(self) -> None:
        result = _apply(BoxKernel(edge_mode="nearest"), _make_data(np.ones((8, 8))), 2.0, 2.0)
        np.testing.assert_allclose(result.values, 1.0)

    def test_reflect_edges_preserve_constant_raster(self) -> None:
        result = _apply(BoxKernel(edge_mode="reflect"), _make_data(np.ones((8, 8))), 2.5, 2.5)
        np.testing.assert_allclose(result.values, 1.0)

    def test_default_edge_mode_is_nearest(self) -> None:
        raster = np.ones((8, 8))
        default = _apply(BoxKernel(), _make_data(raster), 2.0, 2.0)
        nearest = _apply(BoxKernel(edge_mode="nearest"), _make_data(raster), 2.0, 2.0)
        np.testing.assert_array_equal(default.values, nearest.values)
        np.testing.assert_allclose(default.values, 1.0)

    def test_integer_positions_keep_exact_coordinates(self) -> None:
        data = _make_data(DATA_4X4, azimuth_step=10.0, range_step=5.0)
        result = _apply(BoxKernel(), data, 2.0, 2.0)
        assert result.azimuth.values[0] == data.azimuth.values[0]
        assert result.azimuth.values[1] == data.azimuth.values[2]
        np.testing.assert_allclose(result.range.values, [0.0, 10.0])

    def test_fractional_positions_interpolate_coordinates(self) -> None:
        data = _make_data(np.ones((5, 5)), azimuth_step=10.0, range_step=5.0)
        result = _apply(BoxKernel(), data, 2.5, 2.5)
        # position 2.5 interpolates between pixels 2 and 3
        expected_azimuth = data.azimuth.values[2] + 0.5 * (data.azimuth.values[3] - data.azimuth.values[2])
        assert result.azimuth.values[1] == expected_azimuth
        np.testing.assert_allclose(result.range.values, [0.0, 12.5])

    def test_float_subsampling_factor_shape(self) -> None:
        result = _apply(BoxKernel(), _make_data(np.ones((5, 5))), 2.5, 2.5)
        assert result.shape == (2, 2)

    def test_attrs_are_preserved(self) -> None:
        data = _make_data(DATA_4X4)
        data.attrs["units"] = "sigma0"
        result = _apply(BoxKernel(), data, 2.0, 2.0)
        assert result.attrs["units"] == "sigma0"

    def test_no_dense_meshgrid_is_built(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _fail(*_args: object, **_kwargs: object) -> None:
            msg = "np.meshgrid must not be used"
            raise AssertionError(msg)

        monkeypatch.setattr(np, "meshgrid", _fail)
        data = _make_data(DATA_4X4)
        _apply(BoxKernel(), data, 2.0, 2.0)
        _apply(GaussianKernel(), data, 2.0, 2.0)

    def test_prepare_is_reusable_across_strips(self) -> None:
        raster = np.random.default_rng(0).random((20, 15))
        data = _make_data(raster)
        layout = _resolve(data, 2.0, 2.5)
        kernel = BoxKernel()
        n_lines, n_samples = data.shape
        prepared = kernel.prepare(n_lines, n_samples, layout)
        expected = kernel.apply(data, layout)
        first = kernel.apply_prepared(data, prepared)
        second = kernel.apply_prepared(data, prepared)
        np.testing.assert_array_equal(first.values, expected.values)
        np.testing.assert_array_equal(second.values, expected.values)

    def test_prepare_rejects_data_with_wrong_shape(self) -> None:
        kernel = BoxKernel()
        prepared = kernel.prepare(4, 4, _grid(2.0, 2.0).resolve(4, 4))
        with pytest.raises(ValueError, match="does not match the input data shape"):
            kernel.apply_prepared(_make_data(np.ones((5, 4))), prepared)

    def test_banded_filter_has_expected_nnz(self) -> None:
        # factor 5.9 has threshold t = floor(5.9 / 2) + 1 = 3, so 5 samples per interior row
        n_lines, n_samples = 512, 20000
        layout = _grid(1.0, 5.9).resolve(n_lines, n_samples)
        prepared = BoxKernel().prepare(n_lines, n_samples, layout)
        assert prepared.azimuth.shape == (512, 512)
        assert prepared.azimuth.nnz == 512
        assert prepared.range_transposed.shape == (20000, 3390)
        # a strict window of width 2 * 3 contains 5 integer samples on the lattice and 6
        # on fractional positions
        assert 3390 * 5 <= prepared.range_transposed.nnz <= 3390 * 6

    def test_filter_build_peak_memory_on_wide_strip(self) -> None:
        n_lines, n_samples = 512, 20000
        layout = _grid(1.0, 5.9).resolve(n_lines, n_samples)
        tracemalloc.start()
        try:
            BoxKernel().prepare(n_lines, n_samples, layout)
            GaussianKernel().prepare(n_lines, n_samples, layout)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < 200 * 1024 * 1024

    @pytest.mark.parametrize("edge_mode", ["constant", "nearest", "reflect"])
    def test_edge_modes_match_integer_window_statistics(
        self, edge_mode: Literal["constant", "nearest", "reflect"]
    ) -> None:
        raster = np.random.default_rng(1).random((9, 11))
        result = _apply(BoxKernel(edge_mode=edge_mode), _make_data(raster), 4.0, 5.0).values
        # compare with direct mean over the nominal window
        t_line = int(np.floor(4.0 / 2)) + 1
        t_sample = int(np.floor(5.0 / 2)) + 1
        expected = np.zeros_like(result)
        for i, line in enumerate(range(0, 9, 4)):
            for j, sample in enumerate(range(0, 11, 5)):
                rows = np.arange(line - t_line + 1, line + t_line)
                cols = np.arange(sample - t_sample + 1, sample + t_sample)
                if edge_mode == "constant":
                    total = sum(raster[r, c] for r in rows for c in cols if 0 <= r < 9 and 0 <= c < 11)
                    expected[i, j] = total / ((2 * t_line - 1) * (2 * t_sample - 1))
                elif edge_mode == "nearest":
                    rows = np.clip(rows, 0, 8)
                    cols = np.clip(cols, 0, 10)
                    expected[i, j] = raster[np.ix_(rows, cols)].mean()
                else:
                    mirrored_rows = np.mod(rows, 18)
                    rows = np.where(mirrored_rows < 9, mirrored_rows, 17 - mirrored_rows)
                    mirrored_cols = np.mod(cols, 22)
                    cols = np.where(mirrored_cols < 11, mirrored_cols, 21 - mirrored_cols)
                    expected[i, j] = raster[np.ix_(rows, cols)].mean()
        np.testing.assert_allclose(result, expected)

    def test_unknown_edge_mode_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown edge_mode"):
            BoxKernel(edge_mode="wrap")  # type: ignore[arg-type]

    def test_unknown_nan_policy_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown nan_policy"):
            BoxKernel(nan_policy="zero")  # type: ignore[arg-type]


class TestNanPolicy:
    def _data(self) -> SARDataModel:
        raster = np.ones((4, 4))
        raster[1, 1] = np.nan
        return _make_data(raster)

    @pytest.mark.parametrize("kernel_class", [BoxKernel, GaussianKernel, Uniform1DKernel])
    def test_propagate_spreads_nan(self, kernel_class: type[BoxKernel | GaussianKernel | Uniform1DKernel]) -> None:
        result = _apply(kernel_class(), self._data(), 2.0, 2.0)
        assert np.isnan(result.values).any()

    @pytest.mark.parametrize("kernel_class", [BoxKernel, GaussianKernel, Uniform1DKernel])
    def test_ignore_excludes_nan_and_renormalizes(
        self, kernel_class: type[BoxKernel | GaussianKernel | Uniform1DKernel]
    ) -> None:
        data = self._data()
        result = _apply(kernel_class(nan_policy="ignore"), data, 2.0, 2.0)
        # all valid samples are 1, so excluding the NaN must recover 1 everywhere
        assert not np.isnan(result.values).any()
        np.testing.assert_allclose(result.values, 1.0)

    def test_all_nan_window_becomes_zero_for_ignore(self) -> None:
        data = _make_data(np.full((4, 4), np.nan))
        result = _apply(BoxKernel(nan_policy="ignore"), data, 2.0, 2.0)
        np.testing.assert_array_equal(result.values, 0.0)
        uniform = _apply(Uniform1DKernel(nan_policy="ignore"), data, 2.0, 2.0)
        np.testing.assert_array_equal(uniform.values, 0.0)


class TestUniform1DKernel:
    def test_constant_raster_is_preserved_with_default_edge_mode(self) -> None:
        result = _apply(Uniform1DKernel(), _make_data(np.ones((8, 8))), 2.0, 2.0)
        np.testing.assert_allclose(result.values, 1.0)

    def test_constant_edges_match_box_constant(self) -> None:
        result = _apply(Uniform1DKernel(edge_mode="constant"), _make_data(DATA_4X4), 2.0, 2.0)
        np.testing.assert_allclose(result.values, [[14 / 9, 10 / 3], [19 / 3, 11]])

    def test_matches_box_kernel_with_integer_factors(self) -> None:
        raster = np.random.default_rng(0).random((37, 41))
        data = _make_data(raster)
        for edge_mode in ("constant", "nearest", "reflect"):
            for factor in [2.0, 3.0, 4.0, 8.0]:
                uniform = _apply(Uniform1DKernel(edge_mode=edge_mode), data, factor, factor).values
                box = _apply(BoxKernel(edge_mode=edge_mode), data, factor, factor).values
                np.testing.assert_allclose(uniform, box)

    def test_integer_positions_keep_exact_coordinates(self) -> None:
        data = _make_data(DATA_4X4, azimuth_step=10.0, range_step=5.0)
        result = _apply(Uniform1DKernel(), data, 2.0, 2.0)
        assert result.azimuth.values[0] == data.azimuth.values[0]
        assert result.azimuth.values[1] == data.azimuth.values[2]
        np.testing.assert_allclose(result.range.values, [0.0, 10.0])

    def test_rounds_fractional_positions_and_snaps_coordinates(self) -> None:
        data = _make_data(np.arange(100, dtype=float).reshape(10, 10), azimuth_step=10.0)
        result = _apply(Uniform1DKernel(edge_mode="constant"), data, 2.4, 2.4)
        positions = np.array([0, 2, 5, 7, 9])
        # coordinates refer to the snapped pixels
        assert result.azimuth.values[0] == data.azimuth.values[0]
        assert result.azimuth.values[1] == data.azimuth.values[2]
        assert result.azimuth.values[2] == data.azimuth.values[5]
        raster = data.values
        expected = np.array(
            [
                [
                    sum(
                        raster[i, j]
                        for i in range(position - 1, position + 2)
                        for j in range(column - 1, column + 2)
                        if 0 <= i < raster.shape[0] and 0 <= j < raster.shape[1]
                    )
                    / 9.0
                    for column in positions
                ]
                for position in positions
            ]
        )
        np.testing.assert_allclose(result.values, expected)

    def test_float_subsampling_factor_shape(self) -> None:
        result = _apply(Uniform1DKernel(), _make_data(np.ones((5, 5))), 2.5, 2.5)
        assert result.shape == (2, 2)

    def test_attrs_are_preserved(self) -> None:
        data = _make_data(DATA_4X4)
        data.attrs["units"] = "sigma0"
        result = _apply(Uniform1DKernel(), data, 2.0, 2.0)
        assert result.attrs["units"] == "sigma0"

    def test_complex_data(self) -> None:
        data = _make_data(np.full((6, 6), 1.0 + 1.0j, dtype=np.complex128))
        result = _apply(Uniform1DKernel(), data, 2.0, 2.0)
        assert np.iscomplexobj(result.values)
        np.testing.assert_allclose(result.values, 1.0 + 1.0j)


class TestDecimationKernel:
    def test_selects_every_nth_sample(self) -> None:
        result = _apply(DecimationKernel(), _make_data(DATA_4X4), 2.0, 2.0)
        np.testing.assert_allclose(result.values, [[1.0, 3.0], [9.0, 11.0]])

    def test_rounds_fractional_positions_and_snaps_coordinates(self) -> None:
        data = _make_data(np.arange(100, dtype=float).reshape(10, 10), azimuth_step=10.0)
        result = _apply(DecimationKernel(), data, 2.4, 2.4)
        positions = np.array([0, 2, 5, 7, 9])
        np.testing.assert_allclose(result.values, data.values[positions][:, positions])
        np.testing.assert_array_equal(result.azimuth.values, data.azimuth.values[positions])
        np.testing.assert_array_equal(result.range.values, data.range.values[positions])

    def test_prepare_is_reusable(self) -> None:
        data = _make_data(np.arange(100, dtype=float).reshape(10, 10))
        kernel = DecimationKernel()
        layout = _resolve(data, 2.4, 2.4)
        n_lines, n_samples = data.shape
        prepared = kernel.prepare(n_lines, n_samples, layout)
        np.testing.assert_array_equal(kernel.apply_prepared(data, prepared).values, kernel.apply(data, layout).values)

    def test_prepare_rejects_data_with_wrong_shape(self) -> None:
        kernel = DecimationKernel()
        prepared = kernel.prepare(4, 4, _grid(2.0, 2.0).resolve(4, 4))
        with pytest.raises(ValueError, match="does not match the input data shape"):
            kernel.apply_prepared(_make_data(np.ones((4, 5))), prepared)


class TestGaussianKernel:
    def test_constant_raster_is_preserved(self) -> None:
        result = _apply(GaussianKernel(), _make_data(np.ones((8, 8))), 2.0, 2.0)
        np.testing.assert_allclose(result.values, 1.0)

    def test_float_subsampling_factor_shape(self) -> None:
        result = _apply(GaussianKernel(), _make_data(np.ones((10, 10))), 2.5, 2.5)
        assert result.shape == (4, 4)

    def test_concentrates_weight_at_center(self) -> None:
        raster = np.zeros((5, 5))
        raster[2, 2] = 1.0
        gaussian = _apply(GaussianKernel(), _make_data(raster), 2.0, 2.0).values
        box = _apply(BoxKernel(), _make_data(raster), 2.0, 2.0).values
        # output position 1 corresponds to full resolution position 2 (the delta)
        assert gaussian[1, 1] > box[1, 1]

    def test_prepare_is_reusable(self) -> None:
        data = _make_data(np.arange(100, dtype=float).reshape(10, 10))
        kernel = GaussianKernel()
        layout = _resolve(data, 2.0, 2.5)
        n_lines, n_samples = data.shape
        prepared = kernel.prepare(n_lines, n_samples, layout)
        np.testing.assert_array_equal(kernel.apply_prepared(data, prepared).values, kernel.apply(data, layout).values)


class TestGridWindows:
    def test_window_start_uses_global_lattice(self) -> None:
        data = _make_data(DATA_4X4)
        # the four input lines sit at global positions 2..5, so the global lattice
        # positions inside the window are 2 and 4 at local positions 0 and 2
        grid = QuicklookGrid(AxisGrid(factor=2.0, start=2.0), AxisGrid(factor=2.0))
        layout = grid.resolve(*data.shape)
        result = BoxKernel().apply(data, layout)
        assert result.shape == (2, 2)
        assert layout.lines.indexes.tolist() == [1, 2]
        assert layout.lines.local_positions.tolist() == [0.0, 2.0]
        assert result.azimuth.values[0] == data.azimuth.values[0]
        assert result.azimuth.values[1] == data.azimuth.values[2]
        np.testing.assert_array_equal(result.values, _apply(BoxKernel(), data, 2.0, 2.0).values)
