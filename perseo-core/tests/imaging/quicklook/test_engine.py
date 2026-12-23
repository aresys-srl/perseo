# SPDX-FileCopyrightText: Aresys S.r.l. <info@aresys.it>
# SPDX-License-Identifier: MIT

"""Tests for quicklook engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
import xarray as xr

from perseo_core.imaging.models import (
    AZIMUTH_DIM,
    RANGE_DIM,
    SARDataModel,
    create_sar_data_model,
    interpolate_axis_coords,
)
from perseo_core.imaging.quicklook.engine import (
    DEFAULT_KERNEL,
    DEFAULT_TRANSFORM,
    QuicklookResult,
    quicklook_rendering,
)
from perseo_core.imaging.quicklook.grid import QuicklookGrid, QuicklookLayout
from perseo_core.imaging.quicklook.kernels import (
    BoxKernel,
    DecimationKernel,
    QuicklookKernel,
    Uniform1DKernel,
)
from perseo_core.imaging.quicklook.transforms import (
    ClipPercentileTransform,
    MagnitudeTransform,
    PhaseTransform,
    PowerTransform,
    ToDbTransform,
    to_db,
    to_phase,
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


@dataclass(frozen=True)
class AllMeanKernel:
    """Test kernel: every output pixel is the mean of all input pixels."""

    def apply(self, data: SARDataModel, layout: QuicklookLayout) -> SARDataModel:
        lines = layout.lines.local_positions
        samples = layout.samples.local_positions
        values = np.full((lines.size, samples.size), data.values.mean())
        return xr.DataArray(
            values,
            dims=(AZIMUTH_DIM, RANGE_DIM),
            coords={
                AZIMUTH_DIM: interpolate_axis_coords(data[AZIMUTH_DIM].values, lines),
                RANGE_DIM: interpolate_axis_coords(data[RANGE_DIM].values, samples),
            },
            attrs=data.attrs,
        )


class TestDefaults:
    def test_default_kernel_is_box(self) -> None:
        data = _make_data(DATA_4X4)
        result = quicklook_rendering(data, _grid(2.0, 2.0), transform=PhaseTransform())
        expected = _apply(BoxKernel(), data, 2.0, 2.0)
        np.testing.assert_array_equal(result.data.values, to_phase(expected.values))
        assert isinstance(DEFAULT_KERNEL, BoxKernel)

    def test_default_transform_is_magnitude(self) -> None:
        assert isinstance(DEFAULT_TRANSFORM, MagnitudeTransform)

    def test_default_returns_linear_amplitude(self) -> None:
        raster = np.array([[3 + 4j, 0j], [0j, 0j]])
        data = _make_data(raster)
        result = quicklook_rendering(data, _grid(1.0, 1.0))
        assert isinstance(result, QuicklookResult)
        assert result.domain == "amplitude"
        np.testing.assert_allclose(result.data.values, np.abs(raster))

    def test_transform_none_means_linear_amplitude(self) -> None:
        raster = np.array([[3 + 4j, 0j], [0j, 1j]])
        data = _make_data(raster)
        explicit_none = quicklook_rendering(data, _grid(1.0, 1.0), transform=None)
        magnitude = quicklook_rendering(data, _grid(1.0, 1.0), transform=MagnitudeTransform())
        np.testing.assert_array_equal(explicit_none.data.values, magnitude.data.values)
        assert explicit_none.domain == "amplitude"

    def test_default_is_not_clip_percentile(self) -> None:
        data = _make_data(DATA_4X4)
        result = quicklook_rendering(data, _grid(2.0, 2.0))
        clipped = ClipPercentileTransform().post_filter(_apply(BoxKernel(), data, 2.0, 2.0))
        # linear average of 1..16 spans 2..12.5, clipping to percentiles would narrow it
        assert result.data.values.min() > 1.0
        assert not np.array_equal(result.data.values, clipped.values)


class TestTransformsInjection:
    def test_db_transform(self) -> None:
        data = _make_data(DATA_4X4)
        result = quicklook_rendering(data, _grid(2.0, 2.0), transform=ToDbTransform())
        expected = to_db(_apply(BoxKernel(), data, 2.0, 2.0).values)
        np.testing.assert_allclose(result.data.values, expected)
        assert result.domain == "amplitude"

    def test_phase_transform(self) -> None:
        data = _make_data(DATA_4X4)
        result = quicklook_rendering(data, _grid(2.0, 2.0), transform=PhaseTransform())
        expected = to_phase(_apply(BoxKernel(), data, 2.0, 2.0).values)
        np.testing.assert_allclose(result.data.values, expected)
        assert result.domain == "phase"

    def test_power_transform_domain(self) -> None:
        data = _make_data(DATA_4X4)
        result = quicklook_rendering(data, _grid(2.0, 2.0), transform=PowerTransform())
        assert result.domain == "power"
        expected = _apply(BoxKernel(), _make_data(DATA_4X4**2), 2.0, 2.0).values
        np.testing.assert_allclose(result.data.values, expected)

    def test_percentile_transform_with_params(self) -> None:
        data = _make_data(DATA_4X4)
        filtered = _apply(BoxKernel(), data, 2.0, 2.0)
        transform = ClipPercentileTransform(min_percentile=10.0, max_percentile=90.0)
        expected = transform.post_filter(filtered)
        result = quicklook_rendering(data, _grid(2.0, 2.0), transform=transform)
        np.testing.assert_allclose(result.data.values, expected.values)

    def test_decimation_kernel_injection(self) -> None:
        data = _make_data(DATA_4X4)
        result = quicklook_rendering(data, _grid(2.0, 2.0), kernel=DecimationKernel(), transform=PhaseTransform())
        np.testing.assert_allclose(result.data.values, to_phase(np.array([[1.0, 3.0], [9.0, 11.0]])))

    def test_custom_kernel(self) -> None:
        data = _make_data(DATA_4X4)
        result = quicklook_rendering(data, _grid(2.0, 2.0), kernel=AllMeanKernel(), transform=ToDbTransform())
        np.testing.assert_allclose(result.data.values, to_db(np.full((2, 2), DATA_4X4.mean())))


class TestResultMetadata:
    def test_float_subsampling_factors(self) -> None:
        data = _make_data(np.arange(25, dtype=float).reshape(5, 5))
        result = quicklook_rendering(data, _grid(2.5, 2.5), transform=PhaseTransform())
        assert result.data.shape == (2, 2)
        assert result.layout.lines.indexes.size == 2
        assert result.layout.samples.indexes.size == 2

    def test_result_layout_is_resolved(self) -> None:
        data = _make_data(DATA_4X4)
        grid = _grid(2.0, 2.5, cell_size_m=14.0)
        result = quicklook_rendering(data, grid)
        assert result.layout.lines.indexes.size == 2
        assert result.layout.samples.indexes.size == 2
        assert result.layout.lines.factor == 2.0
        assert result.layout.samples.factor == 2.5
        assert result.layout.cell_size_m == 14.0
        assert (result.layout.lines.indexes.size, result.layout.samples.indexes.size) == result.data.shape

    def test_grid_metadata_fields(self) -> None:
        grid = _grid(1.0, 5.9, cell_size_m=14.0)
        assert grid.lines.factor == 1.0
        assert grid.samples.factor == 5.9
        assert grid.shape(20000, 20000) == (20000, 3390)
        assert grid.cell_size_m == 14.0

    def test_coordinates_and_attrs_are_preserved(self) -> None:
        data = _make_data(DATA_4X4, azimuth_step=10.0, range_step=5.0)
        data.attrs["mission"] = "test"
        result = quicklook_rendering(data, _grid(2.0, 2.0), transform=ToDbTransform())
        assert result.data.attrs["mission"] == "test"
        assert result.data.azimuth.values[1] == data.azimuth.values[2]
        np.testing.assert_allclose(result.data.range.values, data.range.values[[0, 2]])

    def test_float32_output_without_upcast(self) -> None:
        data = _make_data(DATA_4X4)
        result = quicklook_rendering(data, _grid(2.0, 2.0), dtype=np.float32)
        assert result.data.dtype == np.float32
        assert result.dtype == np.dtype(np.float32)
        reference = quicklook_rendering(data, _grid(2.0, 2.0))
        np.testing.assert_allclose(result.data.values, reference.data.values.astype(np.float32))
        assert result.data.azimuth.dtype == object

    def test_default_dtype_reported(self) -> None:
        data = _make_data(DATA_4X4)
        result = quicklook_rendering(data, _grid(2.0, 2.0))
        assert result.dtype == result.data.dtype

    def test_grid_metadata_consistent_with_result(self) -> None:
        data = _make_data(DATA_4X4)
        grid = _grid(2.0, 2.0, lines_out=1, samples_out=1)
        result = quicklook_rendering(data, grid)
        assert result.data.shape == (1, 1)
        assert result.layout.lines.indexes.size == 1
        assert result.layout.samples.indexes.size == 1


class TestValidation:
    def test_rejects_generic_data_array(self) -> None:
        generic = xr.DataArray(np.zeros((2, 2)), dims=("x", "y"))
        with pytest.raises(ValueError, match="dimensions"):
            quicklook_rendering(generic, _grid(2.0, 2.0))

    def test_rejects_output_count_larger_than_window(self) -> None:
        data = _make_data(DATA_4X4)
        with pytest.raises(ValueError, match="Requested 3 output samples"):
            quicklook_rendering(data, _grid(2.0, 2.0, lines_out=3))

    def test_kernel_satisfies_contract(self) -> None:
        kernel: QuicklookKernel = AllMeanKernel()
        data = _make_data(DATA_4X4)
        assert kernel.apply(data, _resolve(data, 2.0, 2.0)).shape == (2, 2)


class TestStripsAndWindows:
    def test_two_strips_concatenate_to_single_call(self) -> None:
        rng = np.random.default_rng(2)
        raster = rng.random((100, 30))
        data = _make_data(raster)
        full_grid = _grid(1.0, 2.5)
        for kernel in (BoxKernel(), Uniform1DKernel()):
            full = quicklook_rendering(data, full_grid, kernel=kernel, transform=None)
            first = quicklook_rendering(
                data.isel(azimuth=slice(0, 50)),
                _grid(1.0, 2.5, lines_start=0.0),
                kernel=kernel,
                transform=None,
            )
            second = quicklook_rendering(
                data.isel(azimuth=slice(50, 100)),
                _grid(1.0, 2.5, lines_start=50.0),
                kernel=kernel,
                transform=None,
            )
            concatenated = xr.concat([first.data, second.data], dim=AZIMUTH_DIM)
            np.testing.assert_array_equal(concatenated.values, full.data.values)
            np.testing.assert_array_equal(concatenated.azimuth.values, full.data.azimuth.values)
            assert first.layout.lines.indexes[0] == 0
            assert second.layout.lines.indexes[0] == 50

    def test_adjacent_windows_with_halo_match_full_call(self) -> None:
        rng = np.random.default_rng(3)
        raster = rng.random((12, 10))
        data = _make_data(raster)
        line_factor = 2.0
        full = quicklook_rendering(data, _grid(line_factor, 1.0), transform=MagnitudeTransform())
        assert full.data.shape == (6, 10)

        # window A: lines 0..6, output lines 0,2,4 (global indexes 0,1,2)
        window_a = quicklook_rendering(
            data.isel(azimuth=slice(0, 6)),
            QuicklookGrid.from_factors(line_factor, 1.0, lines_start=0.0, lines_out=3),
            transform=MagnitudeTransform(),
        )
        # window B: lines 5..12, global lattice positions inside are 6,8,10 (indexes 3,4,5)
        window_b = quicklook_rendering(
            data.isel(azimuth=slice(5, 12)),
            QuicklookGrid.from_factors(line_factor, 1.0, lines_start=5.0, lines_out=3),
            transform=MagnitudeTransform(),
        )
        np.testing.assert_array_equal(window_a.layout.lines.indexes, [0, 1, 2])
        np.testing.assert_array_equal(window_b.layout.lines.indexes, [3, 4, 5])
        combined = np.concatenate([window_a.data.values, window_b.data.values], axis=0)
        np.testing.assert_array_equal(combined, full.data.values)
        combined_azimuth = np.concatenate([window_a.data.azimuth.values, window_b.data.azimuth.values])
        np.testing.assert_array_equal(combined_azimuth, full.data.azimuth.values)


class TestAmplitudeVsPhaseFiltering:
    """Amplitude transformations filter magnitudes, the phase transformation filters complex data."""

    COMPLEX_RASTER = np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]])

    def test_amplitude_modes_filter_magnitudes(self) -> None:
        data = _make_data(self.COMPLEX_RASTER)
        result = quicklook_rendering(data, _grid(2.0, 2.0), transform=MagnitudeTransform())
        filtered = _apply(BoxKernel(), _make_data(np.abs(self.COMPLEX_RASTER)), 2.0, 2.0)
        np.testing.assert_allclose(result.data.values, filtered.values)

    def test_phase_mode_filters_complex_data(self) -> None:
        data = _make_data(self.COMPLEX_RASTER)
        result = quicklook_rendering(data, _grid(2.0, 2.0), transform=PhaseTransform())
        expected = to_phase(_apply(BoxKernel(), data, 2.0, 2.0).values)
        np.testing.assert_allclose(result.data.values, expected)

    def test_clip_mode_filters_magnitudes(self) -> None:
        data = _make_data(self.COMPLEX_RASTER)
        transform = ClipPercentileTransform(min_percentile=0.0, max_percentile=100.0)
        result = quicklook_rendering(data, _grid(2.0, 2.0), transform=transform)
        filtered = _apply(BoxKernel(), _make_data(np.abs(self.COMPLEX_RASTER)), 2.0, 2.0)
        np.testing.assert_allclose(result.data.values, filtered.values)


class TestNonMonotonicAzimuth:
    def test_burst_overlap_keeps_positional_linkage(self) -> None:
        raster = np.arange(10, dtype=float).reshape(5, 2)
        base = PreciseDateTime.from_numeric_datetime(2024, 1, 1)
        azimuth_times = np.array([base + 0.0, base + 1.0, base + 2.0, base + 1.5, base + 2.5], dtype=object)
        data = create_sar_data_model(raster, azimuth_times, np.array([0.0, 1.0]))
        result = _apply(DecimationKernel(), data, 2.0, 1.0)
        # positions [0, 2, 4] keep the pixel-to-time linkage
        assert result.azimuth.values[0] == azimuth_times[0]
        assert result.azimuth.values[1] == azimuth_times[2]
        assert result.azimuth.values[2] == azimuth_times[4]
        np.testing.assert_allclose(result.values, raster[[0, 2, 4]])

    def test_engine_handles_burst_overlap(self) -> None:
        raster = np.arange(10, dtype=float).reshape(5, 2)
        base = PreciseDateTime.from_numeric_datetime(2024, 1, 1)
        azimuth_times = np.array([base + 0.0, base + 1.0, base + 2.0, base + 1.5, base + 2.5], dtype=object)
        data = create_sar_data_model(raster, azimuth_times, np.array([0.0, 1.0]))
        result = quicklook_rendering(data, _grid(2.0, 1.0), transform=PhaseTransform())
        assert result.data.shape == (3, 2)
        assert result.data.azimuth.values[2] == azimuth_times[4]
