---
icon: lucide/book-open-check
title: "Tutorial"
tags:
    - imaging
    - quicklook
    - usage
    - tutorial
    - core
---

# Imaging usage

This tutorial shows how to build a SAR data model, define a quicklook grid and generate a quick look with the available kernels and transformations.

## SAR data model

A SAR data model is a two-dimensional `xarray.DataArray` with `azimuth` and `range` dimensions, created from a raster and one coordinate per axis:

```python title="Create a SAR data model"
import numpy as np

from perseo_core.imaging.models import create_sar_data_model
from perseo_core.timing.precise_datetime import PreciseDateTime

n_lines, n_samples = 1024, 512
start_time = PreciseDateTime.from_numeric_datetime(2024, 1, 1)

azimuth_times = np.array(
    [start_time + line * 0.002 for line in range(n_lines)], dtype=object
)
range_coords = np.arange(n_samples, dtype=float) * 5.0
raster = np.ones((n_lines, n_samples), dtype=np.complex128)

data = create_sar_data_model(raster, azimuth_times, range_coords)
```

Coordinates can be floats, `datetime64` values or objects supporting arithmetic, such as `PreciseDateTime`. Validation is available through [`raise_on_invalid_sar_data`][perseo_core.imaging.models.raise_on_invalid_sar_data].

## Quicklook grid

The output sampling is described by a [`QuicklookGrid`][perseo_core.imaging.quicklook.grid.QuicklookGrid], which combines one [`AxisGrid`][perseo_core.imaging.quicklook.grid.AxisGrid] per axis.

Along one axis, output pixel `m` sits on the **global lattice** `m * factor`. The grid selects the lattice positions that fall inside the input window, so windows processed independently land on the same global output grid without rounding drift.

```python title="Define a grid"
from perseo_core.imaging.quicklook.grid import QuicklookGrid

grid = QuicklookGrid.from_factors(lines_factor=1.0, samples_factor=2.5, cell_size_m=14.0)
grid.shape(n_lines, n_samples)  # (1024, 205)
```

For a window starting at global input line or sample `start`, pass `lines_start`/`samples_start`; use `lines_out`/`samples_out` to keep only a leading number of output samples of the window:

```python title="Window-aware grid"
window_grid = QuicklookGrid.from_factors(
    lines_factor=2.0,
    samples_factor=2.5,
    lines_start=50.0,
    lines_out=10,
)
window_grid.lines.indexes(40)          # global output indexes inside the window
window_grid.lines.global_positions(40)  # positions on the global lattice
window_grid.lines.local_positions(40)   # positions relative to the window start
```

A window start alone does not make filtering seamless at window boundaries: the filter still reads input pixels near the boundary. Supply a halo around each window and keep only the output samples whose filter window lies inside the provided data. `QuicklookGrid.resolved` fills in the explicit output counts for a given input shape; the engine returns the resolved grid in `QuicklookResult.grid`.

## Quicklook rendering

The main entry point is [`quicklook_rendering`][perseo_core.imaging.quicklook.engine.quicklook_rendering], which applies a transformation before and after spatial filtering:

```python title="Generate a quick look"
from perseo_core.imaging.quicklook import Uniform1DKernel, quicklook_rendering

result = quicklook_rendering(
    data,
    grid,
    kernel=Uniform1DKernel(),
    transform=None,  # linear amplitude, same as the default MagnitudeTransform()
    dtype=np.float32,
)

result.data          # filtered SARDataModel with interpolated axis coordinates
result.grid          # resolved QuicklookGrid
result.domain        # "amplitude"
result.dtype         # dtype('float32')
```

The returned data preserves the input dimensions and `attrs`, and its axis coordinates are interpolated at the output positions. `transform=None` selects [`MagnitudeTransform`][perseo_core.imaging.quicklook.transforms.MagnitudeTransform], and `dtype` controls the dtype of the returned raster values.

### Output transformations

Each transformation declares its `output_domain` (`"amplitude"`, `"power"` or `"complex"`) and is applied in two steps around the spatial filter: `pre_filter` decides the filtering domain and `post_filter` produces the final quick look.

| Transformation | Filtering domain | Returned values | `output_domain` |
| --- | --- | --- | --- |
| [`MagnitudeTransform`][perseo_core.imaging.quicklook.transforms.MagnitudeTransform] (default) | amplitude | linear amplitude, identity after filtering | `"amplitude"` |
| [`PowerTransform`][perseo_core.imaging.quicklook.transforms.PowerTransform] | power | linear power, identity after filtering | `"power"` |
| [`ToDbTransform`][perseo_core.imaging.quicklook.transforms.ToDbTransform] | amplitude | dB values (`20 log10`) | `"amplitude"` |
| [`PhaseTransform`][perseo_core.imaging.quicklook.transforms.PhaseTransform] | complex | phase angle | `"complex"` |
| [`ClipPercentileTransform`][perseo_core.imaging.quicklook.transforms.ClipPercentileTransform] | amplitude | amplitude clipped between percentiles | `"amplitude"` |

!!! warning "Percentile clipping is a whole-image operation"

    [`ClipPercentileTransform`][perseo_core.imaging.quicklook.transforms.ClipPercentileTransform] computes percentiles on the array passed to the call. Using it on independent strips gives each strip different thresholds and visible banding; keep it for whole-image renders and store linear values (default) for tiled or strip-wise caches.

Transformations can also be looked up by name with [`get_transform`][perseo_core.imaging.quicklook.transforms.get_transform] and the `TRANSFORMS` registry (`"amplitude"`, `"power"`, `"db"`, `"phase"`, `"clip_percentile"`).

### Filtering kernels

Available kernels are [`BoxKernel`][perseo_core.imaging.quicklook.kernels.BoxKernel], [`GaussianKernel`][perseo_core.imaging.quicklook.kernels.GaussianKernel], [`Uniform1DKernel`][perseo_core.imaging.quicklook.kernels.Uniform1DKernel] and [`DecimationKernel`][perseo_core.imaging.quicklook.kernels.DecimationKernel]. All implement the [`QuicklookKernel`][perseo_core.imaging.quicklook.kernels.QuicklookKernel] contract `apply(data, grid)`.

| Kernel | Behaviour | Notes |
| --- | --- | --- |
| `BoxKernel` | separable box average within the centered lattice window | sparse but banded filter; supports `prepare`/`apply_prepared` |
| `GaussianKernel` | separable gaussian-weighted average | sparse but banded filter; supports `prepare`/`apply_prepared` |
| `Uniform1DKernel` | `scipy.ndimage.uniform_filter1d` along both axes | `O(n)` per call, recommended path for strip-wise generation; snaps fractional positions to whole pixels |
| `DecimationKernel` | nearest input pixel, no averaging | supports `prepare`/`apply_prepared`; snaps coordinates to the selected pixel |

Averaging kernels accept:

- `edge_mode="nearest"` (default), `"constant"` or `"reflect"`, controlling how samples outside the raster are treated. `"constant"` treats outside samples as zero with nominal normalisation, attenuating borders; `"nearest"` and `"reflect"` renormalise on the actual window samples.
- `nan_policy="propagate"` (default) or `"ignore"`. With `"ignore"`, NaNs are excluded from the average and weights are renormalised on valid samples; an all-NaN window returns `0`.

## Strip-wise and tiled generation

Because output positions are global, full-width strips with `lines_factor=1.0` can be rendered independently and written into a single output product:

```python title="Strip-wise build"
grid = QuicklookGrid.from_factors(lines_factor=1.0, samples_factor=5.9, cell_size_m=14.0)

for start_line in range(0, n_lines, 512):
    stop_line = min(start_line + 512, n_lines)
    strip = data.isel(azimuth=slice(start_line, stop_line))
    strip_grid = QuicklookGrid.from_factors(
        lines_factor=1.0,
        samples_factor=5.9,
        lines_start=float(start_line),
        lines_out=stop_line - start_line,
        cell_size_m=14.0,
    )
    strip_result = quicklook_rendering(strip, strip_grid, kernel=Uniform1DKernel(), transform=None)
    # strip_result.grid.lines.indexes(...) gives the global output indexes to write
```

For kernels whose filter reads across a window boundary, include a halo in the input window and use `lines_out`/`samples_out` to discard trailing outputs that would depend on missing input pixels.

Kernels that build sparse filter matrices can prepare them once for a given input shape and grid and reuse them on every window of that shape:

```python title="Reuse a prepared filter"
from perseo_core.imaging.quicklook import BoxKernel

strip = data.isel(azimuth=slice(0, 512))
strip_grid = QuicklookGrid.from_factors(lines_factor=1.0, samples_factor=5.9)
kernel = BoxKernel(edge_mode="nearest", nan_policy="ignore")
prepared = kernel.prepare(512, n_samples, strip_grid)
# reuse `prepared` for every strip with shape (512, n_samples)
result = kernel.apply_prepared(strip, prepared)
```

## Coordinate interpolation and non-monotonic axes

Output axis coordinates are computed by [`interpolate_axis_coords`][perseo_core.imaging.models.interpolate_axis_coords] at the output local positions. Positions outside the axis are clamped to the first or last coordinate, and a single-sample axis maps every position to that sample. Non-monotonic axes, such as TOPS burst overlaps where time decreases between bursts, keep positional pixel-to-coordinate linkage because interpolation is performed at known pixel positions.
