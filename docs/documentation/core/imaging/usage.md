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

## Quicklook concepts

A quick look is a filtered raster sampled on an output grid. The input raster has two axes: `lines` (azimuth, rows) and `samples` (range, columns). Along one axis, output sample `m` sits at input pixel position `m * factor`.

The key terms used throughout the quicklook API are:

- **input pixel position**: a position along an input axis, in input-pixel units. Position `0` is the first pixel of the full input axis; positions may be fractional.
- **window**: the contiguous segment of an input axis processed by one call, such as a strip, a tile or the whole raster. It starts at input position `start` and spans `n_pixels` input pixels, so it covers `[start, start + n_pixels)`.
- **selected output samples**: output samples whose global positions fall inside the window, that is `start <= m * factor < start + n_pixels`. Equivalently, they are the `True` entries of a boolean mask over the lattice.
- **count**: an optional cap on the number of selected output samples. It keeps the first `count` samples in increasing `m`; it does not move the window or shift the kept samples.
- **filter support**: the input pixels read by a kernel to produce one output sample. This is different from a window: the window is the data slice processed by the call, while the filter support is the neighbourhood used by the filter inside that slice.
- **resolved layout**: a `QuicklookLayout` with explicit output indexes and positions for a given input shape, as returned in `QuicklookResult.layout`.

A useful way to picture `AxisGrid` is a ruler and a sampling comb. The full input axis is the ruler; the `AxisGrid` is a comb laid over it with teeth at the global positions `m * factor`. A window is a cut-out over the ruler, and resolving the axis grid selects the comb teeth inside that cut-out:

```text
input ruler:    0     1     2     3     4     5     6
comb:           x           x           x           x     factor = 2.5
global pos:     0          2.5         5.0         7.5

window:               [------- [2, 6) -------)
selected:                    x           x
global index m:              1           2
global pos:                  2.5         5.0
local pos:                   0.5         3.0
```

The same selection as a mask over the lattice:

```text
lattice index m:    0     1     2     3
lattice position:   0    2.5   5.0   7.5
mask:               F     T     T     F     window = [2, 6)
```

The comb is fixed: changing the window changes which output samples are selected, never where they sit. This is what allows strips and tiles to be rendered independently and written into the same output product.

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

The output sampling is described by a [`QuicklookGrid`][perseo_core.imaging.quicklook.grid.QuicklookGrid], which combines one [`AxisGrid`][perseo_core.imaging.quicklook.grid.AxisGrid] per axis: `lines` for azimuth (rows) and `samples` for range (columns). An `AxisGrid` is the sampling comb for one axis; the `QuicklookGrid` is the pair of combs for the raster.

The most important parameters are:

- `factor`: spacing between consecutive output samples, in input pixels.
- `start`: input pixel position where the current window starts, measured from the first pixel of the full input axis; must be finite and non-negative.
- `count`: optional non-negative cap on the number of selected output samples; it keeps the first samples in increasing `m` without moving them.

```python title="Define a grid"
from perseo_core.imaging.quicklook.grid import QuicklookGrid

grid = QuicklookGrid.from_factors(
    lines_factor=1.0,
    samples_factor=2.5,
    cell_size_m=14.0,
)
grid.shape(n_lines, n_samples)  # (1024, 205)
```

`QuicklookGrid.from_factors` builds the two axis grids. You can also create an `AxisGrid` directly and resolve it to inspect its sampling:

```python title="Inspect one axis grid"
import numpy as np

from perseo_core.imaging.models import interpolate_axis_coords
from perseo_core.imaging.quicklook.grid import AxisGrid

axis = AxisGrid(factor=2.5, start=2.0)
layout = axis.resolve(4)
axis.size(4)                  # 2
layout.indexes                # [1, 2]      global output indexes m
layout.global_positions       # [2.5, 5.0]  input pixels from the full raster start
layout.local_positions        # [0.5, 3.0]  input pixels from the window start

coords = np.array([10.0, 11.0, 12.0, 13.0])  # one coordinate per window pixel
interpolate_axis_coords(coords, layout.local_positions)  # [10.5, 13.0]
```

The method and layout meanings are:

| Item | Returns | Units |
| --- | --- | --- |
| `AxisGrid.resolve(n_pixels)` | `AxisLayout` for the window | resolved data |
| `AxisGrid.size(n_pixels)` | number of selected output samples | count |
| `AxisLayout.indexes` | selected global output indexes `m` | output index |
| `AxisLayout.global_positions` | `m * factor` | input pixels from the full axis start |
| `AxisLayout.local_positions` | `m * factor - start` | input pixels from the window start |

To obtain output axis coordinates, pass the window coordinates and the local positions to [`interpolate_axis_coords`][perseo_core.imaging.models.interpolate_axis_coords].

For a window starting at global input line or sample `start`, pass `lines_start`/`samples_start`; use `lines_out`/`samples_out` to cap the number of selected output samples:

```python title="Window-aware grid"
window_grid = QuicklookGrid.from_factors(
    lines_factor=2.0,
    samples_factor=2.5,
    lines_start=50.0,
    lines_out=10,
)
window_layout = window_grid.lines.resolve(40)
window_layout.indexes           # global output indexes inside the window
window_layout.global_positions  # positions on the global lattice
window_layout.local_positions   # positions relative to the window start
```

The `count` cap is easiest to see on one axis. With `factor=2.5`, `start=2.0` and a window of four input pixels, two samples are selected. `count=1` keeps only the first one; it does not shift it:

```python title="Count caps the selected samples"
from perseo_core.imaging.quicklook.grid import AxisGrid

AxisGrid(factor=2.5, start=2.0, count=1).resolve(4).indexes  # [1]
AxisGrid(factor=2.5, start=2.0, count=1).resolve(4).global_positions  # [2.5]
AxisGrid(factor=2.5, start=2.0, count=3).resolve(4)  # ValueError: only 2 samples fit
```

A window start alone does not make filtering seamless at window boundaries: the filter still reads input pixels around each output sample. Supply a halo around each window and keep only the output samples whose full filter support lies inside the provided data. `count` can discard trailing outputs near the end of a window, but it does not move or re-space the kept outputs. `QuicklookGrid.resolve` resolves both axes for a given input shape into a `QuicklookLayout`; the engine returns that layout in `QuicklookResult.layout`.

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
result.layout        # resolved QuicklookLayout
result.domain        # "amplitude"
result.dtype         # dtype('float32')
```

The returned data preserves the input dimensions and `attrs`, and its axis coordinates are interpolated at the selected output positions. `transform=None` selects [`MagnitudeTransform`][perseo_core.imaging.quicklook.transforms.MagnitudeTransform], and `dtype` controls the dtype of the returned raster values.

### A complete small example

The following example uses a tiny raster with known values so the selected samples are easy to follow:

```python title="Render a small quick look"
import numpy as np

from perseo_core.imaging.models import create_sar_data_model
from perseo_core.imaging.quicklook import QuicklookGrid, quicklook_rendering
from perseo_core.imaging.quicklook.kernels import DecimationKernel
from perseo_core.imaging.quicklook.transforms import MagnitudeTransform

n_lines, n_samples = 6, 8
raster = np.arange(n_lines * n_samples, dtype=float).reshape(n_lines, n_samples)
data = create_sar_data_model(
    raster,
    np.arange(n_lines, dtype=float),
    np.arange(n_samples, dtype=float),
)

grid = QuicklookGrid.from_factors(lines_factor=2.0, samples_factor=2.0)
result = quicklook_rendering(
    data,
    grid,
    kernel=DecimationKernel(),
    transform=MagnitudeTransform(),
    dtype=np.float32,
)

result.data.shape  # (3, 4)
result.data.values
# [[ 0.  2.  4.  6.]
#  [16. 18. 20. 22.]
#  [32. 34. 36. 38.]]
result.data.azimuth.values  # [0., 2., 4.]
result.data.range.values    # [0., 2., 4., 6.]
```

The output line indexes are `[0, 1, 2]` and their global input positions are `[0, 2, 4]`; the output sample indexes are `[0, 1, 2, 3]` with global positions `[0, 2, 4, 6]`. `DecimationKernel` selects the nearest input pixel at those positions, which is why the values are the raster entries at even rows and columns.

### Output transformations

Each transformation declares its `output_domain` (`"amplitude"`, `"power"` or `"phase"`) and is applied in two steps around the spatial filter: `pre_filter` decides the filtering domain and `post_filter` produces the final quick look.

| Transformation | Filtering domain | Returned values | `output_domain` |
| --- | --- | --- | --- |
| [`MagnitudeTransform`][perseo_core.imaging.quicklook.transforms.MagnitudeTransform] (default) | amplitude | linear amplitude, identity after filtering | `"amplitude"` |
| [`PowerTransform`][perseo_core.imaging.quicklook.transforms.PowerTransform] | power | linear power, identity after filtering | `"power"` |
| [`ToDbTransform`][perseo_core.imaging.quicklook.transforms.ToDbTransform] | amplitude | dB values (`20 log10`) | `"amplitude"` |
| [`PhaseTransform`][perseo_core.imaging.quicklook.transforms.PhaseTransform] | complex | phase angle | `"phase"` |
| [`ClipPercentileTransform`][perseo_core.imaging.quicklook.transforms.ClipPercentileTransform] | amplitude | amplitude clipped between percentiles | `"amplitude"` |

!!! warning "Percentile clipping is a whole-image operation"

    [`ClipPercentileTransform`][perseo_core.imaging.quicklook.transforms.ClipPercentileTransform] computes percentiles on the array passed to the call. Using it on independent strips gives each strip different thresholds and visible banding; keep it for whole-image renders and store linear values (default) for tiled or strip-wise caches.

Transformations can also be looked up by name with [`get_transform`][perseo_core.imaging.quicklook.transforms.get_transform] and the `TRANSFORMS` registry (`"amplitude"`, `"power"`, `"db"`, `"phase"`, `"clip_percentile"`). Parameterised transformations such as `ClipPercentileTransform(min_percentile=10.0, max_percentile=90.0)` are instantiated directly.

```python title="Try different transformations"
from perseo_core.imaging.quicklook.kernels import DecimationKernel
from perseo_core.imaging.quicklook.transforms import (
    PhaseTransform,
    PowerTransform,
    ToDbTransform,
)

identity_grid = QuicklookGrid.from_factors(lines_factor=1.0, samples_factor=1.0)
complex_data = create_sar_data_model(
    np.array([[1 + 1j, 2 + 0j], [3 + 0j, 4 + 1j]]),
    np.array([0.0, 1.0]),
    np.array([0.0, 1.0]),
)

amplitude = quicklook_rendering(complex_data, identity_grid, kernel=DecimationKernel())
power = quicklook_rendering(
    complex_data, identity_grid, kernel=DecimationKernel(), transform=PowerTransform()
)
db = quicklook_rendering(
    complex_data, identity_grid, kernel=DecimationKernel(), transform=ToDbTransform()
)
phase = quicklook_rendering(
    complex_data, identity_grid, kernel=DecimationKernel(), transform=PhaseTransform()
)

amplitude.domain, amplitude.data.values   # ("amplitude", [[1.414, 2.0], [3.0, 4.123]])
power.domain, power.data.values           # ("power", [[2.0, 4.0], [9.0, 17.0]])
db.data.values                            # [[3.01, 6.021], [9.542, 12.304]]
phase.domain, phase.data.values           # ("phase", [[0.785, 0.0], [0.0, 0.245]])
```

`transform=None` and `MagnitudeTransform()` return linear amplitudes, `PowerTransform()` returns `|z|^2` in the power domain, `ToDbTransform()` returns `20 * log10(|z|)`, and `PhaseTransform()` filters the complex data and returns its phase.

### Filtering kernels

Available kernels are [`BoxKernel`][perseo_core.imaging.quicklook.kernels.BoxKernel], [`GaussianKernel`][perseo_core.imaging.quicklook.kernels.GaussianKernel], [`Uniform1DKernel`][perseo_core.imaging.quicklook.kernels.Uniform1DKernel] and [`DecimationKernel`][perseo_core.imaging.quicklook.kernels.DecimationKernel]. All implement the [`QuicklookKernel`][perseo_core.imaging.quicklook.kernels.QuicklookKernel] contract `apply(data, layout)`.

| Kernel | Behaviour | Notes |
| --- | --- | --- |
| `BoxKernel` | separable box average within the centered filter support | sparse but banded filter; supports `prepare`/`apply_prepared` |
| `GaussianKernel` | separable gaussian-weighted average | sparse but banded filter; supports `prepare`/`apply_prepared` |
| `Uniform1DKernel` | `scipy.ndimage.uniform_filter1d` along both axes | `O(n)` per call, recommended path for strip-wise generation; snaps fractional positions to whole pixels |
| `DecimationKernel` | nearest input pixel, no averaging | supports `prepare`/`apply_prepared`; snaps coordinates to the selected pixel |

Using the 6×8 raster from the example above with `lines_factor=2.0` and `samples_factor=2.0`, the kernels produce the same output shape but different values:

```python title="Compare kernels on the same grid"
import numpy as np

from perseo_core.imaging.models import create_sar_data_model
from perseo_core.imaging.quicklook import (
    BoxKernel,
    DecimationKernel,
    GaussianKernel,
    QuicklookGrid,
    Uniform1DKernel,
    quicklook_rendering,
)

data = create_sar_data_model(
    np.arange(1, 49, dtype=float).reshape(6, 8),
    np.arange(6, dtype=float),
    np.arange(8, dtype=float),
)
grid = QuicklookGrid.from_factors(lines_factor=2.0, samples_factor=2.0)

for kernel in (BoxKernel(), GaussianKernel(), Uniform1DKernel(), DecimationKernel()):
    values = quicklook_rendering(data, grid, kernel=kernel).data.values
    print(type(kernel).__name__, values.shape, np.round(values[0], 2))

# BoxKernel (3, 4) [4.    5.67 7.67 9.67]
# GaussianKernel (3, 4) [3.47 5.19 7.19 9.19]
# Uniform1DKernel (3, 4) [4.    5.67 7.67 9.67]
# DecimationKernel (3, 4) [1.   3.   5.   7.  ]
```

`BoxKernel` and `Uniform1DKernel` average over the same centered filter support; `GaussianKernel` applies decaying weights inside it, and `DecimationKernel` selects the nearest input pixel without averaging. `Uniform1DKernel` snaps fractional positions to whole pixels, while `BoxKernel`, `GaussianKernel` and `DecimationKernel` support `prepare`/`apply_prepared`.

Averaging kernels accept:

- `edge_mode="nearest"` (default), `"constant"` or `"reflect"`, controlling how samples outside the raster are treated. `"constant"` treats outside samples as zero with nominal normalisation, attenuating borders; `"nearest"` and `"reflect"` renormalise on the actual filter-support samples.
- `nan_policy="propagate"` (default) or `"ignore"`. With `"ignore"`, NaNs are excluded from the average and weights are renormalised on valid samples; an all-NaN filter support returns `0`.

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
    # strip_result.layout.lines.indexes gives the global output indexes to write
```

For kernels whose filter reads across a window boundary, include a halo in the input window and use `lines_out`/`samples_out` to discard trailing outputs that would depend on missing input pixels.

Kernels that build sparse filter matrices can prepare them once for a given input shape and grid and reuse them on every window of that shape:

```python title="Reuse a prepared filter"
from perseo_core.imaging.quicklook import BoxKernel

strip = data.isel(azimuth=slice(0, 512))
strip_grid = QuicklookGrid.from_factors(lines_factor=1.0, samples_factor=5.9)
kernel = BoxKernel(edge_mode="nearest", nan_policy="ignore")
layout = strip_grid.resolve(512, n_samples)
prepared = kernel.prepare(512, n_samples, layout)
# reuse `prepared` for every strip with shape (512, n_samples)
result = kernel.apply_prepared(strip, prepared)
```

## Coordinate interpolation and non-monotonic axes

Output axis coordinates are computed by [`interpolate_axis_coords`][perseo_core.imaging.models.interpolate_axis_coords] at the output local positions. Positions are input pixel positions, not output indexes: position `0` is the first pixel of the input axis. Positions outside the axis are clamped to the first or last coordinate, and a single-sample axis maps every position to that sample. Non-monotonic axes, such as TOPS burst overlaps where time decreases between bursts, keep positional pixel-to-coordinate linkage because interpolation is performed at known pixel positions.

```python title="Interpolate axis coordinates"
from perseo_core.imaging.models import interpolate_axis_coords
from perseo_core.imaging.quicklook.grid import AxisGrid

coords = np.array([10.0, 11.0, 12.0, 13.0])  # input coordinates for the window
interpolate_axis_coords(coords, np.array([0.0, 0.5, 3.0, 5.0]))
# [10.0, 10.5, 13.0, 13.0]  (positions 4 and 5 are clamped to the last coordinate)

axis = AxisGrid(factor=2.5, start=2.0)
layout = axis.resolve(4)
layout.indexes             # [1, 2]
layout.local_positions     # [0.5, 3.0]
interpolate_axis_coords(coords, layout.local_positions)  # [10.5, 13.0]
```

## Geospatial orientation and export

The quicklook engine deliberately returns data without geographic flips or georeferencing. Footprints, square ground cell subsampling factors, export-time orientation and KML/KMZ image overlays are provided by the geospatial utilities:

```python title="Geospatial export utilities"
from perseo_core.imaging.geospatial import (
    compute_sar_data_model_footprint,
    compute_square_cell_factors,
    orient_geographically,
    save_image_overlay,
)
```

See the [Geospatial and export](geospatial.md) page for footprints, validation rules and KML/KMZ corner conventions.
