---
icon: lucide/map
title: "Geospatial"
tags:
    - imaging
    - geospatial
    - footprint
    - orientation
    - kml
    - kmz
    - core
---

# Imaging geospatial

The `perseo_core.imaging.geospatial` package relates a SAR data model to the ground through the sensor trajectory and exports images as KML/KMZ overlays. These utilities belong to the **export and presentation** stage: quick-look generation keeps the raster on its explicit sampling grid and never applies geographic flips or georeferencing.

## Footprint

[`compute_sar_data_model_footprint`][perseo_core.imaging.geospatial.orientation.compute_sar_data_model_footprint] geocodes the four corners of a SAR data model at altitude zero over the WGS84 ellipsoid using the sensor trajectory. Corners are returned in clockwise order: top-left, top-right, bottom-right, bottom-left.

```python title="Compute a SAR data model footprint"
from perseo_core.imaging.geospatial import compute_sar_data_model_footprint

corners_llh = compute_sar_data_model_footprint(
    data,
    trajectory,
    side_looking="RIGHT",
    to_llh=True,
)
# corners_llh has shape (4, 3): columns are (lat, lon, h), with lat/lon in degrees
kml_corners = corners_llh[:, [1, 0]]  # (lon, lat) pairs in clockwise corner order
```

With `to_llh=False` (the default) the output is a `(4, 3)` array of ECEF `(x, y, z)` coordinates in meters.

## Square ground cells

[`compute_square_cell_factors`][perseo_core.imaging.geospatial.orientation.compute_square_cell_factors] converts a requested subsampling factor into separate azimuth and range factors that produce square resolution cells on the ground, and returns them together with the cell size in meters:

```python title="Compute square ground cell factors"
from perseo_core.imaging.geospatial import compute_square_cell_factors
from perseo_core.imaging.quicklook import QuicklookGrid

factors = compute_square_cell_factors(
    trajectory=trajectory,
    mid_azimuth_time=mid_azimuth_time,
    mid_range_time=mid_range_time,
    lines_step=lines_step,
    samples_step=samples_step,
    look_direction="RIGHT",
    projection="GROUND RANGE",  # or "SLANT RANGE"
    subsampling_factor=2,
)
factors.azimuth  # integer azimuth (lines) factor
factors.range  # fractional range (samples) factor
factors.cell_size_m  # square ground cell size in meters

grid = QuicklookGrid.from_factors(
    lines_factor=float(factors.azimuth),
    samples_factor=factors.range,
    cell_size_m=factors.cell_size_m,
)
```

The azimuth factor is an integer number of input lines. The range factor is fractional and chosen so that the ground spacing between output range samples equals the ground spacing between output azimuth lines. When the requested factor would make the range factor smaller than one (range upsampling), the azimuth factor is clamped to `max(requested, ceil(1 / aspect))`, where `aspect` is the ground azimuth step divided by the ground range step. The returned `azimuth` can therefore be larger than requested; `factors.range` is always at least one.

`lines_step` is expressed in seconds, while `samples_step` is expressed in meters for `"GROUND RANGE"` projection or in seconds for `"SLANT RANGE"` projection.

The returned factors describe a single global output lattice. Compute them once and reuse them for any multi-tile layout, passing each window's global start through `QuicklookGrid.from_factors(..., lines_start=..., samples_start=...)` rather than recomputing the factors for each window.

## Export-time orientation

[`orient_geographically`][perseo_core.imaging.geospatial.orientation.orient_geographically] flips the raster axes that are needed to make the image face north-up and east-right, based on the `(lat, lon)` corners of the current image in clockwise order top-left, top-right, bottom-right, bottom-left:

```python title="Orient a presentation copy"
from perseo_core.imaging.geospatial import orient_geographically

oriented_data = orient_geographically(quicklook.data, corners_llh[:, :2])
```

!!! warning "Orientation is an export/presentation step"

    Do not apply geographic flips during quick-look cache generation. [`quicklook_rendering`][perseo_core.imaging.quicklook.engine.quicklook_rendering] returns a filtered raster without orientation, and flipping it would make its pixel grid disagree with the generation grid and with any overlay expressed in channel pixels. Keep the unflipped result for cache and metadata, and apply [`orient_geographically`][perseo_core.imaging.geospatial.orientation.orient_geographically] only to a presentation or export copy.

## KML/KMZ overlay export

[`save_image_overlay`][perseo_core.imaging.geospatial.kml.save_image_overlay] writes an image file as a KML or KMZ `GroundOverlay` using a `gx:LatLonQuad` node:

```python title="Export a KML or KMZ overlay"
from perseo_core.imaging.geospatial import save_image_overlay

save_image_overlay("quicklook.png", "quicklook.kml", kml_corners, opacity=0.8)
save_image_overlay("quicklook.png", "quicklook.kmz", kml_corners, opacity=0.8)
```

`corners` are `(lon, lat)` pairs in degrees in clockwise order top-left, top-right, bottom-right, bottom-left, the same corner order as [`compute_sar_data_model_footprint`][perseo_core.imaging.geospatial.orientation.compute_sar_data_model_footprint] after selecting the longitude and latitude columns. KML `gx:LatLonQuad` requires counter-clockwise corners starting from bottom-left, so `save_image_overlay` reorders them internally when writing the file.

A `.kml` output references the image with a path relative to the KML file; a `.kmz` output is a compressed archive containing `doc.kml` and the image under `files/`. Supported image extensions are `.png`, `.jpg` and `.jpeg`. Opacity is mapped to the KML alpha channel and must be within `[0, 1]`.
