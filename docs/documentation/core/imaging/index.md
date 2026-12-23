---
icon: lucide/image
title: "Imaging"
tags:
    - imaging
    - sar data model
    - quicklook
    - grid
    - kernels
    - transforms
    - geospatial
    - kml
    - core
---

# Imaging { #imaging data-toc-label="Imaging" }

The `imaging` package provides utilities for representing SAR raster data and generating quick looks within the PERSEO framework, together with geospatial utilities for footprints, square ground cells, export-time orientation and KML/KMZ overlays.

The SAR data model wraps a two-dimensional raster together with its `azimuth` and `range` axes as an `xarray.DataArray`. Coordinate values are unconstrained (acquisition times, slant or ground range, geographic coordinates, frequencies, ...) and non-monotonic axes, such as TOPS/ScanSAR burst overlaps, are supported by positional operations.

The quicklook engine filters and downsamples a SAR data model on an explicit output grid:

```mermaid
flowchart TD
    A["<div style='width: 340px; text-align: center;'><b>SARDataModel</b></div>"]
    B["<div style='width: 340px; text-align: center;'><b>OutputTransform.pre_filter</b><br/><i>e.g. extract amplitude (MagnitudeTransform)</i></div>"]
    C["<div style='width: 340px; text-align: center;'><b>kernel.apply(data, layout)</b><br/><i>filter and decimate on the global lattice</i></div>"]
    D["<div style='width: 340px; text-align: center;'><b>OutputTransform.post_filter</b><br/><i>e.g. dB, phase, percentiles</i></div>"]
    E["<div style='width: 340px; text-align: center;'><b>QuicklookResult</b><br/><i>data, resolved layout, output domain, dtype</i></div>"]

    A --> B --> C --> D --> E
```

<div class="result" markdown>

:lucide-table:{ .lg .middle } [__SAR data model and engine API__](api.md){ data-preview } : complete reference for the data model and the quicklook modules

:lucide-book-open-check:{ .lg .middle } [__Quicklook usage__](usage.md){ data-preview } : tutorial with the quicklook glossary, grid examples, kernels, transforms and strip-wise generation

:lucide-map:{ .lg .middle } [__Geospatial and export__](geospatial.md){ data-preview } : footprints, square ground cells, cardinal orientation and KML/KMZ overlays

</div>

!!! info "Filtered raster, not georeferenced product"
    The quicklook engine produces a **filtered raster** on an explicit sampling grid. It does not apply geographic orientation, flips, georeferencing or display stretches. The default transformation is [`MagnitudeTransform`][perseo_core.imaging.quicklook.transforms.MagnitudeTransform], which returns linear amplitudes so that strips and tiles can be generated independently and stretched globally at draw time. Orientation belongs to export or presentation; see [Geospatial and export](geospatial.md).
