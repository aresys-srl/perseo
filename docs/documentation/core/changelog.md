---
icon: lucide/history
title: "Changelog"
tags:
    - changelog
    - release notes
---

# Changelog

## v1.1.0

**Additional Features**

- Adding `PropagatedCubicSplineOrbit` class, which enables orbit propagation.
- Adding `KeplerianOrbit` class, which models an ideal two-body orbit from Keplerian orbital elements, together with `KeplerianOrbitalParameters` and the `compute_semi_major_axis` utility
- Adding `perseo-core/imaging` module with the SAR data model and quick-look generation utilities.
- Adding `perseo-core/imaging/geospatial` utilities for SAR data model footprints, square ground cell subsampling factors, export-time geographic orientation and KML/KMZ image overlays.

**Other Changes**

- Changing `Trajectory` domain property to accept unbounded values on both sides.
- Improving inverse geocoding functionalities guards against unbound and not overlapping `Trajectory` domain.

## v1.0.0

First official release.
