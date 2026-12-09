---
icon: lucide/orbit
tags:
    - geometry
    - trajectory
    - state vectors
    - orbit
    - keplerian orbit
    - core
---

# Trajectory { #traj data-toc-label="Trajectory" }

The `trajectory` module defines the interface and implementations for sensor trajectory modeling in the PERSEO framework.
It provides an abstract base class [`Trajectory`][perseo_core.geometry.navigation.trajectory.Trajectory] that specifies the contract for position, velocity,
and acceleration queries at arbitrary times, along with three concrete implementations:

- [`CubicSplineTrajectory`][perseo_core.geometry.navigation.cubic_spline_trajectory.CubicSplineTrajectory]
implementation using Scipy's [`CubicSpline`][scipy.interpolate.CubicSpline] interpolator.

- [`PropagatedCubicSplineOrbit`][perseo_core.geometry.navigation.propagated_cubic_spline_orbit.PropagatedCubicSplineOrbit]{ #propagated-cubic-spline-orbit }
extends orbit evaluation beyond the time range covered by the input state vectors using high-precision numerical
integration provided by [SatKit](https://satkit.dev/). Orbit propagation can be performed both forward and backward in time.
This implementation is intended exclusively for satellite orbit propagation.

- [`KeplerianOrbit`][perseo_core.geometry.navigation.keplerian_orbit.KeplerianOrbit]
models an ideal two-body orbit from osculating Keplerian elements, without requiring any state vector. Propagation is
analytical, perturbations are not modelled, and the time domain is unbounded in both directions. Orbital elements are described by
[`KeplerianOrbitalParameters`][perseo_core.geometry.navigation.keplerian_orbit.KeplerianOrbitalParameters], while
[`compute_semi_major_axis`][perseo_core.geometry.navigation.keplerian_orbit.compute_semi_major_axis] derives the
semi-major axis from an instantaneous altitude.

All trajectories support vectorized evaluation.

The `CubicSplineTrajectory` implementation is the preferred trajectory for all PERSEO modules that require interpolated trajectory state vectors.

## Implementation comparison

| Implementation | Input | Propagation | Time domain |
| --- | --- | --- | --- |
| `CubicSplineTrajectory` | time-tagged state vectors | interpolation of the given samples | bounded by the input state vectors |
| `PropagatedCubicSplineOrbit` | time-tagged state vectors | high-precision numerical integration (gravity field, third bodies, drag, ...) | extendable forward and backward |
| `KeplerianOrbit` | keplerian orbital elements | ideal two-body (central gravity only) | unbounded backward and forward (`(None, None)`) |

!!! tip "Custom Trajectory"

    The trajectory interface is designed to be easily adapted to support custom implementations. This means that any interpolator can be used to define a trajectory, as long as it provides the necessary methods and attributes.
