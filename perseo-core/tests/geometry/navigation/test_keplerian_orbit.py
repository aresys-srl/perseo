# SPDX-FileCopyrightText: Aresys S.r.l. <info@aresys.it>
# SPDX-License-Identifier: MIT

"""Tests for geometry/navigation/keplerian_orbit.py KeplerianOrbit object."""

import numpy as np
import pytest
import satkit as sk

from perseo_core.geometry.coordinates.conversions import ecef2eci, eci2ecef
from perseo_core.geometry.coordinates.ellipsoid import WGS84
from perseo_core.geometry.navigation import (
    KeplerianOrbit,
    KeplerianOrbitalParameters,
    Trajectory,
    compute_semi_major_axis,
)
from perseo_core.geometry.navigation.keplerian_orbit import _get_propagated_state
from perseo_core.timing.precise_datetime import PreciseDateTime

_REFERENCE_TIME = PreciseDateTime.from_numeric_datetime(year=2024, month=1, day=1)

# Realistic orbital parameter sets.
# Sentinel-1 like sun-synchronous LEO, GPS like MEO and Molniya like HEO.
_ORBITAL_PARAMETER_SETS: dict[str, dict[str, float]] = {
    "sentinel1": {
        "semi_major_axis_m": 7_078_137.0,
        "eccentricity": 0.0001,
        "inclination_rad": np.deg2rad(98.18),
        "raan_rad": np.deg2rad(120.0),
        "argument_of_periapsis_rad": np.deg2rad(90.0),
        "true_anomaly_rad": np.deg2rad(0.0),
    },
    "gps": {
        "semi_major_axis_m": 26_559_700.0,
        "eccentricity": 0.01,
        "inclination_rad": np.deg2rad(55.0),
        "raan_rad": np.deg2rad(30.0),
        "argument_of_periapsis_rad": np.deg2rad(60.0),
        "true_anomaly_rad": np.deg2rad(10.0),
    },
    "molniya": {
        "semi_major_axis_m": 26_554_000.0,
        "eccentricity": 0.74,
        "inclination_rad": np.deg2rad(63.4),
        "raan_rad": np.deg2rad(45.0),
        "argument_of_periapsis_rad": np.deg2rad(270.0),
        "true_anomaly_rad": np.deg2rad(20.0),
    },
}

_ORBITAL_PARAMETERS = {
    name: KeplerianOrbitalParameters(**parameters) for name, parameters in _ORBITAL_PARAMETER_SETS.items()
}

_POSITION_ATOL_M = 1e-9
_VELOCITY_ATOL_MPS = 1e-9
_ACCELERATION_ATOL_MPS2 = 1e-6
_PERIOD_POSITION_ATOL_M = 1e-2
_PERIOD_VELOCITY_ATOL_MPS = 1e-4
_VIS_VIVA_RTOL = 1e-10
_ACCELERATION_DIFFERENCE_STEP = 0.1


def _reference_kepler(parameters: KeplerianOrbitalParameters) -> sk.kepler:
    """Build the satkit reference propagator from the same orbital parameters."""
    return sk.kepler(
        a=parameters.semi_major_axis_m,
        eccen=parameters.eccentricity,
        incl=parameters.inclination_rad,
        raan=parameters.raan_rad,
        argp=parameters.argument_of_periapsis_rad,
        nu=parameters.true_anomaly_rad,
    )


@pytest.fixture(params=list(_ORBITAL_PARAMETERS))
def orbit_case(request: pytest.FixtureRequest) -> tuple[KeplerianOrbit, sk.kepler, KeplerianOrbitalParameters]:
    """Return orbit, satkit reference and parameters for a realistic orbital set."""
    parameters = _ORBITAL_PARAMETERS[request.param]
    orbit = KeplerianOrbit(start_time=_REFERENCE_TIME, orbital_params=parameters)
    return orbit, _reference_kepler(parameters), parameters


@pytest.fixture
def orbit() -> KeplerianOrbit:
    """Return a KeplerianOrbit on the Sentinel-1 like orbital parameters."""
    return KeplerianOrbit(start_time=_REFERENCE_TIME, orbital_params=_ORBITAL_PARAMETERS["sentinel1"])


class TestKeplerianOrbitalParameters:
    """Test KeplerianOrbitalParameters creation and validation."""

    def test_valid_parameters_are_preserved(self) -> None:
        parameters = _ORBITAL_PARAMETERS["sentinel1"]
        assert parameters.semi_major_axis_m == 7_078_137.0
        assert parameters.eccentricity == 0.0001
        assert parameters.inclination_rad == pytest.approx(np.deg2rad(98.18))
        assert parameters.raan_rad == pytest.approx(np.deg2rad(120.0))
        assert parameters.argument_of_periapsis_rad == pytest.approx(np.deg2rad(90.0))
        assert parameters.true_anomaly_rad == pytest.approx(np.deg2rad(0.0))

    @pytest.mark.parametrize("eccentricity", [0.0, 0.5, 0.999])
    def test_valid_eccentricity_boundaries(self, eccentricity: float) -> None:
        kwargs = dict(_ORBITAL_PARAMETER_SETS["sentinel1"])
        kwargs["eccentricity"] = eccentricity
        assert KeplerianOrbitalParameters(**kwargs).eccentricity == eccentricity

    @pytest.mark.parametrize("inclination_rad", [0.0, np.pi / 2, np.pi - 1e-9])
    def test_valid_inclination_boundaries(self, inclination_rad: float) -> None:
        kwargs = dict(_ORBITAL_PARAMETER_SETS["sentinel1"])
        kwargs["inclination_rad"] = inclination_rad
        assert KeplerianOrbitalParameters(**kwargs).inclination_rad == inclination_rad

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"semi_major_axis_m": 0.0}, "semi_major_axis_m"),
            ({"semi_major_axis_m": -1.0}, "semi_major_axis_m"),
            ({"eccentricity": -0.1}, "eccentricity"),
            ({"eccentricity": 1.0}, "eccentricity"),
            ({"inclination_rad": -0.1}, "inclination_rad"),
            ({"inclination_rad": np.pi}, "inclination_rad"),
        ],
    )
    def test_invalid_parameters_raise(self, overrides: dict[str, float], match: str) -> None:
        kwargs = dict(_ORBITAL_PARAMETER_SETS["sentinel1"])
        kwargs.update(overrides)
        with pytest.raises(ValueError, match=match):
            KeplerianOrbitalParameters(**kwargs)


class TestComputeSemiMajorAxis:
    """Test compute_semi_major_axis utility."""

    def test_circular_orbit_returns_constant_radius(self) -> None:
        altitude_m = 600e3
        expected_semi_major_axis_m = WGS84.a + altitude_m
        for true_anomaly_rad in (0.0, np.pi / 3, np.pi):
            assert compute_semi_major_axis(altitude_m, 0.0, true_anomaly_rad) == pytest.approx(
                expected_semi_major_axis_m
            )

    def test_custom_earth_radius(self) -> None:
        earth_radius_m = 6_371_000.0
        altitude_m = 500e3
        eccentricity = 0.1
        # With true anomaly equal to zero: a = (R + h) / (1 - e)
        expected_semi_major_axis_m = (earth_radius_m + altitude_m) / (1 - eccentricity)
        computed = compute_semi_major_axis(altitude_m, eccentricity, 0.0, earth_radius_m=earth_radius_m)
        assert computed == pytest.approx(expected_semi_major_axis_m)

    def test_matches_keplerian_parameters(self, orbit_case: tuple) -> None:
        orbit, _, parameters = orbit_case
        radius_m = np.linalg.norm(orbit.position(_REFERENCE_TIME))
        altitude_m = radius_m - WGS84.a
        computed = compute_semi_major_axis(altitude_m, parameters.eccentricity, parameters.true_anomaly_rad)
        assert computed == pytest.approx(parameters.semi_major_axis_m, rel=1e-9)

    @pytest.mark.parametrize("eccentricity", [-0.1, 1.0, 1.5])
    def test_invalid_eccentricity_raises(self, eccentricity: float) -> None:
        with pytest.raises(ValueError, match="eccentricity"):
            compute_semi_major_axis(0.0, eccentricity, 0.0)

    def test_invalid_orbital_radius_raises(self) -> None:
        with pytest.raises(ValueError, match="orbital radius"):
            compute_semi_major_axis(altitude_m=-WGS84.a, eccentricity=0.0, true_anomaly_rad=0.0)


class TestKeplerianOrbit:
    """Test KeplerianOrbit creation, propagation and time-domain handling."""

    def test_trajectory_subclass(self) -> None:
        assert issubclass(KeplerianOrbit, Trajectory)

    def test_trajectory_creation(self, orbit: KeplerianOrbit) -> None:
        assert isinstance(orbit, KeplerianOrbit)
        assert isinstance(orbit, Trajectory)

    def test_domain_is_unbounded_in_both_directions(self, orbit: KeplerianOrbit) -> None:
        start, end = orbit.domain
        assert start is None
        assert end is None

    def test_position_and_velocity_match_satkit_reference(self, orbit_case: tuple) -> None:
        orbit, reference, _ = orbit_case
        elapsed_times = (0.0, 1.0, 60.0, 3600.0, reference.period / 2)
        for elapsed_s in elapsed_times:
            time = _REFERENCE_TIME + elapsed_s
            expected_position_eci, expected_velocity_eci = reference.propagate(elapsed_s).to_pv()
            expected_position, expected_velocity = eci2ecef(expected_position_eci, expected_velocity_eci, time)
            np.testing.assert_allclose(
                orbit.position(time),
                expected_position,
                rtol=0,
                atol=_POSITION_ATOL_M,
            )
            np.testing.assert_allclose(
                orbit.velocity(time),
                expected_velocity,
                rtol=0,
                atol=_VELOCITY_ATOL_MPS,
            )

    def test_scalar_input_returns_vectors(self, orbit: KeplerianOrbit) -> None:
        time = _REFERENCE_TIME + 3600
        assert orbit.position(time).shape == (3,)
        assert orbit.velocity(time).shape == (3,)
        assert orbit.acceleration(time).shape == (3,)

    def test_array_input_returns_rows(self, orbit_case: tuple) -> None:
        orbit, _, _ = orbit_case
        times = np.array([_REFERENCE_TIME + elapsed for elapsed in (2500, 3600, 9500)])
        assert orbit.position(times).shape == (3, 3)
        assert orbit.velocity(times).shape == (3, 3)
        assert orbit.acceleration(times).shape == (3, 3)

    def test_single_element_array_returns_2d(self, orbit: KeplerianOrbit) -> None:
        time = np.array([_REFERENCE_TIME + 3600])
        assert orbit.position(time).shape == (1, 3)
        assert orbit.velocity(time).shape == (1, 3)
        assert orbit.acceleration(time).shape == (1, 3)

    def test_array_rows_match_scalar_calls(self, orbit: KeplerianOrbit) -> None:
        times = np.array([_REFERENCE_TIME + elapsed for elapsed in (2500, 3600, 9500)])
        for index, time in enumerate(times):
            np.testing.assert_array_equal(orbit.position(times)[index], orbit.position(time))
            np.testing.assert_array_equal(orbit.velocity(times)[index], orbit.velocity(time))
            np.testing.assert_array_equal(orbit.acceleration(times)[index], orbit.acceleration(time))

    def test_evaluate_matches_individual_methods(self, orbit: KeplerianOrbit) -> None:
        times = np.array([_REFERENCE_TIME + elapsed for elapsed in (2500, 3600, 9500)])
        positions, velocities, accelerations = orbit.evaluate(times)
        np.testing.assert_array_equal(positions, orbit.position(times))
        np.testing.assert_array_equal(velocities, orbit.velocity(times))
        np.testing.assert_array_equal(accelerations, orbit.acceleration(times))

    def test_state_depends_only_on_elapsed_time_in_eci(self, orbit: KeplerianOrbit) -> None:
        shift_s = 10_000.0
        shifted_orbit = KeplerianOrbit(
            start_time=_REFERENCE_TIME + shift_s, orbital_params=_ORBITAL_PARAMETERS["sentinel1"]
        )
        time = _REFERENCE_TIME + 3600
        shifted_time = time + shift_s
        position_eci, velocity_eci = ecef2eci(orbit.position(time), orbit.velocity(time), time)
        shifted_position_eci, shifted_velocity_eci = ecef2eci(
            shifted_orbit.position(shifted_time), shifted_orbit.velocity(shifted_time), shifted_time
        )
        np.testing.assert_allclose(shifted_position_eci, position_eci, rtol=0, atol=1e-6)
        np.testing.assert_allclose(shifted_velocity_eci, velocity_eci, rtol=0, atol=1e-6)

    def test_ecef_outputs_depend_on_epoch(self, orbit: KeplerianOrbit) -> None:
        shift_s = 10_000.0
        shifted_orbit = KeplerianOrbit(
            start_time=_REFERENCE_TIME + shift_s, orbital_params=_ORBITAL_PARAMETERS["sentinel1"]
        )
        assert not np.allclose(
            shifted_orbit.position(_REFERENCE_TIME + shift_s + 3600),
            orbit.position(_REFERENCE_TIME + 3600),
            rtol=0,
            atol=1.0,
        )

    def test_velocity_satisfies_vis_viva(self, orbit_case: tuple) -> None:
        orbit, reference, parameters = orbit_case
        times = np.array([_REFERENCE_TIME + elapsed for elapsed in (0, 60, 3600, 7200)])
        positions, velocities = ecef2eci(orbit.position(times), orbit.velocity(times), times)
        radii = np.linalg.norm(positions, axis=1)
        expected_speed_squared = reference.mu * (2 / radii - 1 / parameters.semi_major_axis_m)
        np.testing.assert_allclose(np.sum(velocities**2, axis=1), expected_speed_squared, rtol=_VIS_VIVA_RTOL, atol=0)

    def test_acceleration_matches_reference_finite_difference(self, orbit_case: tuple) -> None:
        orbit, reference, _ = orbit_case
        times = np.array([_REFERENCE_TIME + elapsed for elapsed in (0, 1, 60, 3600)])
        expected_accelerations = []
        for time in times:
            elapsed_s = time - _REFERENCE_TIME
            velocity_plus = eci2ecef(
                *reference.propagate(elapsed_s + _ACCELERATION_DIFFERENCE_STEP).to_pv(),
                time + _ACCELERATION_DIFFERENCE_STEP,
            )[1]
            velocity_minus = eci2ecef(
                *reference.propagate(elapsed_s - _ACCELERATION_DIFFERENCE_STEP).to_pv(),
                time - _ACCELERATION_DIFFERENCE_STEP,
            )[1]
            expected_accelerations.append((velocity_plus - velocity_minus) / (2 * _ACCELERATION_DIFFERENCE_STEP))
        np.testing.assert_allclose(
            orbit.acceleration(times),
            np.array(expected_accelerations),
            rtol=0,
            atol=_ACCELERATION_ATOL_MPS2,
        )

    def test_full_period_returns_initial_inertial_state(self, orbit_case: tuple) -> None:
        orbit, reference, _ = orbit_case
        period = reference.period
        initial_time = _REFERENCE_TIME
        final_time = initial_time + period
        initial_position_eci, initial_velocity_eci = ecef2eci(
            orbit.position(initial_time), orbit.velocity(initial_time), initial_time
        )
        position_eci, velocity_eci = ecef2eci(orbit.position(final_time), orbit.velocity(final_time), final_time)
        np.testing.assert_allclose(
            position_eci,
            initial_position_eci,
            rtol=0,
            atol=_PERIOD_POSITION_ATOL_M,
        )
        np.testing.assert_allclose(
            velocity_eci,
            initial_velocity_eci,
            rtol=0,
            atol=_PERIOD_VELOCITY_ATOL_MPS,
        )

    def test_time_equal_to_start_is_accepted(self, orbit: KeplerianOrbit) -> None:
        position = orbit.position(_REFERENCE_TIME)
        assert position.shape == (3,)
        np.testing.assert_array_equal(position, orbit.position(np.array([_REFERENCE_TIME]))[0])

    def test_backward_propagation_matches_satkit_reference(self, orbit_case: tuple) -> None:
        orbit, reference, _ = orbit_case
        elapsed_s = -3600.0
        time = _REFERENCE_TIME + elapsed_s
        expected_position_eci, expected_velocity_eci = reference.propagate(elapsed_s).to_pv()
        expected_position, expected_velocity = eci2ecef(expected_position_eci, expected_velocity_eci, time)
        np.testing.assert_allclose(orbit.position(time), expected_position, rtol=0, atol=_POSITION_ATOL_M)
        np.testing.assert_allclose(orbit.velocity(time), expected_velocity, rtol=0, atol=_VELOCITY_ATOL_MPS)

    def test_backward_and_forward_array_inputs(self, orbit: KeplerianOrbit) -> None:
        times = np.array([_REFERENCE_TIME - 60.0, _REFERENCE_TIME + 60.0])
        assert orbit.position(times).shape == (2, 3)
        assert orbit.velocity(times).shape == (2, 3)
        assert orbit.acceleration(times).shape == (2, 3)

    def test_is_time_valid_with_unbounded_domain(self, orbit: KeplerianOrbit) -> None:
        assert orbit._is_time_valid(_REFERENCE_TIME)
        assert orbit._is_time_valid(_REFERENCE_TIME + 1e6)
        assert orbit._is_time_valid(_REFERENCE_TIME - 1e6)
        assert orbit._is_time_valid(np.array([_REFERENCE_TIME - 3600, _REFERENCE_TIME + 3600]))

    def test_relative_times(self, orbit: KeplerianOrbit) -> None:
        np.testing.assert_array_equal(orbit._relative_times(_REFERENCE_TIME + 3600), [3600.0])
        np.testing.assert_array_equal(orbit._relative_times(_REFERENCE_TIME - 60.0), [-60.0])
        np.testing.assert_array_equal(
            orbit._relative_times(np.array([_REFERENCE_TIME, _REFERENCE_TIME + 60.0])), [0.0, 60.0]
        )

    def test_get_propagated_state_returns_rows(self, orbit: KeplerianOrbit) -> None:
        times = np.array([_REFERENCE_TIME + elapsed for elapsed in (0.0, 1.0, 2.0)])
        durations = np.array([0.0, 1.0, 2.0])
        positions = _get_propagated_state(orbit._keplerian_elements, durations, times, 0)
        velocities = _get_propagated_state(orbit._keplerian_elements, durations, times, 1)
        assert positions.shape == (3, 3)
        assert velocities.shape == (3, 3)
