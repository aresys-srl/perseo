# SPDX-FileCopyrightText: Aresys S.r.l. <info@aresys.it>
# SPDX-License-Identifier: MIT

"""Tests for inverse geocoding guards on unbounded trajectories."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from perseo_core.geometry.geocoding.inverse import (
    inverse_geocoding_bistatic,
    inverse_geocoding_monostatic,
    inverse_geocoding_monostatic_with_attitude,
)
from perseo_core.geometry.navigation import KeplerianOrbit, KeplerianOrbitalParameters, Trajectory
from perseo_core.timing import PreciseDateTime

_REFERENCE_TIME = PreciseDateTime.from_numeric_datetime(year=2024, month=1, day=1)
_GROUND_POINT = np.array([4_000_000.0, 0.0, 4_500_000.0])
_WAVELENGTH = 0.03
_DOPPLER_FREQUENCY = 0.0
_SEARCH_TIME_STEP = 10.0


@pytest.fixture
def unbounded_orbit() -> KeplerianOrbit:
    """Return a KeplerianOrbit, whose time domain is unbounded in both directions."""
    parameters = KeplerianOrbitalParameters(
        semi_major_axis_m=7_078_137.0,
        eccentricity=0.0001,
        inclination_rad=np.deg2rad(98.18),
        raan_rad=np.deg2rad(120.0),
        argument_of_periapsis_rad=np.deg2rad(90.0),
        true_anomaly_rad=0.0,
    )
    return KeplerianOrbit(start_time=_REFERENCE_TIME, orbital_params=parameters)


class _DomainOnlyTrajectory(Trajectory[PreciseDateTime]):  # type: ignore[type-var]
    """Minimal trajectory exposing only its time domain."""

    def __init__(self, domain: tuple[PreciseDateTime | None, PreciseDateTime | None]) -> None:
        self._domain = domain

    @property
    def domain(self) -> tuple[PreciseDateTime | None, PreciseDateTime | None]:
        """Return the configured time domain."""
        return self._domain

    def position(self, time: PreciseDateTime | npt.NDArray) -> npt.NDArray[np.floating]:
        """Not implemented."""
        raise NotImplementedError

    def velocity(self, time: PreciseDateTime | npt.NDArray) -> npt.NDArray[np.floating]:
        """Not implemented."""
        raise NotImplementedError

    def acceleration(self, time: PreciseDateTime | npt.NDArray) -> npt.NDArray[np.floating]:
        """Not implemented."""
        raise NotImplementedError


def test_monostatic_automatic_init_requires_bounded_trajectory(unbounded_orbit: KeplerianOrbit) -> None:
    with pytest.raises(RuntimeError, match="bounded trajectory"):
        inverse_geocoding_monostatic(
            trajectory=unbounded_orbit,
            ground_points=_GROUND_POINT,
            doppler_frequencies=_DOPPLER_FREQUENCY,
            wavelength=_WAVELENGTH,
            init_guess_search_time_step=_SEARCH_TIME_STEP,
        )


def test_monostatic_with_attitude_automatic_init_requires_bounded_trajectory(
    unbounded_orbit: KeplerianOrbit, inverse_geocoding_test_data: dict
) -> None:
    with pytest.raises(RuntimeError, match="bounded trajectory"):
        inverse_geocoding_monostatic_with_attitude(
            trajectory=unbounded_orbit,
            attitude=inverse_geocoding_test_data["attitude"],
            ground_points=_GROUND_POINT,
            doppler_frequencies=_DOPPLER_FREQUENCY,
            wavelength=_WAVELENGTH,
            init_guess_search_time_step=_SEARCH_TIME_STEP,
        )


def test_bistatic_automatic_init_requires_bounded_trajectories(unbounded_orbit: KeplerianOrbit) -> None:
    with pytest.raises(RuntimeError, match="bounded trajectories"):
        inverse_geocoding_bistatic(
            trajectory_rx=unbounded_orbit,
            trajectory_tx=unbounded_orbit,
            ground_points=_GROUND_POINT,
            doppler_frequencies=_DOPPLER_FREQUENCY,
            wavelength=_WAVELENGTH,
            init_guess_search_time_step=_SEARCH_TIME_STEP,
        )


def test_bistatic_disjoint_half_unbounded_domains_raise() -> None:
    trajectory_rx = _DomainOnlyTrajectory((None, _REFERENCE_TIME))
    trajectory_tx = _DomainOnlyTrajectory((_REFERENCE_TIME + 1.0, None))
    with pytest.raises(RuntimeError, match="not overlapped"):
        inverse_geocoding_bistatic(
            trajectory_rx=trajectory_rx,
            trajectory_tx=trajectory_tx,
            ground_points=_GROUND_POINT,
            doppler_frequencies=_DOPPLER_FREQUENCY,
            wavelength=_WAVELENGTH,
            az_initial_time_guesses=_REFERENCE_TIME,
        )


def test_bistatic_overlapping_half_unbounded_domains_are_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    trajectory_rx = _DomainOnlyTrajectory((None, _REFERENCE_TIME + 1.0))
    trajectory_tx = _DomainOnlyTrajectory((_REFERENCE_TIME, None))

    def fake_core(**_: object) -> tuple[np.ndarray, np.ndarray]:
        return np.array([_REFERENCE_TIME]), np.array([0.0])

    monkeypatch.setattr(
        "perseo_core.geometry.geocoding.inverse.inverse_core.inverse_geocoding_bistatic_core", fake_core
    )

    azimuth_times, range_times = inverse_geocoding_bistatic(
        trajectory_rx=trajectory_rx,
        trajectory_tx=trajectory_tx,
        ground_points=_GROUND_POINT,
        doppler_frequencies=_DOPPLER_FREQUENCY,
        wavelength=_WAVELENGTH,
        az_initial_time_guesses=_REFERENCE_TIME,
    )

    np.testing.assert_array_equal(azimuth_times, np.array([_REFERENCE_TIME]))
    np.testing.assert_array_equal(range_times, np.array([0.0]))
