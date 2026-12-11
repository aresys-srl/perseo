# SPDX-FileCopyrightText: Aresys S.r.l. <info@aresys.it>
# SPDX-License-Identifier: MIT

"""Tests for inverse geocoding guards on unbounded trajectories."""

from __future__ import annotations

import numpy as np
import pytest

from perseo_core.geometry.geocoding.inverse import (
    inverse_geocoding_bistatic,
    inverse_geocoding_monostatic,
    inverse_geocoding_monostatic_with_attitude,
)
from perseo_core.geometry.navigation import KeplerianOrbit, KeplerianOrbitalParameters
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
