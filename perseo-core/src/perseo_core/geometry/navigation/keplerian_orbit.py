# SPDX-FileCopyrightText: Aresys S.r.l. <info@aresys.it>
# SPDX-License-Identifier: MIT

"""Ideal Keplerian orbit based on satkit two-body propagator.

The osculating Keplerian elements are defined in the inertial (GCRS) frame, as required by the
two-body propagator. Trajectory states are returned in ECEF (ITRS) coordinates, consistently with
the other `Trajectory` implementations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import satkit as sk

from perseo_core.geometry.coordinates.conversions import eci2ecef
from perseo_core.geometry.coordinates.ellipsoid import WGS84
from perseo_core.geometry.navigation.trajectory import Trajectory
from perseo_core.timing.precise_datetime import PreciseDateTime

_CENTERED_DERIVATIVE_STEP = 0.1

__all__ = ["KeplerianOrbit", "KeplerianOrbitalParameters", "compute_semi_major_axis"]


@dataclass
class KeplerianOrbitalParameters:
    """Keplerian orbital parameters for orbit initialization defined in inertial frame (GCRS/ECI)."""

    semi_major_axis_m: float
    eccentricity: float
    inclination_rad: float
    raan_rad: float  # right ascension of the ascending node
    argument_of_periapsis_rad: float
    true_anomaly_rad: float

    def __post_init__(self) -> None:
        """Validate the orbital parameters."""
        if self.semi_major_axis_m <= 0:
            msg = f"semi_major_axis_m must be >0, is {self.semi_major_axis_m}"
            raise ValueError(msg)
        if not 0 <= self.eccentricity < 1:
            msg = f"eccentricity must be >=0 and <1, is {self.eccentricity}"
            raise ValueError(msg)
        if not 0 <= self.inclination_rad < np.pi:
            msg = f"inclination_rad must be >=0 and <π, is {self.inclination_rad}"
            raise ValueError(msg)


def compute_semi_major_axis(
    altitude_m: float,
    eccentricity: float,
    true_anomaly_rad: float,
    earth_radius_m: float = WGS84.a,
) -> float:
    r"""Compute the semi-major axis from instantaneous altitude, eccentricity and true anomaly.

    The instantaneous orbital radius is ``r = R + h``, where ``R`` is the reference Earth
    radius and ``h`` the altitude, so that the conic equation gives

    $$
    a = \frac{r \left(1 + e \cos\nu\right)}{1 - e^2}
    $$

    Parameters
    ----------
    altitude_m : float
        instantaneous altitude above the reference sphere
    eccentricity : float
        orbital eccentricity, must be in [0, 1)
    true_anomaly_rad : float
        true anomaly in radians
    earth_radius_m : float, optional
        reference Earth radius, by default the WGS84 semi-major axis

    Returns
    -------
    float
        semi-major axis in meters

    Raises
    ------
    ValueError
        if eccentricity is not in [0, 1) or the instantaneous orbital radius is not positive

    """
    if not 0 <= eccentricity < 1:
        msg = f"eccentricity must be >=0 and <1, is {eccentricity}"
        raise ValueError(msg)

    radius_m = earth_radius_m + altitude_m
    if radius_m <= 0:
        msg = f"orbital radius must be >0, is {radius_m}"
        raise ValueError(msg)

    return radius_m * (1 + eccentricity * np.cos(true_anomaly_rad)) / (1 - eccentricity**2)


class KeplerianOrbit(Trajectory[PreciseDateTime]):  # type: ignore[type-var]   # pyrefly: ignore[bad-specialization]
    """Trajectory based on an ideal Keplerian two-body propagation.

    Positions and velocities are returned in ECEF (ITRS) coordinates, while the
    orbital parameters are osculating Keplerian elements expressed in the inertial
    (GCRS) frame at the orbital parameters epoch time.

    """

    def __init__(self, start_time: PreciseDateTime, orbital_params: KeplerianOrbitalParameters) -> None:
        """Create a KeplerianOrbit from the orbital elements epoch and orbital parameters.

        Parameters
        ----------
        start_time : PreciseDateTime
            epoch time at which the orbital parameters are defined
        orbital_params : KeplerianOrbitalParameters
            Keplerian orbital parameters at the epoch time, in the inertial (GCRS) frame

        """
        self._t_start = start_time
        self._keplerian_elements = sk.kepler(
            a=orbital_params.semi_major_axis_m,
            eccen=orbital_params.eccentricity,
            incl=orbital_params.inclination_rad,
            raan=orbital_params.raan_rad,
            argp=orbital_params.argument_of_periapsis_rad,
            nu=orbital_params.true_anomaly_rad,
        )

    def _relative_times(self, times: PreciseDateTime | npt.NDArray) -> npt.NDArray[np.floating]:
        """Retrieve relative times from given absolute times."""
        return np.atleast_1d(times - self._t_start)  # type: ignore

    @property
    def domain(self) -> tuple[None, None]:
        """Trajectory time domain: unbounded in both directions."""
        return (None, None)

    def position(self, time: PreciseDateTime | npt.NDArray) -> npt.NDArray[np.floating]:
        """Evaluate x, y, z position at given time.

        Parameters
        ----------
        time : PreciseDateTime | npt.NDArray
            evaluation time: scalar or array with shape (N,)

        Returns
        -------
        npt.NDArray[np.floating]
            ECEF position with shape (3,) or (N, 3) with coordinates being x, y, z

        """
        relative_times = self._relative_times(time)
        times: npt.NDArray = np.atleast_1d(time)  # type: ignore[arg-type]  # pyrefly: ignore[no-matching-overload]
        states = _get_propagated_state(
            k_elements=self._keplerian_elements,
            durations=relative_times,
            times=times,
            index=0,
        )
        return states if isinstance(time, np.ndarray) else states[0]

    def velocity(self, time: PreciseDateTime | npt.NDArray) -> npt.NDArray[np.floating]:
        """Evaluate vx, vy, vz velocity at given time.

        Parameters
        ----------
        time : PreciseDateTime | npt.NDArray
            evaluation time: scalar or array with shape (N,)

        Returns
        -------
        npt.NDArray[np.floating]
            ECEF velocity with shape (3,) or (N, 3) with coordinates being vx, vy, vz

        """
        relative_times = self._relative_times(time)
        times: npt.NDArray = np.atleast_1d(time)  # type: ignore[arg-type]  # pyrefly: ignore[no-matching-overload]
        states = _get_propagated_state(
            k_elements=self._keplerian_elements,
            durations=relative_times,
            times=times,
            index=1,
        )
        return states if isinstance(time, np.ndarray) else states[0]

    def acceleration(self, time: PreciseDateTime | npt.NDArray) -> npt.NDArray[np.floating]:
        """Evaluate ax, ay, az acceleration at given time.

        Parameters
        ----------
        time : PreciseDateTime | npt.NDArray
            evaluation time: scalar or array with shape (N,)

        Returns
        -------
        npt.NDArray[np.floating]
            ECEF acceleration with shape (3,) or (N, 3) with coordinates being ax, ay, az

        """
        relative_times = self._relative_times(time)
        times: npt.NDArray = np.atleast_1d(time)  # type: ignore[arg-type]  # pyrefly: ignore[no-matching-overload]
        velocities_plus = _get_propagated_state(
            k_elements=self._keplerian_elements,
            durations=relative_times + _CENTERED_DERIVATIVE_STEP,
            times=times + _CENTERED_DERIVATIVE_STEP,
            index=1,
        )
        velocities_minus = _get_propagated_state(
            k_elements=self._keplerian_elements,
            durations=relative_times - _CENTERED_DERIVATIVE_STEP,
            times=times - _CENTERED_DERIVATIVE_STEP,
            index=1,
        )
        # using centered finite difference
        accelerations = (velocities_plus - velocities_minus) / (2 * _CENTERED_DERIVATIVE_STEP)
        return accelerations if isinstance(time, np.ndarray) else accelerations[0]


def _get_propagated_state(
    k_elements: sk.kepler,
    durations: npt.NDArray[np.floating],
    times: npt.NDArray,
    index: int,
) -> npt.NDArray[np.floating]:
    """Propagate the two-body orbit and return the required ECEF state component."""
    states = np.vstack([np.hstack(k_elements.propagate(dt).to_pv()) for dt in durations])
    positions_ecef, velocities_ecef = eci2ecef(states[:, :3], states[:, 3:], times)
    return positions_ecef if index == 0 else velocities_ecef
