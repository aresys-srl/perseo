# SPDX-FileCopyrightText: Aresys S.r.l. <info@aresys.it>
# SPDX-License-Identifier: MIT

"""Output transformations for quick-look imagery.

Transforms honor the OutputTransform contract with two phases: pre_filter is applied
to the data before spatial filtering, post_filter to the filtered data. Amplitude-based
transformations (magnitude, power, db, clip_percentile) extract the magnitude in
pre_filter, so that the spatial filtering operates on amplitudes; the phase
transformation keeps the data as-is, so that the spatial filtering operates on the
complex data and the phase is extracted afterwards.

Each transformation declares its ``output_domain``: the linear domain from which the
returned quick look derives (``"amplitude"``, ``"power"`` or ``"complex"``).
``MagnitudeTransform`` and ``PowerTransform`` only change the filtering domain and
return linear values without a display step; the default of ``quicklook_rendering`` is
``MagnitudeTransform``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy.typing as npt

    from perseo_core.imaging.models import SARDataModel

__all__ = [
    "TRANSFORMS",
    "ClipPercentileTransform",
    "MagnitudeTransform",
    "OutputDomain",
    "OutputTransform",
    "PhaseTransform",
    "PowerTransform",
    "ToDbTransform",
    "abs_percentiles_threshold_filtering",
    "clip_percentile",
    "get_transform",
    "to_db",
    "to_phase",
]

OutputDomain: TypeAlias = Literal["amplitude", "power", "complex"]


class OutputTransform(Protocol):
    """Contract for quick-look output transformations.

    ``pre_filter`` prepares the data before the spatial filtering and ``post_filter``
    turns the filtered data into the final quick look. ``output_domain`` declares the
    linear domain the transformation derives from, so callers can record what the
    stored quick look represents.
    """

    output_domain: OutputDomain

    def pre_filter(self, data: SARDataModel) -> SARDataModel:
        """Prepare the data before spatial filtering.

        Amplitude-based transformations extract the data magnitude or power,
        phase-based transformations keep the data unchanged.

        Parameters
        ----------
        data : SARDataModel
            data model to prepare

        Returns
        -------
        SARDataModel
            prepared data model

        """
        ...

    def post_filter(self, data: SARDataModel) -> SARDataModel:
        """Transform the filtered data into the final quick look.

        Parameters
        ----------
        data : SARDataModel
            filtered data model

        Returns
        -------
        SARDataModel
            transformed quick look

        """
        ...


def _extract_magnitude(data: SARDataModel) -> SARDataModel:
    """Extract the data magnitude, preserving dimensions, coordinates and attrs."""
    return data.copy(data=np.abs(data.values))


def _extract_power(data: SARDataModel) -> SARDataModel:
    """Extract the data power, preserving dimensions, coordinates and attrs."""
    return data.copy(data=np.abs(data.values) ** 2)


def to_db(data: npt.ArrayLike) -> npt.NDArray:
    """Transform amplitude magnitude to dB."""
    magnitude = np.abs(np.asarray(data))
    with np.errstate(divide="ignore", invalid="ignore"):
        return 20.0 * np.log10(magnitude)


def to_phase(data: npt.NDArray) -> npt.NDArray:
    """Transform quick look complex data to phase."""
    return np.angle(data)


def abs_percentiles_threshold_filtering(
    data: npt.NDArray, min_percentile: float = 1.0, max_percentile: float = 99.0
) -> npt.NDArray:
    """Clip the input data between min and max percentiles.

    Overwriting the values below the minimum percentile and above the maximum percentile with the values corresponding
    to those percentiles respectively.

    Parameters
    ----------
    data : npt.NDArray
        input data to be filtered
    min_percentile : float, optional
        minimum percentile threshold, by default 1
    max_percentile : float, optional
        maximum percentile threshold, by default 99

    Returns
    -------
    npt.NDArray
        filtered data

    """
    if not 0 <= min_percentile <= max_percentile <= 100:
        msg = (
            "Percentiles must satisfy 0 <= min_percentile <= max_percentile <= 100."
            f"Got {min_percentile}, {max_percentile}."
        )
        raise ValueError(msg)

    magnitudes = np.abs(np.asarray(data))

    lower, upper = np.nanpercentile(
        magnitudes,
        [min_percentile, max_percentile],
    )

    return np.clip(magnitudes, lower, upper)


def clip_percentile(
    data: npt.NDArray,
    *,
    min_percentile: float,
    max_percentile: float,
) -> npt.NDArray:
    """Transform quicklook by clipping percentiles.

    Parameters
    ----------
    data : npt.NDArray
        quick look data to be clipped
    min_percentile : float
        minimum percentile threshold
    max_percentile : float
        max percentile threshold

    Returns
    -------
    npt.NDArray
        clipped quick look data

    """
    return abs_percentiles_threshold_filtering(
        data=data,
        min_percentile=min_percentile,
        max_percentile=max_percentile,
    )


class MagnitudeTransform:
    """Filter amplitudes and return linear amplitudes, with no display transform.

    The magnitude of the input data is extracted before spatial filtering and the
    filtered amplitudes are returned unchanged: no dB conversion and no clipping.
    """

    output_domain: OutputDomain = "amplitude"

    def pre_filter(self, data: SARDataModel) -> SARDataModel:
        """Extract the data magnitude before spatial filtering."""
        return _extract_magnitude(data)

    def post_filter(self, data: SARDataModel) -> SARDataModel:
        """Return the filtered amplitudes unchanged."""
        return data


class PowerTransform:
    """Filter powers and return linear powers, with no display transform.

    The squared magnitude of the input data is extracted before spatial filtering and
    the filtered powers are returned unchanged: no dB conversion and no clipping.
    """

    output_domain: OutputDomain = "power"

    def pre_filter(self, data: SARDataModel) -> SARDataModel:
        """Extract the data power before spatial filtering."""
        return _extract_power(data)

    def post_filter(self, data: SARDataModel) -> SARDataModel:
        """Return the filtered powers unchanged."""
        return data


class ToDbTransform:
    """Transform quick look to dB: filters amplitudes, then converts to dB."""

    output_domain: OutputDomain = "amplitude"

    def pre_filter(self, data: SARDataModel) -> SARDataModel:
        """Extract the data magnitude before spatial filtering."""
        return _extract_magnitude(data)

    def post_filter(self, data: SARDataModel) -> SARDataModel:
        """Convert the filtered amplitudes to dB."""
        return data.copy(data=to_db(data.values))


class PhaseTransform:
    """Transform quick look to phase: filters complex data, then extracts the phase."""

    output_domain: OutputDomain = "complex"

    def pre_filter(self, data: SARDataModel) -> SARDataModel:
        """Keep the data unchanged before spatial filtering."""
        return data

    def post_filter(self, data: SARDataModel) -> SARDataModel:
        """Extract the phase of the filtered complex data."""
        return data.copy(data=to_phase(data.values))


class ClipPercentileTransform:
    """Transform quick look by clipping percentiles: filters amplitudes, then clips.

    Percentiles are computed on the data passed to the call, so this transformation is
    only meaningful when the call covers the whole image, otherwise adjacent windows
    are clipped against different thresholds.
    """

    output_domain: OutputDomain = "amplitude"

    def __init__(self, *, min_percentile: float = 1.0, max_percentile: float = 99.0) -> None:
        """Initialize the percentile clipping transformation.

        Parameters
        ----------
        min_percentile : float, optional
            minimum percentile threshold, by default 1
        max_percentile : float, optional
            maximum percentile threshold, by default 99

        Raises
        ------
        ValueError
            if the percentiles are not ordered

        """
        if not 0 <= min_percentile <= max_percentile <= 100:
            msg = (
                "Percentiles must satisfy 0 <= min_percentile <= max_percentile <= 100."
                f"Got {min_percentile}, {max_percentile}."
            )
            raise ValueError(msg)
        self._min_percentile = min_percentile
        self._max_percentile = max_percentile

    def pre_filter(self, data: SARDataModel) -> SARDataModel:
        """Extract the data magnitude before spatial filtering."""
        return _extract_magnitude(data)

    def post_filter(self, data: SARDataModel) -> SARDataModel:
        """Clip the filtered amplitudes between the percentiles."""
        return data.copy(
            data=abs_percentiles_threshold_filtering(
                data=data.values,
                min_percentile=self._min_percentile,
                max_percentile=self._max_percentile,
            )
        )


TRANSFORMS: dict[str, Callable[..., OutputTransform]] = {
    "amplitude": MagnitudeTransform,
    "power": PowerTransform,
    "db": ToDbTransform,
    "phase": PhaseTransform,
    "clip_percentile": ClipPercentileTransform,
}


def get_transform(name: str | None, **params: object) -> OutputTransform:
    """Get an output transformation by name, optionally binding its parameters.

    Parameters
    ----------
    name : str or None
        name of the transformation, one of the keys of TRANSFORMS; None selects
        MagnitudeTransform
    **params
        parameters passed to the transformation constructor, e.g. min_percentile
        and max_percentile for clip_percentile

    Returns
    -------
    OutputTransform
        transformation with the requested parameters bound

    Raises
    ------
    ValueError
        if the name is not a known transformation

    """
    if name is None:
        return MagnitudeTransform()
    try:
        transform_class = TRANSFORMS[name]
    except KeyError:
        msg = f"Unknown transform {name}. Available transforms are {sorted(TRANSFORMS)}."
        raise ValueError(msg) from None
    return transform_class(**params)
