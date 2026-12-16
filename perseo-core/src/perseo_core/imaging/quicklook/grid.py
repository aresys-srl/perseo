# SPDX-FileCopyrightText: Aresys S.r.l. <info@aresys.it>
# SPDX-License-Identifier: MIT

"""Output grid definition for quick-look subsampling.

The quicklook engine filters and decimates a raster along its two axes. The output
sample positions are described by a *global* lattice: along one axis, output index
``m`` sits at input pixel position ``m * factor``. Keeping the lattice global, rather
than relative to the data passed to each call, makes output positions independent of
how the input is split into windows (strips, tiles), so windows can be processed
independently and written into a single output grid without drift.

Terminology
-----------
For one axis with subsampling factor ``factor``:

- **global output index** ``m``: the index of an output sample in the full output
  grid, a non-negative integer;
- **global input position**: ``m * factor``, the position of that output sample in
  input pixel units, measured from the first pixel of the full input raster;
- **local input position**: ``global input position - start``, the position of that
  output sample relative to the first pixel of the window being processed.

A window of ``n_pixels`` input pixels starting at global position ``start`` selects
the lattice positions falling inside ``[start, start + n_pixels)``. For example, with
``factor = 2.5``, ``start = 2.0`` and ``n_pixels = 4`` (window covering positions
``[2, 6)``), the selected global indexes are ``[1, 2]``, the global positions are
``[2.5, 5.0]`` and the local positions are ``[0.5, 3.0]``.

Windowed processing
-------------------
A window start alone does not make windowed processing seamless: output samples near a
window boundary still look at input pixels outside the window. Callers must supply a
halo around each window and keep only the output samples whose full filter window lies
inside the supplied data; ``count`` keeps a prefix of the window outputs, trimming
trailing outputs near the window end.

The grid only describes output sampling positions and axis coordinates. It does not
apply geographic flips, georeferencing or display transformations.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from perseo_core.imaging.models import interpolate_axis_coords

if TYPE_CHECKING:
    import numpy.typing as npt

__all__ = ["AxisGrid", "QuicklookGrid"]


@dataclass(frozen=True)
class AxisGrid:
    """Subsampling lattice along one axis of a raster.

    Output positions live on the global lattice ``m * factor`` for non-negative
    integers ``m``. A window of ``n_pixels`` input pixels starting at global position
    ``start`` produces the lattice positions inside ``[start, start + n_pixels)``, or
    the first ``count`` of them when ``count`` is given. An explicit ``count`` does not
    shift the lattice: it only keeps a prefix of the selected positions, which is how
    callers trim trailing outputs near a window boundary.

    Parameters
    ----------
    factor : float
        subsampling factor, strictly positive and finite; distance in input pixels
        between consecutive output samples
    start : float, optional
        global input pixel position of the first input pixel of the window, by
        default 0.0
    count : int or None, optional
        number of output pixels to keep; when None it is derived from the window
        length, by default None

    Raises
    ------
    ValueError
        if ``factor`` is not a positive finite number, ``start`` is not a non-negative
        finite number, or ``count`` is negative

    Examples
    --------
    >>> grid = AxisGrid(factor=2.5, start=2.0)
    >>> grid.indexes(4).tolist()
    [1, 2]
    >>> grid.global_positions(4).tolist()
    [2.5, 5.0]
    >>> grid.local_positions(4).tolist()
    [0.5, 3.0]

    """

    factor: float
    start: float = 0.0
    count: int | None = None

    def __post_init__(self) -> None:
        """Validate the grid parameters.

        Raises
        ------
        ValueError
            if any grid parameter is outside its valid domain

        """
        if not (np.isfinite(self.factor) and self.factor > 0):
            msg = f"Subsampling factor must be a positive finite number, got {self.factor}."
            raise ValueError(msg)
        if not (np.isfinite(self.start) and self.start >= 0):
            msg = f"Window start must be a non-negative finite number, got {self.start}."
            raise ValueError(msg)
        if self.count is not None and self.count < 0:
            msg = f"Output count must be non-negative, got {self.count}."
            raise ValueError(msg)

    def _first_and_available(self, n_pixels: int) -> tuple[int, int]:
        """Return the first global output index in the window and how many are inside it.

        Membership is evaluated with the same ``m * factor`` product used to produce
        the output positions, so no rounding drift is introduced at window boundaries.

        Raises
        ------
        ValueError
            if ``n_pixels`` is negative

        """
        if n_pixels < 0:
            msg = f"Window length must be non-negative, got {n_pixels}."
            raise ValueError(msg)

        first = max(int(np.ceil(self.start / self.factor)), 0)
        while first > 0 and (first - 1) * self.factor >= self.start:
            first -= 1
        while first * self.factor < self.start:
            first += 1

        upper = self.start + n_pixels
        available = max(int(np.ceil(upper / self.factor)) - first, 0)
        while available > 0 and (first + available - 1) * self.factor >= upper:
            available -= 1
        while (first + available) * self.factor < upper:
            available += 1
        return first, available

    def _validated_count(self, available: int) -> int:
        """Return the output count, checking an explicit count fits inside the window.

        Raises
        ------
        ValueError
            if the explicit ``count`` exceeds the available lattice positions

        """
        if self.count is None:
            return available
        if self.count > available:
            msg = (
                f"Requested {self.count} output samples but only {available} fall inside "
                f"the window (factor {self.factor}, start {self.start})."
            )
            raise ValueError(msg)
        return self.count

    def indexes(self, n_pixels: int) -> npt.NDArray:
        """Return the global output indexes whose lattice position falls in the window.

        The returned values are the global output indexes ``m``. They identify where
        each output sample belongs in the full output grid, independently of how the
        input is split into windows.

        Parameters
        ----------
        n_pixels : int
            length of the input window in pixels

        Returns
        -------
        npt.NDArray
            global output indexes ``m`` in increasing order; length is
            ``size(n_pixels)``

        Raises
        ------
        ValueError
            if ``n_pixels`` is negative or an explicit ``count`` exceeds the number of
            lattice positions inside the window

        """
        first, available = self._first_and_available(n_pixels)
        count = self._validated_count(available)
        return np.arange(first, first + count, dtype=int)

    def size(self, n_pixels: int) -> int:
        """Return the number of output pixels produced for a window of the given length.

        Parameters
        ----------
        n_pixels : int
            length of the input window in pixels

        Returns
        -------
        int
            number of output pixels, equal to the explicit ``count`` when given or to
            the number of lattice positions inside the window otherwise

        Raises
        ------
        ValueError
            if ``n_pixels`` is negative or an explicit ``count`` exceeds the number of
            lattice positions inside the window

        """
        _, available = self._first_and_available(n_pixels)
        return self._validated_count(available)

    def global_positions(self, n_pixels: int) -> npt.NDArray:
        """Return the global input pixel positions of the output pixels.

        Global positions are ``m * factor``: input pixel coordinates measured from the
        first pixel of the full input raster. They are fractional when ``factor`` or
        the lattice index is fractional and do not change when the input is split
        into windows.

        Parameters
        ----------
        n_pixels : int
            length of the input window in pixels

        Returns
        -------
        npt.NDArray
            global input positions, in input pixel units, of length ``size(n_pixels)``

        Raises
        ------
        ValueError
            if ``n_pixels`` is negative or an explicit ``count`` exceeds the number of
            lattice positions inside the window

        """
        return self.indexes(n_pixels) * self.factor

    def local_positions(self, n_pixels: int) -> npt.NDArray:
        """Return the input pixel positions of the output pixels within the window.

        Local positions are the global positions minus ``start``: input pixel
        coordinates measured from the first pixel of the window, which is the pixel
        convention used by the filtering kernels and by ``coords``.

        Parameters
        ----------
        n_pixels : int
            length of the input window in pixels

        Returns
        -------
        npt.NDArray
            positions relative to the first input pixel of the window, of length
            ``size(n_pixels)``

        Raises
        ------
        ValueError
            if ``n_pixels`` is negative or an explicit ``count`` exceeds the number of
            lattice positions inside the window

        """
        return self.global_positions(n_pixels) - self.start

    def coords(self, coords: npt.NDArray, n_pixels: int) -> npt.NDArray:
        """Return the axis coordinates at the output positions.

        Coordinates are interpolated at the local positions of the output pixels.
        Float axes and ``datetime64`` axes are interpolated numerically, object axes
        such as ``PreciseDateTime`` through their own arithmetic. Positions outside
        the axis are clamped to the first or last coordinate, and a single-sample axis
        maps every position to that sample. The returned array always has the same
        length as the number of output pixels.

        Parameters
        ----------
        coords : npt.NDArray
            coordinates of the input window, one per input pixel (``len(coords)`` must
            equal ``n_pixels``)
        n_pixels : int
            length of the input window in pixels

        Returns
        -------
        npt.NDArray
            coordinates interpolated at the output local positions, of length
            ``size(n_pixels)``

        Raises
        ------
        ValueError
            if the number of coordinates does not match ``n_pixels`` or if the grid
            does not fit the window

        """
        if coords.size != n_pixels:
            msg = f"Axis coordinates count ({coords.size}) must match the window length ({n_pixels})."
            raise ValueError(msg)
        return interpolate_axis_coords(coords, self.local_positions(n_pixels))


@dataclass(frozen=True)
class QuicklookGrid:
    """Two-dimensional output grid of a quick look.

    The grid combines one [`AxisGrid`][perseo_core.imaging.quicklook.grid.AxisGrid] for each raster axis: ``lines`` for
    azimuth (rows) and ``samples`` for range (columns). It is the contract between a
    window of input data and the global quick-look product: the engine uses it to
    determine output shape, filtering positions and output axis coordinates, and
    returns it (resolved) in ``QuicklookResult.grid`` so callers can record factors,
    counts and ``cell_size_m`` in their product metadata.

    Parameters
    ----------
    lines : AxisGrid
        azimuth (lines) axis grid
    samples : AxisGrid
        range (samples) axis grid
    cell_size_m : float or None, optional
        ground cell size in meters, when known, by default None

    Raises
    ------
    ValueError
        if ``cell_size_m`` is provided and is not a positive finite number

    Examples
    --------
    >>> grid = QuicklookGrid.from_factors(lines_factor=1.0, samples_factor=5.9, cell_size_m=14.0)
    >>> grid.shape(20000, 20000)
    (20000, 3390)
    >>> grid.lines_factor, grid.samples_factor, grid.cell_size_m
    (1.0, 5.9, 14.0)

    """

    lines: AxisGrid
    samples: AxisGrid
    cell_size_m: float | None = None

    def __post_init__(self) -> None:
        """Validate the grid parameters.

        Raises
        ------
        ValueError
            if ``cell_size_m`` is provided and is not a positive finite number

        """
        if self.cell_size_m is not None and not (np.isfinite(self.cell_size_m) and self.cell_size_m > 0):
            msg = f"Cell size must be a positive finite number, got {self.cell_size_m}."
            raise ValueError(msg)

    @classmethod
    def from_factors(
        cls,
        lines_factor: float,
        samples_factor: float,
        *,
        lines_start: float = 0.0,
        samples_start: float = 0.0,
        lines_out: int | None = None,
        samples_out: int | None = None,
        cell_size_m: float | None = None,
    ) -> QuicklookGrid:
        """Build a grid from the axis subsampling factors.

        This is a convenience constructor equivalent to creating the two
        [`AxisGrid`][perseo_core.imaging.quicklook.grid.AxisGrid] instances explicitly and
        passing them to the class. The optional starts describe where the current input window begins in the global
        input grid, and the optional outputs limit how many lattice positions of the
        window are kept (for example to drop halo outputs).

        Parameters
        ----------
        lines_factor : float
            azimuth subsampling factor, strictly positive and finite
        samples_factor : float
            range subsampling factor, strictly positive and finite
        lines_start : float, optional
            global input line of the window's first line, by default 0.0
        samples_start : float, optional
            global input sample of the window's first sample, by default 0.0
        lines_out : int or None, optional
            explicit number of output lines, by default None (derived from the input)
        samples_out : int or None, optional
            explicit number of output samples, by default None (derived from the
            input)
        cell_size_m : float or None, optional
            ground cell size in meters, when known, by default None

        Returns
        -------
        QuicklookGrid
            grid with the requested parameters

        Raises
        ------
        ValueError
            if any factor, start, output count or cell size is invalid

        Examples
        --------
        >>> grid = QuicklookGrid.from_factors(
        ...     lines_factor=1.0,
        ...     samples_factor=2.5,
        ...     lines_start=50.0,
        ...     lines_out=10,
        ... )
        >>> grid.shape(60, 20)
        (10, 8)

        """
        return cls(
            lines=AxisGrid(factor=lines_factor, start=lines_start, count=lines_out),
            samples=AxisGrid(factor=samples_factor, start=samples_start, count=samples_out),
            cell_size_m=cell_size_m,
        )

    @property
    def lines_factor(self) -> float:
        """Azimuth subsampling factor.

        Returns
        -------
        float
            the ``lines.factor`` value

        """
        return self.lines.factor

    @property
    def samples_factor(self) -> float:
        """Range subsampling factor.

        Returns
        -------
        float
            the ``samples.factor`` value

        """
        return self.samples.factor

    def shape(self, n_lines: int, n_samples: int) -> tuple[int, int]:
        """Return the output shape for an input window of the given shape.

        Parameters
        ----------
        n_lines : int
            number of input lines
        n_samples : int
            number of input samples

        Returns
        -------
        tuple of int
            number of output lines and samples

        Raises
        ------
        ValueError
            if either window length is negative or an explicit output count exceeds
            the number of lattice positions inside the window

        """
        return (self.lines.size(n_lines), self.samples.size(n_samples))

    def resolved(self, n_lines: int, n_samples: int) -> QuicklookGrid:
        """Return a copy of the grid with explicit output counts for the given input shape.

        The returned grid has the derived (or validated explicit) output counts stored
        in ``lines.count`` and ``samples.count``, and preserves ``cell_size_m``.
        Calling ``resolved`` on an already resolved grid with the same input shape
        returns an equal grid.

        Parameters
        ----------
        n_lines : int
            number of input lines
        n_samples : int
            number of input samples

        Returns
        -------
        QuicklookGrid
            grid whose ``count`` fields are filled in

        Raises
        ------
        ValueError
            if either window length is negative or an explicit output count exceeds
            the number of lattice positions inside the window

        """
        return QuicklookGrid(
            lines=replace(self.lines, count=self.lines.size(n_lines)),
            samples=replace(self.samples, count=self.samples.size(n_samples)),
            cell_size_m=self.cell_size_m,
        )
