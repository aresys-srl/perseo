# SPDX-FileCopyrightText: Aresys S.r.l. <info@aresys.it>
# SPDX-License-Identifier: MIT

"""Output grid definition for quick-look subsampling.

A quick look is a filtered raster sampled on an output grid. This module defines
the requested sampling for one raster axis (``AxisGrid``) and for both axes together
(``QuicklookGrid``), and the resolved sampling data for one axis (``AxisLayout``)
and both axes together (``QuicklookLayout``). The lattice is global: every window
selects output samples from the same lattice.

### Terminology

`input raster`
    The two-dimensional raster passed to the quick-look engine. Its axes are
    ``lines`` (azimuth, rows) and ``samples`` (range, columns).
`input axis`
    One axis of the input raster. Positions along it are measured in input pixels,
    with 0 at the first pixel of the full raster.
`input pixel position`
    A position along an input axis, in input-pixel units. It may be fractional;
    integer positions refer to pixel centres and are used by coordinate
    interpolation.
`output sample`
    One pixel of the quick look along an axis.
`subsampling factor`
    The spacing, in input pixels, between consecutive output samples. It must be
    positive and finite; quick looks normally use values greater than or equal to 1.
`global output index`
    The zero-based index ``m`` of an output sample in the full output axis. It is
    not relative to a window and is always non-negative.
`global lattice`
    The set of positions ``m * factor`` for all non-negative integers ``m``. Every
    output sample lies on this lattice, independently of windowing.
`window`
    A contiguous segment of an input axis, such as a strip, a tile or the whole
    raster. It starts at input position ``start`` (finite and non-negative) and has
    ``n_pixels`` input pixels, so it covers ``[start, start + n_pixels)``. It may
    include halo pixels around the region of interest.
`selected output samples`
    The output samples whose global positions fall inside the window:
    ``start <= m * factor < start + n_pixels``. Equivalently, they are the
    ``True`` entries of a boolean mask laid over the global lattice.
`count`
    An optional non-negative cap on the number of selected output samples. When set,
    the first ``count`` samples in increasing ``m`` are kept and the rest are dropped.
    It does not move the window or change the spacing or positions of the kept
    samples; it only limits how many are returned.
`filter support`
    The input pixels read by a kernel to produce one output sample. This is distinct
    from a *window*: a window is the data slice processed by a call, while the filter
    support is the neighbourhood used by the filter inside that slice.
`resolved layout`
    An ``AxisLayout`` or ``QuicklookLayout`` with explicit output indexes and
    positions for a given input shape, as returned in ``QuicklookResult.layout``.

### How axis resolution works

Think of the full input axis as a ruler marked in input pixels and of an
``AxisGrid`` as a sampling comb laid over it. The comb teeth are at the global
positions ``m * factor``. The comb is fixed and global: a window is a cut-out over
the ruler, and resolving the grid selects only the teeth inside that cut-out. Moving
the window changes which output samples are selected, never where they sit.

With ``factor = 2.5``, ``start = 2`` and a window of 4 input pixels (``[2, 6)``):

```text
input ruler:    0     1     2     3     4     5     6
comb:           x           x           x           x     factor = 2.5
global pos:     0          2.5         5.0         7.5

window:               [------- [2, 6) -------)
selected:                    x           x
global index m:              1           2
global pos:                  2.5         5.0
local pos:                   0.5         3.0
```

The same selection seen as a mask over the lattice indexes:

```text
lattice index m:    0     1     2     3
lattice position:   0    2.5   5.0   7.5
mask:               F     T     T     F     window = [2, 6)
```

For that window, ``AxisGrid(factor=2.5, start=2).resolve(4)`` returns an
``AxisLayout`` whose ``indexes`` are ``[1, 2]``, ``global_positions`` are
``[2.5, 5.0]`` and ``local_positions`` are ``[0.5, 3.0]``. Local positions are
measured from the window start and are the positions used to read the input window
and interpolate its axis coordinates. If ``count = 1``, only the first selected
sample (global index 1, position 2.5) is returned; its position is unchanged.

``QuicklookGrid`` combines one ``AxisGrid`` for lines and one for samples and
optionally records the ground cell size. Resolving it returns a ``QuicklookLayout``
containing the resolved data for both axes.

### Windowed processing

Because the lattice is global, selections from adjacent windows are consistent:
concatenating them reproduces the selection of the combined window without shifting
or rounding drift. A window start alone is not enough for filtering across
boundaries: the filter reads input pixels around each output sample, so a window
used for filtering needs enough halo and ``count`` (or cropping) to discard outputs
whose full filter support is not available.

The grid only describes output sampling positions and axis coordinates. It does not
apply geographic flips, georeferencing or display transformations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import numpy.typing as npt

__all__ = ["AxisGrid", "AxisLayout", "QuicklookGrid", "QuicklookLayout"]


@dataclass(frozen=True, slots=True)
class AxisLayout:
    """Resolved output sampling for one axis.

    An ``AxisLayout`` describes where output samples lie along one input axis.
    Output sample ``m`` (``m >= 0``) sits at input pixel position
    ``m * factor``; see the module docstring for the ruler and comb terminology.
    The window starts at input position ``start`` and has ``n_pixels`` input
    pixels.

    Attributes
    ----------
    factor : float
        spacing in input pixels between consecutive output samples
    start : float
        input pixel position where the window starts, measured from the first
        pixel of the full input axis
    indexes : npt.NDArray
        selected global output indexes ``m`` in increasing order
    global_positions : npt.NDArray
        input pixel positions ``m * factor`` of the selected output samples
    local_positions : npt.NDArray
        selected output positions relative to the window start

    """

    factor: float
    start: float
    indexes: npt.NDArray[np.intp]
    global_positions: npt.NDArray[np.float64]
    local_positions: npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class QuicklookLayout:
    """Resolved output sampling for a quick look.

    The layout combines one ``AxisLayout`` for each raster axis and optionally the
    ground cell size. It is the data contract passed to kernels and stored in
    ``QuicklookResult.layout``.

    Attributes
    ----------
    lines : AxisLayout
        resolved azimuth (lines) axis sampling
    samples : AxisLayout
        resolved range (samples) axis sampling
    cell_size_m : float or None
        ground cell size in meters, when known

    """

    lines: AxisLayout
    samples: AxisLayout
    cell_size_m: float | None = None


@dataclass(frozen=True)
class AxisGrid:
    """Sampling comb for one axis of the input raster.

    An ``AxisGrid`` describes the requested sampling along one input axis and
    resolves it for a window length. Output sample ``m`` (``m >= 0``) sits at input
    pixel position ``m * factor``; see the module docstring for the ruler and comb
    terminology. The window starts at input position ``start`` and has ``n_pixels``
    input pixels. Resolution selects the output samples inside that window,
    optionally capped by ``count``.

    Parameters
    ----------
    factor : float
        spacing in input pixels between consecutive output samples; must be
        positive and finite
    start : float, optional
        input pixel position where the window starts, measured from the first
        pixel of the full input axis; must be finite and non-negative, by default 0.0
    count : int or None, optional
        maximum number of selected output samples to return; must be non-negative,
        and None returns all of them, by default None

    Examples
    --------
    >>> axis = AxisGrid(factor=2.5, start=2.0)
    >>> layout = axis.resolve(4)
    >>> layout.indexes.tolist()
    [1, 2]
    >>> layout.global_positions.tolist()
    [2.5, 5.0]
    >>> layout.local_positions.tolist()
    [0.5, 3.0]
    >>> axis.size(4)
    2

    """

    factor: float
    start: float = 0.0
    count: int | None = None

    def __post_init__(self) -> None:
        """Validate the subsampling factor, window start and output count."""
        if not (np.isfinite(self.factor) and self.factor > 0):
            msg = f"Subsampling factor must be a positive finite number, got {self.factor}."
            raise ValueError(msg)
        if not (np.isfinite(self.start) and self.start >= 0):
            msg = f"Window start must be a finite non-negative number, got {self.start}."
            raise ValueError(msg)
        if self.count is not None and self.count < 0:
            msg = f"Output count must be non-negative, got {self.count}."
            raise ValueError(msg)

    def _first_and_available(self, n_pixels: int) -> tuple[int, int]:
        """Return the first selected global index and the number of selected samples.

        The window covers ``[start, start + n_pixels)``. Membership is evaluated
        with the same ``m * factor`` product used by the resolved position fields,
        so no rounding drift is introduced at window boundaries.

        Raises
        ------
        ValueError
            if ``n_pixels`` is negative

        """
        if n_pixels < 0:
            msg = f"Window length must be non-negative, got {n_pixels}."
            raise ValueError(msg)

        first = int(np.ceil(self.start / self.factor))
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

    def _effective_count(self, available: int) -> int:
        """Return the effective output count for the window.

        The effective count is ``available`` when ``count`` is None; otherwise it is
        the explicit ``count`` after checking that it fits inside the window.

        Raises
        ------
        ValueError
            if the explicit ``count`` exceeds the number of selected samples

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

    def size(self, n_pixels: int) -> int:
        """Return the number of output samples selected by the window.

        Parameters
        ----------
        n_pixels : int
            length of the input window in pixels

        Returns
        -------
        int
            number of selected output samples, equal to the explicit ``count`` when
            given or to the number of selected samples in the window otherwise

        Raises
        ------
        ValueError
            if ``n_pixels`` is negative or an explicit ``count`` exceeds the number of
            selected samples in the window

        """
        _, available = self._first_and_available(n_pixels)
        return self._effective_count(available)

    def resolve(self, n_pixels: int) -> AxisLayout:
        """Resolve the selected output samples for an input window.

        The window covers input positions ``[start, start + n_pixels)``. Selected
        output indexes ``m`` are non-negative, increasing, and satisfy
        ``start <= m * factor < start + n_pixels``. When ``count`` is set, only the
        first ``count`` selected samples are returned.

        Parameters
        ----------
        n_pixels : int
            length of the input window in pixels

        Returns
        -------
        AxisLayout
            resolved indexes and positions for the window

        Raises
        ------
        ValueError
            if ``n_pixels`` is negative or an explicit ``count`` exceeds the number of
            selected samples in the window

        """
        first, available = self._first_and_available(n_pixels)
        effective_count = self._effective_count(available)
        indexes = np.arange(first, first + effective_count, dtype=np.intp)
        global_positions = np.asarray(indexes * self.factor, dtype=np.float64)
        return AxisLayout(
            factor=self.factor,
            start=self.start,
            indexes=indexes,
            global_positions=global_positions,
            local_positions=np.asarray(global_positions - self.start, dtype=np.float64),
        )


@dataclass(frozen=True)
class QuicklookGrid:
    """Two-axis output grid of a quick look.

    The grid combines one [`AxisGrid`][perseo_core.imaging.quicklook.grid.AxisGrid] for
    each raster axis: ``lines`` for azimuth (rows) and ``samples`` for range (columns).
    It describes the requested sampling for both axes and resolves it into a
    [`QuicklookLayout`][perseo_core.imaging.quicklook.grid.QuicklookLayout] for a given
    input window.

    Parameters
    ----------
    lines : AxisGrid
        azimuth (lines) axis sampling comb
    samples : AxisGrid
        range (samples) axis sampling comb
    cell_size_m : float or None, optional
        ground cell size in meters, when known, by default None

    Examples
    --------
    >>> grid = QuicklookGrid.from_factors(lines_factor=1.0, samples_factor=5.9, cell_size_m=14.0)
    >>> grid.shape(20000, 20000)
    (20000, 3390)
    >>> grid.lines.factor, grid.samples.factor, grid.cell_size_m
    (1.0, 5.9, 14.0)

    """

    lines: AxisGrid
    samples: AxisGrid
    cell_size_m: float | None = None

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
        passing them to the class. The optional starts are the global input positions
        where the current input window begins; the optional outputs cap how many
        selected samples are kept (for example to drop trailing halo outputs).

        Parameters
        ----------
        lines_factor : float
            azimuth subsampling factor, strictly positive and finite
        samples_factor : float
            range subsampling factor, strictly positive and finite
        lines_start : float, optional
            global input line of the window's first line; finite and non-negative,
            by default 0.0
        samples_start : float, optional
            global input sample of the window's first sample; finite and non-negative,
            by default 0.0
        lines_out : int or None, optional
            maximum number of selected output lines; non-negative, and None derives it
            from the input, by default None
        samples_out : int or None, optional
            maximum number of selected output samples; non-negative, and None derives
            it from the input, by default None
        cell_size_m : float or None, optional
            ground cell size in meters, when known, by default None

        Returns
        -------
        QuicklookGrid
            grid with the requested parameters

        Raises
        ------
        ValueError
            if any factor, start or output count is invalid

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

    def shape(self, lines: int, samples: int) -> tuple[int, int]:
        """Return the selected output shape for an input window of the given shape.

        Parameters
        ----------
        lines : int
            number of input lines in the window
        samples : int
            number of input samples in the window

        Returns
        -------
        tuple of int
            number of selected output lines and samples

        Raises
        ------
        ValueError
            if either window length is negative or an explicit output count exceeds
            the number of selected samples in the window

        """
        return (self.lines.size(lines), self.samples.size(samples))

    def resolve(self, lines: int, samples: int) -> QuicklookLayout:
        """Resolve both axes for an input window of the given shape.

        Parameters
        ----------
        lines : int
            number of input lines in the window
        samples : int
            number of input samples in the window

        Returns
        -------
        QuicklookLayout
            resolved layout for lines and samples, preserving ``cell_size_m``

        Raises
        ------
        ValueError
            if either window length is negative or an explicit output count exceeds
            the number of selected samples in the window

        Examples
        --------
        >>> layout = QuicklookGrid.from_factors(1.0, 2.5).resolve(60, 20)
        >>> layout.lines.indexes.size, layout.samples.indexes.size
        (60, 8)

        """
        return QuicklookLayout(
            lines=self.lines.resolve(lines),
            samples=self.samples.resolve(samples),
            cell_size_m=self.cell_size_m,
        )
