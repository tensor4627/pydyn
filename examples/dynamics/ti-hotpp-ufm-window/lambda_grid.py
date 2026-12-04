"""Where the TI windows sit on [0, 1].

`run.py` places one window on this grid and `integrate.py` re-derives it to
weight the results, so the two have to agree exactly.  They each used to carry
their own copy of the formula; with one grid that was survivable for a one-line
expression, but the two files can only be trusted to stay in step by accident,
so the formula lives here once.

**The grid is a choice, not a convention**, and the two paths of a two-path
campaign may want different ones. The example uses the heuristic that its
integrands could be steep at opposite ends:

    reference path   ideal gas -> reference fluid    steep at lambda -> 0
    coupling path    reference fluid -> target       steep at lambda -> 1

A trapezoid's error comes from how much the integrand bends inside a panel, so
a grid is only accurate where its panels are narrow.  These two are simply
shaped, and each is narrow at one end:

    squared   lambda_i = (i/nwin)^2               narrow at lambda -> 0
    cosine    lambda_i = (1 - cos(pi i/nwin))/2   narrow at both ends

`PATH_GRIDS` below gives each path a grid with extra resolution at its presumed
steep end. This is a choice to test, not a measured property of the supplied
target or a general rule of TI. Inspect the integrands and compare a finer nwin.
"""
from __future__ import annotations

import math

GRIDS = ("squared", "cosine")

# Which grid each path integrates on.  `run.py` places windows with it and
# `integrate.py` re-derives it, so it lives here for the same reason the
# formula does: one definition, read by both, so the two cannot drift apart.
#
# Read this as the example's choice for these two integrand shapes, not as a
# rule about two-path TI -- see the module docstring.
PATH_GRIDS = {"reference": "squared", "coupling": "cosine"}


def lambda_at(grid: str, index: int, nwin: int) -> float:
    """lambda for one window.  `index` runs 0..nwin inclusive.

    The endpoints are returned exactly rather than computed: integrate.py
    validates each window's recorded lambda against this function with an
    absolute tolerance of 1e-12, and cos(pi) is only approximately -1.0, so a
    computed endpoint could fail its own check depending on the platform's libm.
    """
    if nwin < 1:
        raise ValueError(f"nwin must be >= 1, got {nwin}")
    if not 0 <= index <= nwin:
        raise ValueError(f"window {index} outside 0..{nwin}")
    if index == 0:
        return 0.0
    if index == nwin:
        return 1.0
    if grid == "squared":
        return (index / nwin) ** 2
    if grid == "cosine":
        return (1.0 - math.cos(math.pi * index / nwin)) / 2.0
    raise ValueError(f"unknown lambda grid {grid!r}; known: {', '.join(GRIDS)}")


def lambda_grid(grid: str, nwin: int):
    """The whole grid, as a list of nwin+1 floats in increasing order."""
    return [lambda_at(grid, index, nwin) for index in range(nwin + 1)]
