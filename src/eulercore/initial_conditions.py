"""Exact cell averages of test profiles on periodic 1D grids.

Finite volumes store cell averages, so initial data and reference solutions
are cell averages too (not point values at the centres, which would add an
O(dx^2) error of their own).

Setup code: computed once with NumPy/SciPy on the host, then moved to the
backend with xp.asarray.
"""

import numpy as np
from scipy.special import erf

from eulercore.backend import to_numpy, xp


def _cell_bounds(grid):
    xf = to_numpy(grid.x_faces)
    return xf[:-1], xf[1:]


def _images(x0, grid):
    """Periodic images of a position, wrapped into the domain first."""
    x0 = grid.x_min + (x0 - grid.x_min) % grid.length
    return (x0 - grid.length, x0, x0 + grid.length)


def gaussian(grid, x0, sigma):
    """Cell averages of exp(-((x - x0)/sigma)^2), periodic in x (all cells incl. ghosts)."""
    xl, xr = _cell_bounds(grid)
    avg = np.zeros(grid.n_total)
    for c in _images(x0, grid):
        avg += erf((xr - c) / sigma) - erf((xl - c) / sigma)
    avg *= 0.5 * np.sqrt(np.pi) * sigma / grid.dx
    return xp.asarray(avg)


def square(grid, x0, width):
    """Cell averages of the indicator of [x0 - width/2, x0 + width/2], periodic in x."""
    if not 0.0 < width < grid.length:
        raise ValueError("width must be in (0, domain length)")
    xl, xr = _cell_bounds(grid)
    avg = np.zeros(grid.n_total)
    for c in _images(x0, grid):
        overlap = np.minimum(xr, c + 0.5 * width) - np.maximum(xl, c - 0.5 * width)
        avg += np.maximum(overlap, 0.0)
    avg /= grid.dx
    return xp.asarray(avg)


def cell_average(func, grid, n_gauss=5):
    """Cell averages of a smooth function func(x) (NumPy-vectorised) by Gauss-Legendre quadrature.

    n_gauss points integrate polynomials of degree 2*n_gauss - 1 exactly. All
    cells incl. ghosts.
    """
    nodes, weights = np.polynomial.legendre.leggauss(n_gauss)
    xc = to_numpy(grid.x_centres)
    avg = np.zeros(grid.n_total)
    for xi, w in zip(nodes, weights):
        avg += 0.5 * w * func(xc + 0.5 * grid.dx * xi)
    return xp.asarray(avg)


PROFILES = {"gaussian": gaussian, "square": square}

__all__ = ["gaussian", "square", "cell_average", "PROFILES"]
