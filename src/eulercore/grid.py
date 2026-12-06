"""Uniform Cartesian grids for cell-centred finite volumes.

Index convention (1D), arrays include ghost cells:

    cells  j = 0 ... n + 2*n_ghost - 1     interior: j = n_ghost ... n_ghost + n - 1
    faces  j = 0 ... n + 2*n_ghost         face j is the LEFT face of cell j

    |  g  |  g  |  0  |  1  | ... | n-1 |  g  |  g  |
    0     1     2     3     4         ...           n + 2*n_ghost

With this convention the finite-volume update of all cells is simply

    dphi/dt = -(F[1:] - F[:-1]) / dx

for a face-flux array F of length n_cells_total + 1.
"""

from eulercore.backend import xp


class Grid1D:
    """Uniform 1D grid on [x_min, x_max] with n interior cells and ghost layers.

    Parameters
    ----------
    x_min, x_max : float
        Domain bounds, x_max > x_min.
    n : int
        Number of interior cells, n >= 1.
    n_ghost : int
        Number of ghost cells on each side (default 2: enough for limited
        second-order and QUICK stencils).

    Attributes
    ----------
    dx : float
        Cell width (x_max - x_min) / n.
    length : float
        Domain length x_max - x_min.
    n_total : int
        Number of cells including ghosts, n + 2 * n_ghost.
    interior : slice
        Cell slice of the interior cells, use as ``phi[..., grid.interior]``.
    interior_faces : slice
        Face slice of the n + 1 faces that bound interior cells.
    x_faces : array, shape (n_total + 1,)
        Face positions including ghost region. x_faces[interior_faces][0] is
        x_min and x_faces[interior_faces][-1] is x_max, both exactly.
    x_centres : array, shape (n_total,)
        Cell-centre positions including ghost cells.
    """

    def __init__(self, x_min, x_max, n, n_ghost=2):
        x_min = float(x_min)
        x_max = float(x_max)
        if not x_max > x_min:
            raise ValueError(f"x_max must be > x_min, got [{x_min}, {x_max}]")
        if int(n) != n or n < 1:
            raise ValueError(f"n must be a positive integer, got {n}")
        if int(n_ghost) != n_ghost or n_ghost < 0:
            raise ValueError(f"n_ghost must be a non-negative integer, got {n_ghost}")

        self.x_min = x_min
        self.x_max = x_max
        self.n = int(n)
        self.n_ghost = int(n_ghost)

        self.length = x_max - x_min
        self.dx = self.length / self.n
        self.n_total = self.n + 2 * self.n_ghost
        self.interior = slice(self.n_ghost, self.n_ghost + self.n)
        self.interior_faces = slice(self.n_ghost, self.n_ghost + self.n + 1)

        # Faces as a linear blend between x_min and x_max: hits both bounds
        # exactly (x_min + n*dx would not, in floating point).
        t = xp.arange(-self.n_ghost, self.n + self.n_ghost + 1, dtype=xp.float64) / self.n
        self.x_faces = x_min * (1.0 - t) + x_max * t
        self.x_centres = 0.5 * (self.x_faces[:-1] + self.x_faces[1:])

    def zeros(self, nvar=None, dtype=None):
        """Cell array of zeros including ghost cells.

        Shape (n_total,) if nvar is None, else (nvar, n_total).
        """
        shape = (self.n_total,) if nvar is None else (nvar, self.n_total)
        return xp.zeros(shape, dtype=dtype or xp.float64)

    def __repr__(self):
        return (
            f"Grid1D(x_min={self.x_min}, x_max={self.x_max}, "
            f"n={self.n}, n_ghost={self.n_ghost})"
        )


__all__ = ["Grid1D"]
