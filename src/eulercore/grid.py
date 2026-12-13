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


# =============================================================================
# 1) 1D grid
# =============================================================================
# Uniform 1D grid on [x_min, x_max] with n interior cells and ghost layers.
#
# Parameters:
#   x_min, x_max : float
#       Domain bounds, x_max > x_min.
#   n : int
#       Number of interior cells, n >= 1.
#   n_ghost : int
#       Number of ghost cells on each side (default 2: enough for limited
#       second-order and QUICK stencils).
#
# Attributes:
#   dx : float
#       Cell width (x_max - x_min) / n.
#   length : float
#       Domain length x_max - x_min.
#   n_total : int
#       Number of cells including ghosts, n + 2 * n_ghost.
#   interior : slice
#       Cell slice of the interior cells, use as `phi[..., grid.interior]`.
#   interior_faces : slice
#       Face slice of the n + 1 faces that bound interior cells.
#   x_faces : array, shape (n_total + 1,)
#       Face positions including ghost region. x_faces[interior_faces][0] is
#       x_min and x_faces[interior_faces][-1] is x_max, both exactly.
#   x_centres : array, shape (n_total,)
#       Cell-centre positions including ghost cells.
class Grid1D:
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

    # Cell array of zeros including ghost cells.
    #
    # Shape (n_total,) if nvar is None, else (nvar, n_total).
    def zeros(self, nvar=None, dtype=None):
        shape = (self.n_total,) if nvar is None else (nvar, self.n_total)
        return xp.zeros(shape, dtype=dtype or xp.float64)

    def __repr__(self):
        return (
            f"Grid1D(x_min={self.x_min}, x_max={self.x_max}, "
            f"n={self.n}, n_ghost={self.n_ghost})"
        )


# =============================================================================
# 2) 2D staggered (MAC) grid
# =============================================================================
# Uniform 2D grid for the staggered (MAC) arrangement, built from two Grid1D.
#
# Array shapes incl. n_ghost ghost layers on every side (g = n_ghost):
#
#     p (cells)    (nx + 2g,     ny + 2g)        p[i, j] at (x_centres[i], y_centres[j])
#     u (x-faces)  (nx + 2g + 1, ny + 2g)        u[i, j] at (x_faces[i],   y_centres[j])
#     v (y-faces)  (nx + 2g,     ny + 2g + 1)    v[i, j] at (x_centres[i], y_faces[j])
#
# u[i, j] is the LEFT face of cell (i, j), v[i, j] its BOTTOM face, as in 1D.
# The interior slices (tuples, use as a[grid.p_interior]) include the
# boundary faces for u and v.
#
# Parameters:
#   x_min, x_max, nx, y_min, y_max, ny : domain and number of interior cells
#   n_ghost : ghost layers on each side (default 2)
class Grid2D:
    def __init__(self, x_min, x_max, nx, y_min, y_max, ny, n_ghost=2):
        self.x = Grid1D(x_min, x_max, nx, n_ghost)
        self.y = Grid1D(y_min, y_max, ny, n_ghost)
        self.n_ghost = self.x.n_ghost
        self.nx, self.ny = self.x.n, self.y.n
        self.dx, self.dy = self.x.dx, self.y.dx
        g = self.n_ghost
        self.p_shape = (self.x.n_total, self.y.n_total)
        self.u_shape = (self.x.n_total + 1, self.y.n_total)
        self.v_shape = (self.x.n_total, self.y.n_total + 1)
        self.p_interior = (slice(g, g + self.nx), slice(g, g + self.ny))
        self.u_interior = (slice(g, g + self.nx + 1), slice(g, g + self.ny))
        self.v_interior = (slice(g, g + self.nx), slice(g, g + self.ny + 1))
        self.cell_volume = self.dx * self.dy

    # --- coordinates (all incl. ghosts, indexing "ij") ---

    # (X, Y) of the cell centres, shape p_shape.
    def p_coords(self):
        return xp.meshgrid(self.x.x_centres, self.y.x_centres, indexing="ij")

    # (X, Y) of the x-face centres, shape u_shape.
    def u_coords(self):
        return xp.meshgrid(self.x.x_faces, self.y.x_centres, indexing="ij")

    # (X, Y) of the y-face centres, shape v_shape.
    def v_coords(self):
        return xp.meshgrid(self.x.x_centres, self.y.x_faces, indexing="ij")

    # --- allocation ---

    # Zero arrays incl. ghost layers for p (cells), u (x-faces) and v (y-faces)
    def zeros_p(self, dtype=None):
        return xp.zeros(self.p_shape, dtype=dtype or xp.float64)

    def zeros_u(self, dtype=None):
        return xp.zeros(self.u_shape, dtype=dtype or xp.float64)

    def zeros_v(self, dtype=None):
        return xp.zeros(self.v_shape, dtype=dtype or xp.float64)

    def __repr__(self):
        return (
            f"Grid2D(x=[{self.x.x_min}, {self.x.x_max}] nx={self.nx}, "
            f"y=[{self.y.x_min}, {self.y.x_max}] ny={self.ny}, n_ghost={self.n_ghost})"
        )


__all__ = ["Grid1D", "Grid2D"]
