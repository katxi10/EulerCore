"""Discrete operators on the 2D staggered (MAC) grid.

Layout (see Grid2D): p in cells, u on x-faces, v on y-faces, all with ghost
layers. u[i, j] is the left face of cell (i, j), v[i, j] its bottom face.

    divergence  D: faces -> cells   (u[i+1,j] - u[i,j])/dx + (v[i,j+1] - v[i,j])/dy
    gradient    G: cells -> faces   ((p[i,j] - p[i-1,j])/dx,  (p[i,j] - p[i,j-1])/dy)
    laplacian   L: cells -> cells   five-point stencil

D G = L exactly, and the matrix of L is the Kronecker sum of the 1D matrices,
L = Lx (x) Iy + Ix (x) Ly. Every operator is a compact central difference, so
second order, exact for linear (D, G) or quadratic (L) fields.

Boundary conditions for p: bc = ((left, right), (bottom, top)) with PoissonBC
from eulercore.poisson. Operators fill the ghost cells of p only if bc is
given; with bc=None they use the ghosts as they are (e.g. set exactly in tests).
"""

import scipy.sparse as sp

from eulercore.backend import xp
from eulercore.boundary import fill_periodic
from eulercore.poisson import assemble_laplacian as assemble_laplacian_1d
from eulercore.poisson import fill_ghosts as fill_ghosts_1d


# =============================================================================
# 1) Ghost cells
# =============================================================================
# Fill the ghost cells of a cell array in place: x-direction first, then y.
#
# Uses the 1D reflections of poisson.fill_ghosts along each axis (the x pass
# works on the transposed view). Corner ghosts are not used by the operators.
def fill_ghosts_p(p, grid, bc):
    bc_x, bc_y = bc
    fill_ghosts_1d(p.T, grid.x, bc_x)
    fill_ghosts_1d(p, grid.y, bc_y)
    return p


# Periodic ghost values (and duplicate boundary faces) for u and v, in place.
#
# u: faces in x (u[g + nx] = u[g]), cells in y.  v: cells in x, faces in y.
def fill_periodic_uv(u, v, grid):
    g, nx, ny = grid.n_ghost, grid.nx, grid.ny
    if nx < g + 1 or ny < g + 1:
        raise ValueError("periodic face fill needs nx, ny >= n_ghost + 1")
    u[:g, :] = u[nx : nx + g, :]
    u[g + nx :, :] = u[g : 2 * g + 1, :]
    fill_periodic(u, grid.y)
    v[:, :g] = v[:, ny : ny + g]
    v[:, g + ny :] = v[:, g : 2 * g + 1]
    fill_periodic(v.T, grid.x)
    return u, v


# =============================================================================
# 2) Operators
# =============================================================================
# Cell divergence of the face field (u, v); cell array with zero ghosts.
def divergence(u, v, grid):
    g, nx, ny = grid.n_ghost, grid.nx, grid.ny
    div = grid.zeros_p()
    div[grid.p_interior] = (u[g + 1 : g + nx + 1, g : g + ny] - u[g : g + nx, g : g + ny]) / grid.dx + (
        v[g : g + nx, g + 1 : g + ny + 1] - v[g : g + nx, g : g + ny]
    ) / grid.dy
    return div


# Face gradient of a cell field on all interior faces (incl. boundary faces).
#
# Returns (gx, gy) with shapes u_shape, v_shape and zeros in the ghost faces.
def gradient(p, grid, bc=None):
    if bc is not None:
        fill_ghosts_p(p, grid, bc)
    g, nx, ny = grid.n_ghost, grid.nx, grid.ny
    gx = grid.zeros_u()
    gy = grid.zeros_v()
    gx[grid.u_interior] = (p[g : g + nx + 1, g : g + ny] - p[g - 1 : g + nx, g : g + ny]) / grid.dx
    gy[grid.v_interior] = (p[g : g + nx, g : g + ny + 1] - p[g : g + nx, g - 1 : g + ny]) / grid.dy
    return gx, gy


# Five-point Laplacian of a cell field; cell array with zero ghosts.
def laplacian(p, grid, bc=None):
    if bc is not None:
        fill_ghosts_p(p, grid, bc)
    g, nx, ny = grid.n_ghost, grid.nx, grid.ny
    I = slice(g, g + nx)  # noqa: E741
    J = slice(g, g + ny)
    lap = grid.zeros_p()
    lap[grid.p_interior] = (p[g - 1 : g + nx - 1, J] - 2.0 * p[I, J] + p[g + 1 : g + nx + 1, J]) / grid.dx**2 + (
        p[I, g - 1 : g + ny - 1] - 2.0 * p[I, J] + p[I, g + 1 : g + ny + 1]
    ) / grid.dy**2
    return lap


# Sparse matrix of the homogeneous five-point Laplacian on the nx*ny interior cells.
#
# Kronecker sum of the 1D matrices; unknowns ordered like p[interior].ravel()
# (C order: index i * ny + j).
def assemble_laplacian(grid, bc):
    Lx = assemble_laplacian_1d(grid.x, bc[0])
    Ly = assemble_laplacian_1d(grid.y, bc[1])
    return (sp.kron(Lx, sp.identity(grid.ny)) + sp.kron(sp.identity(grid.nx), Ly)).tocsr()


__all__ = [
    "fill_ghosts_p",
    "fill_periodic_uv",
    "divergence",
    "gradient",
    "laplacian",
    "assemble_laplacian",
]
