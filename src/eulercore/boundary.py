"""Boundary conditions: fill ghost cells in place.

A boundary condition only touches ghost cells; flux and update code never
needs special cases at the boundary.
"""


def fill_periodic(phi, grid):
    """Periodic boundary in x: copy the last/first interior cells into the ghosts.

    Parameters
    ----------
    phi : array, shape (..., grid.n_total)
        Cell array including ghost cells; modified in place.
    grid : Grid1D
        Requires grid.n >= grid.n_ghost.

    Returns
    -------
    phi : the same array (for chaining).
    """
    ng, n = grid.n_ghost, grid.n
    if ng == 0:
        return phi
    if n < ng:
        raise ValueError(f"periodic fill needs n >= n_ghost, got n={n}, n_ghost={ng}")
    # left ghosts  <- last ng interior cells,  right ghosts <- first ng interior cells
    phi[..., :ng] = phi[..., n : n + ng]
    phi[..., ng + n :] = phi[..., ng : 2 * ng]
    return phi


def fill_transmissive(phi, grid):
    """Transmissive (zero-gradient) boundary: ghosts copy the adjacent interior cell.

    Waves leave the domain without (much) reflection; adequate as long as the
    solution near the boundary is nearly constant.
    """
    ng, n = grid.n_ghost, grid.n
    if ng == 0:
        return phi
    phi[..., :ng] = phi[..., ng : ng + 1]
    phi[..., ng + n :] = phi[..., ng + n - 1 : ng + n]
    return phi


BOUNDARY_CONDITIONS = {"periodic": fill_periodic, "transmissive": fill_transmissive}

__all__ = ["fill_periodic", "fill_transmissive", "BOUNDARY_CONDITIONS"]
