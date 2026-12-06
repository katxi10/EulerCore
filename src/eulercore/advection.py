"""1D linear advection dphi/dt + a dphi/dx = 0 in finite-volume form.

    dphi_i/dt = -(F[i+1/2] - F[i-1/2]) / dx,   F = upwind_flux(phiL, phiR, a)

with face states from eulercore.reconstruction.
"""

import math

from eulercore.backend import xp
from eulercore.boundary import fill_periodic
from eulercore.reconstruction import reconstruct
from eulercore.timestepping import INTEGRATORS


def upwind_flux(phiL, phiR, a):
    """Exact Riemann flux of linear advection: a*phiL if a > 0, else a*phiR."""
    return 0.5 * (a + abs(a)) * phiL + 0.5 * (a - abs(a)) * phiR


def advection_rhs(phi, grid, a, scheme="muscl", limiter="vanleer", bc=fill_periodic):
    """Semi-discrete right-hand side L(phi) = -(F[1:] - F[:-1]) / dx.

    Fills the ghost cells of `phi` in place via `bc`, returns an array of the
    shape of `phi` with zeros in the ghost cells.
    """
    bc(phi, grid)
    phiL, phiR = reconstruct(phi, grid, scheme, limiter)
    F = upwind_flux(phiL, phiR, a)
    dphi = xp.zeros_like(phi)
    dphi[..., grid.interior] = -(F[..., 1:] - F[..., :-1]) / grid.dx
    return dphi


def solve_advection(
    phi0,
    grid,
    a,
    t_end,
    cfl=0.5,
    scheme="muscl",
    limiter="vanleer",
    integrator="ssprk3",
    bc=fill_periodic,
):
    """Advance phi0 from t = 0 to t_end with constant time step.

    The step is dt = t_end / n_steps with the smallest n_steps that keeps the
    Courant number |a| dt / dx <= cfl, so t_end is reached exactly.

    Returns
    -------
    phi : array, same shape as phi0 (ghost cells filled)
    n_steps : int
    """
    if a == 0.0 or t_end <= 0.0:
        return phi0.copy(), 0
    step = INTEGRATORS[integrator]
    dt_max = cfl * grid.dx / abs(a)
    # Guard against round-off: t_end/dt_max = 100.0000000001 must give 100 steps.
    n_steps = max(1, math.ceil(t_end / dt_max * (1.0 - 1e-12)))
    dt = t_end / n_steps

    def L(phi):
        return advection_rhs(phi, grid, a, scheme, limiter, bc)

    phi = phi0.copy()
    for _ in range(n_steps):
        phi = step(phi, dt, L)
    bc(phi, grid)
    return phi, n_steps


__all__ = ["upwind_flux", "advection_rhs", "solve_advection"]
