"""Generic semi-discrete finite-volume right-hand side in 1D.

    L(phi)_i = -(F[i+1/2] - F[i-1/2]) / dx

    1. fill ghost cells        bc(phi, grid)
    2. face states             phiL, phiR = reconstruct(phi, grid, scheme, limiter)
    3. numerical flux          F = numerical_flux(phiL, phiR)
    4. flux difference         one flux per face -> discrete conservation

Equation-specific modules (advection, burgers) only supply the numerical flux.
"""

from eulercore.backend import xp
from eulercore.boundary import fill_periodic
from eulercore.reconstruction import reconstruct


def fv_rhs(phi, grid, numerical_flux, scheme="muscl", limiter="vanleer", bc=fill_periodic):
    """Semi-discrete right-hand side of d(phi)/dt + dF(phi)/dx = 0.

    Fills the ghost cells of `phi` in place via `bc` and returns an array of
    the shape of `phi` with zeros in the ghost cells.
    """
    bc(phi, grid)
    phiL, phiR = reconstruct(phi, grid, scheme, limiter)
    F = numerical_flux(phiL, phiR)
    dphi = xp.zeros_like(phi)
    dphi[..., grid.interior] = -(F[..., 1:] - F[..., :-1]) / grid.dx
    return dphi


__all__ = ["fv_rhs"]
