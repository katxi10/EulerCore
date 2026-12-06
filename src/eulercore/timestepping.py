"""Explicit time integrators for semi-discrete systems dphi/dt = L(phi).

The steppers know nothing about grids: L takes the full state array (ghost
cells included) and returns an array of the same shape. L is expected to fill
the ghost cells of its argument itself (boundary conditions) and to return
zeros there.

SSP-RK2 and SSP-RK3 (Shu & Osher 1988) are convex combinations of forward
Euler steps. Any property forward Euler has under a CFL limit (TVD,
boundedness) therefore carries over with the same limit.
"""


def euler_step(phi, dt, L):
    """Forward Euler, first order."""
    return phi + dt * L(phi)


def ssp_rk2_step(phi, dt, L):
    """SSP-RK2 (Heun), second order."""
    phi1 = phi + dt * L(phi)
    return 0.5 * phi + 0.5 * (phi1 + dt * L(phi1))


def ssp_rk3_step(phi, dt, L):
    """SSP-RK3 (Shu-Osher), third order."""
    phi1 = phi + dt * L(phi)
    phi2 = 0.75 * phi + 0.25 * (phi1 + dt * L(phi1))
    return phi / 3.0 + 2.0 / 3.0 * (phi2 + dt * L(phi2))


INTEGRATORS = {
    "euler": euler_step,
    "ssprk2": ssp_rk2_step,
    "ssprk3": ssp_rk3_step,
}

__all__ = ["euler_step", "ssp_rk2_step", "ssp_rk3_step", "INTEGRATORS"]
