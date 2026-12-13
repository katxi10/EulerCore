"""Inviscid Burgers equation du/dt + d(u^2/2)/dx = 0 in finite-volume form.

Numerical fluxes F(uL, uR) for the convex flux f(u) = u^2/2:

godunov   exact Riemann solution at x/t = 0; entropy-satisfying
rusanov   local Lax-Friedrichs; more diffusive, needs only a wave-speed bound
roe       Murman-Roe upwinding by the sign of (uL + uR)/2. Satisfies
          Rankine-Hugoniot but NOT the entropy condition: a transonic
          rarefaction (uL < 0 < uR) stays an expansion shock. For
          demonstration only.

nonconservative_rhs discretises u du/dx instead of d(u^2/2)/dx. It is
consistent for smooth solutions but converges to shocks with the wrong
speed. For demonstration only.
"""

from eulercore.backend import to_numpy, xp
from eulercore.boundary import fill_periodic
from eulercore.fv import fv_rhs
from eulercore.timestepping import INTEGRATORS


# =============================================================================
# 1) Physical and numerical fluxes
# =============================================================================
# Physical flux f(u) = u^2 / 2.
def burgers_flux(u):
    return 0.5 * u * u


# Godunov flux for f = u^2/2: max(f(max(uL, 0)), f(min(uR, 0))).
#
# Covers all cases of the exact Riemann solution without branches:
# shock (uL > uR): upwind by the sign of s = (uL + uR)/2;
# rarefaction (uL <= uR): f(uL) if uL > 0, f(uR) if uR < 0, else f(0) = 0
# (transonic: the sonic point u = 0 sits on the face).
def godunov_flux(uL, uR):
    return xp.maximum(burgers_flux(xp.maximum(uL, 0.0)), burgers_flux(xp.minimum(uR, 0.0)))


# Rusanov (local Lax-Friedrichs) flux with wave speed max(|uL|, |uR|).
def rusanov_flux(uL, uR):
    smax = xp.maximum(xp.abs(uL), xp.abs(uR))
    return 0.5 * (burgers_flux(uL) + burgers_flux(uR)) - 0.5 * smax * (uR - uL)


# Murman-Roe flux: upwind by the Roe speed a = (uL + uR)/2. No entropy fix.
def roe_flux(uL, uR):
    a = 0.5 * (uL + uR)
    return 0.5 * (burgers_flux(uL) + burgers_flux(uR)) - 0.5 * xp.abs(a) * (uR - uL)


FLUXES = {"godunov": godunov_flux, "rusanov": rusanov_flux, "roe": roe_flux}


# =============================================================================
# 2) Semi-discrete right-hand sides
# =============================================================================
# Conservative semi-discrete right-hand side -(F[1:] - F[:-1]) / dx.
def burgers_rhs(u, grid, flux="godunov", scheme="muscl", limiter="vanleer", bc=fill_periodic):
    return fv_rhs(u, grid, FLUXES[flux], scheme, limiter, bc)


# First-order upwind discretisation of -u du/dx (NOT conservative).
#
# du_i/dt = -u_i (u_i - u_{i-1})/dx  if u_i > 0,  -u_i (u_{i+1} - u_i)/dx  else.
def nonconservative_rhs(u, grid, bc=fill_periodic):
    bc(u, grid)
    ng, n = grid.n_ghost, grid.n
    uc = u[..., ng : ng + n]
    back = (uc - u[..., ng - 1 : ng + n - 1]) / grid.dx
    fwd = (u[..., ng + 1 : ng + n + 1] - uc) / grid.dx
    du = xp.zeros_like(u)
    du[..., grid.interior] = -uc * xp.where(uc > 0.0, back, fwd)
    return du


# =============================================================================
# 3) Time integration
# =============================================================================
# max |u| over the interior cells (host float; one device sync per call).
def max_wave_speed(u, grid):
    return float(to_numpy(xp.max(xp.abs(u[..., grid.interior]))))


# Advance u0 to t_end with adaptive time step dt = cfl * dx / max|u|.
#
# The last step is shortened to hit t_end exactly.
#
# Returns:
#   u : array, same shape as u0 (ghost cells filled)
#   n_steps : int
def solve_burgers(
    u0,
    grid,
    t_end,
    cfl=0.5,
    flux="godunov",
    scheme="muscl",
    limiter="vanleer",
    integrator="ssprk3",
    bc=fill_periodic,
    conservative=True,
):
    step = INTEGRATORS[integrator]
    if conservative:

        def L(v):
            return burgers_rhs(v, grid, flux, scheme, limiter, bc)

    else:

        def L(v):
            return nonconservative_rhs(v, grid, bc)

    u = u0.copy()
    t, n_steps = 0.0, 0
    while t < t_end * (1.0 - 1e-14):
        smax = max_wave_speed(u, grid)
        if smax == 0.0:  # u = 0 everywhere: nothing moves
            break
        dt = min(cfl * grid.dx / smax, t_end - t)
        u = step(u, dt, L)
        t += dt
        n_steps += 1
    bc(u, grid)
    return u, n_steps


__all__ = [
    "burgers_flux",
    "godunov_flux",
    "rusanov_flux",
    "roe_flux",
    "FLUXES",
    "burgers_rhs",
    "nonconservative_rhs",
    "max_wave_speed",
    "solve_burgers",
]
