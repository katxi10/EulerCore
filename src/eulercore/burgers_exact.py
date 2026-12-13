"""Exact cell averages for the inviscid Burgers equation.

1. Sine wave u0 = c + A sin(2 pi x) on the periodic domain [0, 1], before and
   after breaking (t_b = 1 / (2 pi A)). Below for c = 0; c != 0 follows from
   Galilean invariance, u(x, t) = c + w(x - c t, t).

   Characteristics: x = xi + t u0(xi), u = u0(xi). With dx = (1 + t u0') dxi,

       int u dx = [ U0(xi) + t u0(xi)^2 / 2 ],    U0 = -A cos(2 pi xi) / (2 pi),

   so cell averages only need xi at the cell faces. By symmetry the shock that
   forms at t_b stays at x = 1/2. For x < 1/2 the physical root is the one on
   the increasing branch of g(xi) = xi + t u0(xi) with xi < 1/2; for x > 1/2
   use u(x) = -u(1 - x).

2. Riemann problem u = uL (x < x0), uR (x > x0): shock with speed
   s = (uL + uR)/2 if uL > uR, else rarefaction u = (x - x0)/t between uL and uR.
   Cell averages from an antiderivative in eta = (x - x0)/t.

Setup code: NumPy on the host, moved to the backend with xp.asarray.
"""

import numpy as np

from eulercore.backend import to_numpy, xp
from eulercore.boundary import fill_periodic


# =============================================================================
# 1) Sine wave
# =============================================================================
# t_b = -1 / min u0' = 1 / (2 pi A) for u0 = A sin(2 pi x).
def breaking_time(amplitude=1.0):
    return 1.0 / (2.0 * np.pi * amplitude)


# Root xi in [0, xi_max] of xi + t A sin(2 pi xi) = x for x in [0, 1/2] (bisection).
def _xi_left_branch(x, t, A, n_iter=60):
    c = 2.0 * np.pi * t * A
    # g'(xi) = 1 + c cos(2 pi xi) = 0  ->  maximum of g in (1/4, 1/2) once c > 1
    xi_max = np.arccos(-1.0 / c) / (2.0 * np.pi) if c > 1.0 else 0.5
    lo = np.zeros_like(x)
    hi = np.full_like(x, xi_max)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        below = mid + t * A * np.sin(2.0 * np.pi * mid) < x
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return 0.5 * (lo + hi)


# G(xi) = U0(xi) + t u0(xi)^2 / 2 with int_{x(a)}^{x(b)} u dx = G(b) - G(a).
def _antiderivative(xi, t, A):
    s = np.sin(2.0 * np.pi * xi)
    return -A * np.cos(2.0 * np.pi * xi) / (2.0 * np.pi) + 0.5 * t * (A * s) ** 2


# G at physical positions x in [0, 1]; side = -1/+1 picks the branch at x = 1/2.
def _G_at(x, t, A, side):
    x = np.asarray(x, dtype=float)
    left = (x < 0.5) | ((x == 0.5) & (side < 0))
    # right half by symmetry: xi_R(x) = 1 - xi_L(1 - x)
    xi = np.where(left, _xi_left_branch(np.minimum(x, 0.5), t, A),
                  1.0 - _xi_left_branch(np.minimum(1.0 - x, 0.5), t, A))
    return _antiderivative(xi, t, A)


# int_a^b w dx of the zero-mean solution w for 0 <= a <= b <= 1 (split at the shock).
def _integral_01(a, b, t, A):
    if t == 0.0:
        return (np.cos(2 * np.pi * a) - np.cos(2 * np.pi * b)) * A / (2 * np.pi)
    a1, b1 = a, np.minimum(b, 0.5)
    a2, b2 = np.maximum(a, 0.5), b
    left_part = np.where(b1 > a1, _G_at(b1, t, A, -1) - _G_at(a1, t, A, -1), 0.0)
    right_part = np.where(b2 > a2, _G_at(b2, t, A, +1) - _G_at(a2, t, A, +1), 0.0)
    return left_part + right_part


# Exact cell averages of the Burgers solution with u0 = mean + A sin(2 pi x) on [0, 1].
#
# Valid before and after breaking. Galilean invariance: u(x, t) = mean + w(x - mean*t, t)
# with w the zero-mean solution, whose shock sits at x = 1/2; so the shock of u
# moves with speed `mean`. Requires a grid on [0, 1]; ghost cells are filled
# periodically.
def sine_wave(grid, t, amplitude=1.0, mean=0.0):
    if grid.x_min != 0.0 or grid.x_max != 1.0:
        raise ValueError("sine_wave needs a grid on [0, 1]")
    xf = to_numpy(grid.x_faces[grid.interior_faces])
    dx = grid.dx
    a = np.mod(xf[:-1] - mean * t, 1.0)  # left face in the co-moving frame, in [0, 1)
    b = a + dx
    wraps = b > 1.0
    inside = _integral_01(a, np.minimum(b, 1.0), t, amplitude)
    wrapped = _integral_01(np.zeros_like(a), np.where(wraps, b - 1.0, 0.0), t, amplitude)
    integral = inside + np.where(wraps, wrapped, 0.0)
    u = np.zeros(grid.n_total)
    u[grid.interior] = mean + integral / dx
    return fill_periodic(xp.asarray(u), grid)


# =============================================================================
# 2) Riemann problem
# =============================================================================
# Continuous P(eta) with P' = u(eta) of the self-similar Riemann solution.
def _riemann_antiderivative(eta, uL, uR):
    if uL > uR:  # shock
        s = 0.5 * (uL + uR)
        return np.where(eta <= s, uL * eta, uL * s + uR * (eta - s))
    # rarefaction: u = clip(eta, uL, uR)
    a, b = uL, uR
    return np.where(
        eta <= a,
        a * eta,
        np.where(eta <= b, a * a + 0.5 * (eta * eta - a * a), a * a + 0.5 * (b * b - a * a) + b * (eta - b)),
    )


# Exact cell averages of the Burgers Riemann problem (all cells incl. ghosts).
def riemann(grid, uL, uR, x0, t):
    xf = to_numpy(grid.x_faces)
    xl, xr = xf[:-1], xf[1:]
    if t == 0.0:
        left_len = np.clip(x0 - xl, 0.0, grid.dx)
        u = (uL * left_len + uR * (grid.dx - left_len)) / grid.dx
    else:
        P = lambda x: _riemann_antiderivative((x - x0) / t, uL, uR)  # noqa: E731
        u = t * (P(xr) - P(xl)) / grid.dx
    return xp.asarray(u)


# Rankine-Hugoniot speed s = [f]/[u] = (uL + uR)/2.
def riemann_shock_speed(uL, uR):
    return 0.5 * (uL + uR)


__all__ = ["breaking_time", "sine_wave", "riemann", "riemann_shock_speed"]
