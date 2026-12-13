"""Validation of 1D linear advection (step 1D-1).

Reference: the exact solution after one period equals the initial state.
"""

import numpy as np
import pytest

from eulercore.advection import advection_rhs, solve_advection, upwind_flux
from eulercore.analysis import l1_error, observed_order
from eulercore.backend import to_numpy, xp
from eulercore.grid import Grid1D
from eulercore.initial_conditions import gaussian, square
from eulercore.timestepping import INTEGRATORS


# =============================================================================
# 1) Setup and helpers
# =============================================================================
ALL_SCHEMES = [
    ("upwind", None),
    ("central", None),
    ("quick", None),
    ("muscl", "minmod"),
    ("muscl", "vanleer"),
    ("muscl", "superbee"),
    ("muscl", "none"),
]


# Advect `profile` over one period (a = 1, t_end = 1); exact solution = initial state
def run_one_period(n, profile, scheme, limiter, integrator="ssprk3", cfl=0.5, a=1.0):
    g = Grid1D(0.0, 1.0, n)
    phi0 = profile(g)
    phi, _ = solve_advection(phi0, g, a, 1.0, cfl, scheme, limiter or "vanleer", integrator)
    return g, phi0, phi


# =============================================================================
# 2) Building blocks
# =============================================================================
def test_upwind_flux_picks_upwind_state():
    phiL, phiR = xp.asarray([1.0]), xp.asarray([3.0])
    assert float(to_numpy(upwind_flux(phiL, phiR, 2.0))[0]) == 2.0
    assert float(to_numpy(upwind_flux(phiL, phiR, -2.0))[0]) == -6.0


@pytest.mark.parametrize("integrator, order", [("euler", 1), ("ssprk2", 2), ("ssprk3", 3)])
def test_integrator_order(integrator, order):
    # dy/dt = -y, y(0) = 1, error at t = 1 against exp(-1)
    step = INTEGRATORS[integrator]
    errs = []
    for n in (20, 40, 80):
        y, dt = xp.asarray([1.0]), 1.0 / n
        for _ in range(n):
            y = step(y, dt, lambda v: -v)
        errs.append(abs(float(to_numpy(y)[0]) - np.exp(-1.0)))
    assert observed_order([20, 40, 80], errs)[-1] == pytest.approx(order, abs=0.1)


def test_initial_conditions_have_exact_mass():
    g = Grid1D(0.0, 1.0, 37)
    sigma, width = 0.05, 0.3
    mass_g = float(to_numpy(xp.sum(gaussian(g, 0.5, sigma)[g.interior]))) * g.dx
    mass_s = float(to_numpy(xp.sum(square(g, 0.5, width)[g.interior]))) * g.dx
    assert mass_g == pytest.approx(sigma * np.sqrt(np.pi), rel=1e-13)
    assert mass_s == pytest.approx(width, rel=1e-13)


def test_rhs_is_zero_for_constant_state():
    g = Grid1D(0.0, 1.0, 16)
    phi = g.zeros() + 3.0
    for scheme, limiter in ALL_SCHEMES:
        dphi = advection_rhs(phi, g, 1.0, scheme, limiter or "vanleer")
        np.testing.assert_allclose(to_numpy(dphi), 0.0, atol=1e-12)


# =============================================================================
# 3) Exactness and conservation
# =============================================================================
def test_upwind_euler_cfl_one_is_exact_shift():
    # nu = 1: phi_i^{n+1} = phi_{i-1}^n, so one period reproduces the initial state.
    g, phi0, phi = run_one_period(64, lambda g: square(g, 0.5, 0.3), "upwind", None, "euler", cfl=1.0)
    np.testing.assert_allclose(to_numpy(phi), to_numpy(phi0), rtol=0, atol=1e-13)


@pytest.mark.parametrize("scheme, limiter", ALL_SCHEMES)
def test_mass_is_conserved(scheme, limiter):
    g, phi0, phi = run_one_period(100, lambda g: square(g, 0.3, 0.3), scheme, limiter)
    m0 = float(to_numpy(xp.sum(phi0[g.interior])))
    m1 = float(to_numpy(xp.sum(phi[g.interior])))
    assert m1 == pytest.approx(m0, rel=1e-13)


@pytest.mark.parametrize("scheme, limiter", ALL_SCHEMES)
def test_negative_velocity_is_mirror_image(scheme, limiter):
    # Advection with a < 0 of the mirrored profile = mirrored result for a > 0.
    g = Grid1D(0.0, 1.0, 50)
    phi0 = square(g, 0.3, 0.2)  # asymmetric position
    lim = limiter or "vanleer"
    pos, _ = solve_advection(phi0, g, 1.0, 0.37, 0.5, scheme, lim)
    neg, _ = solve_advection(phi0[::-1].copy(), g, -1.0, 0.37, 0.5, scheme, lim)
    np.testing.assert_allclose(to_numpy(neg)[::-1], to_numpy(pos), rtol=0, atol=1e-13)


# =============================================================================
# 4) Stability and boundedness
# =============================================================================
def test_central_with_forward_euler_is_unstable():
    # Amplification factor |1 - i nu sin(theta)| > 1 for every nu > 0.
    g, phi0, phi = run_one_period(100, lambda g: square(g, 0.5, 0.3), "central", None, "euler")
    assert float(to_numpy(xp.max(xp.abs(phi)))) > 10.0


@pytest.mark.parametrize("limiter", ["minmod", "vanleer", "superbee"])
@pytest.mark.parametrize("integrator", ["euler", "ssprk2", "ssprk3"])
def test_tvd_schemes_stay_bounded(limiter, integrator):
    # No new extrema: the square pulse stays inside [0, 1].
    g, _, phi = run_one_period(200, lambda g: square(g, 0.5, 0.3), "muscl", limiter, integrator, cfl=0.5)
    inner = to_numpy(phi[g.interior])
    assert inner.min() >= -1e-12
    assert inner.max() <= 1.0 + 1e-12


@pytest.mark.parametrize("scheme, limiter", [("central", None), ("quick", None), ("muscl", "none")])
def test_linear_second_order_schemes_oscillate(scheme, limiter):
    # Godunov's theorem: linear schemes of order > 1 cannot be monotone.
    g, _, phi = run_one_period(200, lambda g: square(g, 0.5, 0.3), scheme, limiter)
    inner = to_numpy(phi[g.interior])
    assert inner.max() > 1.05 or inner.min() < -0.05


# =============================================================================
# 5) Convergence (1D-1 validation)
# =============================================================================
NS = [100, 200, 400, 800]


# Smooth Gaussian for the convergence test
def smooth_pulse(g):
    return gaussian(g, 0.5, 0.1)


# Thresholds: measured L1 at N = 400 plus about 25 % margin.
@pytest.mark.parametrize(
    "scheme, limiter, integrator, min_order, max_l1_at_400",
    [
        ("upwind", None, "euler", 0.85, 2.4e-2),
        ("central", None, "ssprk3", 1.9, 1.0e-3),
        ("quick", None, "ssprk3", 1.9, 2.5e-4),
        ("muscl", "minmod", "ssprk3", 1.7, 2.2e-3),
        ("muscl", "vanleer", "ssprk3", 1.8, 8.0e-4),
    ],
)
def test_convergence_smooth_gaussian(scheme, limiter, integrator, min_order, max_l1_at_400):
    errs = []
    for n in NS:
        g, phi0, phi = run_one_period(n, smooth_pulse, scheme, limiter, integrator)
        errs.append(l1_error(phi, phi0, g))
    assert errs[NS.index(400)] < max_l1_at_400
    assert observed_order(NS, errs)[-1] > min_order
