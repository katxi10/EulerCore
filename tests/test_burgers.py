"""Validation of the inviscid Burgers equation (step 1D-2).

References: exact solution from characteristics (sine wave, before and after
breaking) and exact Riemann solutions; shock speed from Rankine-Hugoniot.
"""

import numpy as np
import pytest

from eulercore import burgers_exact as ex
from eulercore.analysis import l1_error, observed_order
from eulercore.backend import to_numpy, xp
from eulercore.boundary import fill_periodic, fill_transmissive
from eulercore.burgers import (
    FLUXES,
    burgers_flux,
    godunov_flux,
    roe_flux,
    rusanov_flux,
    solve_burgers,
)
from eulercore.grid import Grid1D


# =============================================================================
# 1) Setup and helpers
# =============================================================================
T_B = ex.breaking_time()  # 1 / (2 pi) for u0 = sin(2 pi x)
MEAN = 0.5  # u0 = 0.5 + sin(2 pi x): moving shock, sign change of u (sonic points)
T_RIEMANN = 0.3
X0 = 0.5


# Solve the sine-wave problem u0 = MEAN + sin(2 pi x) up to time t
def run_sine(n, t, flux, scheme, limiter="vanleer", integrator="ssprk3"):
    g = Grid1D(0.0, 1.0, n)
    u, _ = solve_burgers(ex.sine_wave(g, 0.0, mean=MEAN), g, t, 0.5, flux, scheme, limiter, integrator)
    return g, u


# Solve a Riemann problem with discontinuity at X0 up to T_RIEMANN
def run_riemann(n, uL, uR, flux="godunov", scheme="upwind", conservative=True, integrator="ssprk3"):
    g = Grid1D(0.0, 1.0, n)
    u0 = ex.riemann(g, uL, uR, X0, 0.0)
    u, _ = solve_burgers(
        u0, g, T_RIEMANN, 0.5, flux, scheme, "vanleer", integrator,
        bc=fill_transmissive, conservative=conservative,
    )
    return g, u


# x where u crosses (uL + uR)/2, linear interpolation between centres.
def shock_position(g, u, uL, uR):
    x = to_numpy(g.x_centres[g.interior])
    v = to_numpy(u[g.interior]) - 0.5 * (uL + uR)
    i = np.nonzero(np.sign(v[:-1]) != np.sign(v[1:]))[0][0]
    return x[i] - v[i] * (x[i + 1] - x[i]) / (v[i + 1] - v[i])


# =============================================================================
# 2) Numerical fluxes
# =============================================================================
# u at x/t = 0 of the exact Riemann solution.
def exact_interface_state(uL, uR):
    shock = uL > uR
    s = 0.5 * (uL + uR)
    return np.where(shock, np.where(s > 0, uL, uR), np.clip(0.0, uL, uR))


@pytest.mark.parametrize("name", list(FLUXES))
def test_flux_consistency(name):
    u = xp.asarray(np.linspace(-2.0, 2.0, 41))
    np.testing.assert_allclose(to_numpy(FLUXES[name](u, u)), to_numpy(burgers_flux(u)), rtol=1e-15)


def test_godunov_flux_is_exact_riemann_flux():
    rng = np.random.default_rng(seed=0)
    uL, uR = rng.uniform(-2, 2, 1000), rng.uniform(-2, 2, 1000)
    expected = 0.5 * exact_interface_state(uL, uR) ** 2
    got = to_numpy(godunov_flux(xp.asarray(uL), xp.asarray(uR)))
    np.testing.assert_allclose(got, expected, rtol=1e-15, atol=1e-15)


@pytest.mark.parametrize("flux", [godunov_flux, rusanov_flux])
def test_monotone_flux(flux):
    # Monotone flux: nondecreasing in uL, nonincreasing in uR.
    rng = np.random.default_rng(seed=1)
    uL, uR = xp.asarray(rng.uniform(-2, 2, 500)), xp.asarray(rng.uniform(-2, 2, 500))
    h = 1e-6
    dFdL = to_numpy(flux(uL + h, uR) - flux(uL, uR)) / h
    dFdR = to_numpy(flux(uL, uR + h) - flux(uL, uR)) / h
    assert dFdL.min() >= -1e-8
    assert dFdR.max() <= 1e-8


def test_roe_flux_violates_entropy_at_sonic_point():
    # Transonic rarefaction uL = -1 < 0 < uR = 1: exact flux f(0) = 0, Roe gives f(+-1) = 1/2.
    uL, uR = xp.asarray([-1.0]), xp.asarray([1.0])
    assert float(to_numpy(godunov_flux(uL, uR))[0]) == 0.0
    assert float(to_numpy(roe_flux(uL, uR))[0]) == 0.5


# =============================================================================
# 3) Exact solutions
# =============================================================================
def test_transmissive_fill():
    g = Grid1D(0.0, 1.0, 5, n_ghost=2)
    u = g.zeros()
    u[g.interior] = xp.asarray([1.0, 2, 3, 4, 5])
    fill_transmissive(u, g)
    np.testing.assert_array_equal(to_numpy(u), [1, 1, 1, 2, 3, 4, 5, 5, 5])


@pytest.mark.parametrize("t", [0.0, 0.5 * T_B, T_B, 2.0 * T_B, 5.0 * T_B])
def test_sine_wave_exact_mass_and_symmetry(t):
    g = Grid1D(0.0, 1.0, 200)
    u = to_numpy(ex.sine_wave(g, t))[g.interior]
    assert abs(u.sum() * g.dx) < 1e-13  # zero mean is conserved
    np.testing.assert_allclose(u, -u[::-1], atol=1e-12)  # u(x) = -u(1 - x)
    assert np.abs(u).max() <= 1.0  # maximum principle


def test_sine_wave_exact_before_breaking_matches_characteristics():
    # Fine grid: cell averages ~ point values u0(xi) with x = xi + t u0(xi).
    t = 0.7 * T_B
    g = Grid1D(0.0, 1.0, 4000)
    xi = np.linspace(0.0, 1.0, 2001)
    x = np.mod(xi + t * (MEAN + np.sin(2 * np.pi * xi)), 1.0)
    u_char = MEAN + np.sin(2 * np.pi * xi)
    u_ex = to_numpy(ex.sine_wave(g, t, mean=MEAN))[g.interior]
    xc = to_numpy(g.x_centres[g.interior])
    order = np.argsort(xc)
    np.testing.assert_allclose(np.interp(x, xc[order], u_ex[order], period=1.0), u_char, atol=2e-5)


@pytest.mark.parametrize("uL, uR", [(1.0, 0.0), (0.0, -1.0), (0.0, 1.0), (-1.0, 1.0), (2.0, 1.0)])
def test_riemann_exact_mass_balance(uL, uR):
    # d/dt int u dx = f(uL) - f(uR) while the waves stay inside the domain.
    g = Grid1D(0.0, 1.0, 200)
    u = to_numpy(ex.riemann(g, uL, uR, X0, T_RIEMANN))[g.interior]
    expected = X0 * uL + (1 - X0) * uR + T_RIEMANN * 0.5 * (uL**2 - uR**2)
    assert u.sum() * g.dx == pytest.approx(expected, rel=1e-13, abs=1e-13)


# =============================================================================
# 4) Convergence before breaking (1D-2 validation)
# =============================================================================
NS = [100, 200, 400]


# Thresholds: measured L1 at N = 400 plus about 25 % margin.
@pytest.mark.parametrize(
    "flux, scheme, limiter, min_order, max_l1_at_400",
    [
        ("godunov", "upwind", "vanleer", 0.9, 3.5e-3),
        ("rusanov", "upwind", "vanleer", 0.9, 3.5e-3),
        ("godunov", "muscl", "minmod", 1.8, 7.0e-5),
        ("godunov", "muscl", "vanleer", 1.9, 2.8e-5),
        ("rusanov", "muscl", "vanleer", 1.9, 2.8e-5),
    ],
)
def test_convergence_before_breaking(flux, scheme, limiter, min_order, max_l1_at_400):
    t = 0.5 * T_B
    errs = []
    for n in NS:
        g, u = run_sine(n, t, flux, scheme, limiter)
        errs.append(l1_error(u, ex.sine_wave(g, t, mean=MEAN), g))
    assert errs[-1] < max_l1_at_400
    assert observed_order(NS, errs).min() > min_order


# =============================================================================
# 5) After breaking
# =============================================================================
# Thresholds: measured L1 at N = 200 plus about 25 % margin. No order check:
# the shock error is O(dx) with a constant that depends on the sub-cell shock
# position, so observed orders scatter strongly for second-order schemes.
@pytest.mark.parametrize(
    "flux, scheme, limiter, max_l1_at_200",
    [
        ("godunov", "upwind", "vanleer", 8.0e-3),
        ("rusanov", "upwind", "vanleer", 1.1e-2),
        ("godunov", "muscl", "minmod", 8.0e-4),
        ("godunov", "muscl", "vanleer", 4.5e-4),
        ("rusanov", "muscl", "vanleer", 1.6e-3),
    ],
)
def test_error_after_breaking(flux, scheme, limiter, max_l1_at_200):
    t = 2.0 * T_B
    g, u = run_sine(200, t, flux, scheme, limiter)
    assert l1_error(u, ex.sine_wave(g, t, mean=MEAN), g) < max_l1_at_200


@pytest.mark.parametrize("flux", list(FLUXES))
@pytest.mark.parametrize("scheme", ["upwind", "muscl"])
def test_periodic_mass_conserved_through_shock(flux, scheme):
    g, u = run_sine(128, 3.0 * T_B, flux, scheme)
    assert float(to_numpy(xp.sum(u[g.interior]))) * g.dx == pytest.approx(MEAN, rel=1e-13)


@pytest.mark.parametrize("limiter", ["minmod", "vanleer", "superbee"])
def test_tvd_and_maximum_principle(limiter):
    g = Grid1D(0.0, 1.0, 128)
    u = ex.sine_wave(g, 0.0, mean=MEAN)

    # Total variation on the periodic domain
    def tv(v):
        w = to_numpy(v[g.interior])
        return np.abs(np.diff(np.append(w, w[0]))).sum()

    tv0, umin0, umax0 = tv(u), float(to_numpy(u).min()), float(to_numpy(u).max())
    for _ in range(6):  # through breaking, check every 0.5 t_b
        u, _ = solve_burgers(u, g, 0.5 * T_B, 0.5, "godunov", "muscl", limiter)
        inner = to_numpy(u[g.interior])
        assert tv(u) <= tv0 + 1e-12
        assert inner.min() >= umin0 - 1e-12 and inner.max() <= umax0 + 1e-12
        tv0 = tv(u)


# =============================================================================
# 6) Riemann problems
# =============================================================================
@pytest.mark.parametrize(
    "uL, uR, flux, scheme, max_l1_at_200",
    [
        (1.0, 0.0, "godunov", "upwind", 4.2e-3),
        (1.0, 0.0, "rusanov", "upwind", 5.4e-3),
        (1.0, 0.0, "godunov", "muscl", 1.9e-3),
        (0.0, 1.0, "godunov", "upwind", 1.3e-2),
        (0.0, 1.0, "godunov", "muscl", 1.5e-3),
        (-1.0, 1.0, "godunov", "upwind", 2.6e-2),
        (-1.0, 1.0, "rusanov", "upwind", 2.4e-2),
        (-1.0, 1.0, "godunov", "muscl", 1.9e-3),
        (2.0, 1.0, "godunov", "upwind", 1.3e-2),
        (2.0, 1.0, "godunov", "muscl", 3.7e-3),
    ],
)
def test_riemann_l1(uL, uR, flux, scheme, max_l1_at_200):
    g, u = run_riemann(200, uL, uR, flux, scheme)
    assert l1_error(u, ex.riemann(g, uL, uR, X0, T_RIEMANN), g) < max_l1_at_200


@pytest.mark.parametrize("flux", ["godunov", "rusanov"])
def test_shock_converges_first_order(flux):
    # A nonlinear shock is self-steepening: L1 order ~1 (linear advection of a jump: ~1/2).
    errs = []
    for n in NS:
        g, u = run_riemann(n, 1.0, 0.0, flux)
        errs.append(l1_error(u, ex.riemann(g, 1.0, 0.0, X0, T_RIEMANN), g))
    assert observed_order(NS, errs).min() > 0.9


@pytest.mark.parametrize("uL, uR", [(1.0, 0.0), (0.0, -1.0), (2.0, 1.0), (1.5, -0.5)])
def test_shock_speed_rankine_hugoniot(uL, uR):
    g, u = run_riemann(400, uL, uR, "godunov", "muscl")
    x_exact = X0 + ex.riemann_shock_speed(uL, uR) * T_RIEMANN
    assert abs(shock_position(g, u, uL, uR) - x_exact) < g.dx


def test_godunov_captures_stationary_shock_exactly():
    g, u = run_riemann(100, 1.0, -1.0, "godunov", "upwind")
    assert l1_error(u, ex.riemann(g, 1.0, -1.0, X0, T_RIEMANN), g) < 1e-13
    g, u = run_riemann(100, 1.0, -1.0, "rusanov", "upwind")
    assert l1_error(u, ex.riemann(g, 1.0, -1.0, X0, T_RIEMANN), g) > 1e-3


def test_roe_keeps_entropy_violating_expansion_shock():
    # Transonic rarefaction -1 | 1: Roe never opens the fan, error does not decrease.
    for n in NS:
        g, u = run_riemann(n, -1.0, 1.0, "roe", "upwind")
        assert l1_error(u, ex.riemann(g, -1.0, 1.0, X0, T_RIEMANN), g) > 0.25
        np.testing.assert_allclose(to_numpy(u), to_numpy(ex.riemann(g, -1.0, 1.0, X0, 0.0)), atol=1e-14)


@pytest.mark.parametrize("uL, uR", [(1.0, 0.0), (2.0, 1.0)])
def test_nonconservative_form_gives_wrong_shock_speed(uL, uR):
    x_exact = X0 + ex.riemann_shock_speed(uL, uR) * T_RIEMANN
    g, u_cons = run_riemann(400, uL, uR, integrator="euler")
    g, u_nonc = run_riemann(400, uL, uR, integrator="euler", conservative=False)
    assert abs(shock_position(g, u_cons, uL, uR) - x_exact) < g.dx
    # Grid-independent position error (1|0: shock stuck, 0.15; 2|1: speed ~1.41 instead of 1.5, ~0.028)
    assert abs(shock_position(g, u_nonc, uL, uR) - x_exact) > 0.02


def test_zero_state_takes_no_steps():
    g = Grid1D(0.0, 1.0, 10)
    u, n_steps = solve_burgers(g.zeros(), g, 1.0, bc=fill_periodic)
    assert n_steps == 0
    np.testing.assert_array_equal(to_numpy(u), 0.0)
