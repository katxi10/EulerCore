"""Tests and validation of the 1D staggered projection (step 1D-4).

References: the projection of any u* is uniform (1D incompressibility) with a
value fixed by the boundary conditions; the pressure-driven pipe has
U(t) = U0 - (p_out - p_in) t / (rho L) and a linear pressure.
"""

import numpy as np
import pytest

from eulercore.backend import to_numpy, xp
from eulercore.grid import Grid1D
from eulercore.poisson import apply_laplacian
from eulercore.projection import (
    PERIODIC,
    convection,
    divergence,
    face_weights,
    gradient,
    max_divergence,
    pressure,
    pressure_bc,
    project,
    solve_incompressible_1d,
    velocity,
)


# =============================================================================
# 1) Setup and helpers
# =============================================================================
N = 32
DT = 0.1
RHO = 1.3

BCS = {
    "periodic": PERIODIC,
    "pressure-pressure": (pressure(0.0), pressure(0.0)),
    "pressure-pressure-dp": (pressure(2.0), pressure(1.0)),
    "velocity-pressure": (velocity(1.3), pressure(0.5)),
    "pressure-velocity": (pressure(0.5), velocity(-0.4)),
    "velocity-velocity": (velocity(0.7), velocity(0.7)),
}


# Standard test grid with one ghost layer
def grid():
    return Grid1D(0.0, 1.0, N, n_ghost=1)


# Smooth face field plus noise: a non-solenoidal u* to project
def random_u_star(g, seed=0):
    xf = to_numpy(g.x_faces[g.interior_faces])
    rng = np.random.default_rng(seed)
    return xp.asarray(1.0 + 0.5 * np.sin(2 * np.pi * xf) + 0.2 * rng.normal(size=xf.size))


# Value of the projected (uniform) field, derived in docs/notes/1d4_projection.md.
def expected_uniform_value(g, u_star, bc):
    us = to_numpy(u_star)
    left, right = bc
    if left.kind == "periodic":
        return us[:-1].mean()
    if left.kind == "velocity":
        return left.value
    if right.kind == "velocity":
        return right.value
    # pressure | pressure: trapezoidal mean of u* minus dt * dp / (rho L)
    w = to_numpy(face_weights(g, bc))
    return (w * us).sum() / g.length - DT * (right.value - left.value) / (RHO * g.length)


# =============================================================================
# 2) Operators
# =============================================================================
@pytest.mark.parametrize("name", list(BCS))
def test_divergence_of_gradient_is_laplacian(name):
    # The discrete identity behind machine-precision divergence-free projections.
    g = grid()
    bc_p = pressure_bc(BCS[name])
    q = xp.asarray(np.random.default_rng(1).normal(size=g.n_total))
    dg = to_numpy(divergence(gradient(q.copy(), g, bc_p), g))[g.interior]
    lap = to_numpy(apply_laplacian(q.copy(), g, bc_p))
    np.testing.assert_allclose(dg, lap, rtol=0, atol=1e-12 * np.abs(lap).max())


def test_divergence_of_uniform_field_is_zero():
    g = grid()
    assert max_divergence(xp.full(N + 1, 2.5), g) == 0.0


@pytest.mark.parametrize("name", list(BCS))
def test_convection_vanishes_for_uniform_field(name):
    g = grid()
    np.testing.assert_allclose(to_numpy(convection(xp.full(N + 1, 1.7), g, BCS[name])), 0.0, atol=1e-12)


def test_periodic_convection_conserves_momentum():
    # sum_faces d(u^2/2)/dx dx telescopes to zero on a periodic domain.
    g = grid()
    u = random_u_star(g)
    u[-1] = u[0]
    total = float(to_numpy(xp.sum(face_weights(g, PERIODIC) * convection(u, g, PERIODIC))))
    assert abs(total) < 1e-12


# =============================================================================
# 3) Projection (1D-4 validation)
# =============================================================================
@pytest.mark.parametrize("method", ["direct", "cg", "sor"])
@pytest.mark.parametrize("name", list(BCS))
def test_projection_is_uniform_and_divergence_free(name, method):
    g = grid()
    u_star = random_u_star(g)
    u, _ = project(u_star, g, DT, BCS[name], RHO, method, tol=1e-13)
    un = to_numpy(u)
    scale = np.abs(un).max()
    assert un.max() - un.min() < 1e-12 * scale
    assert max_divergence(u, g) < 1e-11 * scale / g.dx
    assert un.mean() == pytest.approx(expected_uniform_value(g, u_star, BCS[name]), rel=1e-12)


@pytest.mark.parametrize("name", ["periodic", "pressure-pressure"])
def test_projection_is_orthogonal_and_idempotent(name):
    # Homogeneous bc: P is the weighted-L2 orthogonal projection onto constants.
    g = grid()
    bc = BCS[name]
    u_star = random_u_star(g)
    u_star[-1] = u_star[0] if name == "periodic" else u_star[-1]
    u, _ = project(u_star, g, DT, bc, RHO)
    w = face_weights(g, bc)
    inner = float(to_numpy(xp.sum(w * (u_star - u) * u)))
    assert abs(inner) < 1e-13
    u2, p2 = project(u, g, DT, bc, RHO)
    np.testing.assert_allclose(to_numpy(u2), to_numpy(u), rtol=1e-14)
    assert np.abs(to_numpy(p2)).max() < 1e-12


def test_prescribed_velocities_must_balance():
    g = grid()
    with pytest.raises(ValueError, match="no divergence-free field"):
        project(random_u_star(g), g, DT, (velocity(1.0), velocity(2.0)), RHO)


def test_initial_pressure_impulse_scales_with_one_over_dt():
    # Removing divergence instantly needs a pressure ~ rho / dt (incompressible limit).
    g = grid()
    u_star = random_u_star(g)
    bc = (pressure(0.0), pressure(0.0))
    p1 = np.abs(to_numpy(project(u_star, g, 1e-2, bc, RHO)[1])).max()
    p2 = np.abs(to_numpy(project(u_star, g, 1e-3, bc, RHO)[1])).max()
    assert p2 / p1 == pytest.approx(10.0, rel=1e-10)


def test_input_shape_is_checked():
    g = grid()
    with pytest.raises(ValueError):
        project(xp.zeros(N), g, DT, PERIODIC)


# =============================================================================
# 4) Pressure-driven pipe (1D-4 validation)
# =============================================================================
# Absolute pressures ~1e5 with dp = 325: the solver tolerance acts on the pressure
# level, the acceleration only sees the 300x smaller difference, so ~2.5 digits
# are lost (use gauge pressure p - p_ref in practice).
@pytest.mark.parametrize(
    "p_in, p_out, rho, rtol",
    [(3.0, 1.0, 2.0, 1e-12), (0.0, 0.5, 1.0, 1e-12), (101325.0, 101000.0, 1.2, 1e-10)],
)
@pytest.mark.parametrize("method", ["direct", "cg"])
def test_pipe_linear_acceleration(p_in, p_out, rho, rtol, method):
    g = Grid1D(0.0, 2.0, N, n_ghost=1)
    bc = (pressure(p_in), pressure(p_out))
    u0 = xp.full(N + 1, 0.5)
    t_end, n_steps = 1.0, 20
    u, p, hist = solve_incompressible_1d(u0, g, t_end, n_steps, bc, rho, method, tol=1e-13)
    t = np.array(hist["t"])
    exact = 0.5 - (p_out - p_in) * t / (rho * g.length)
    np.testing.assert_allclose(hist["U"], exact, rtol=rtol, atol=rtol * np.abs(exact).max())
    # pressure is linear between the boundary values
    x = to_numpy(g.x_centres)[g.interior]
    p_lin = p_in + (p_out - p_in) * x / g.length
    np.testing.assert_allclose(to_numpy(p)[g.interior], p_lin, rtol=rtol, atol=1e-10)


def test_pipe_with_nonuniform_initial_field():
    # The initial projection keeps the trapezoidal mean; afterwards linear growth.
    g = grid()
    bc = (pressure(1.0), pressure(0.0))
    u0 = random_u_star(g)
    w = to_numpy(face_weights(g, bc))
    U0 = (w * to_numpy(u0)).sum() / g.length
    _, _, hist = solve_incompressible_1d(u0, g, 0.5, 10, bc, RHO)
    exact = U0 + 1.0 * np.array(hist["t"]) / (RHO * g.length)
    np.testing.assert_allclose(hist["U"], exact, rtol=1e-12)


def test_velocity_inlet_pressure_outlet_is_steady():
    # Prescribed inflow fixes U; the pressure is then uniform and equal to p_out.
    g = grid()
    bc = (velocity(1.5), pressure(0.3))
    u, p, hist = solve_incompressible_1d(random_u_star(g), g, 1.0, 10, bc, RHO)
    np.testing.assert_allclose(hist["U"], 1.5, rtol=1e-13)
    np.testing.assert_allclose(to_numpy(p)[g.interior], 0.3, atol=1e-12)
