"""Tests and validation of the 1D Poisson solver (step 1D-3).

Reference: manufactured solution p = sin(pi x) + x/2 + 1/5 on [0, 1],
f = p'' = -pi^2 sin(pi x) given as exact cell averages.
"""

import numpy as np
import pytest

from eulercore.analysis import observed_order
from eulercore.backend import to_numpy, xp
from eulercore.grid import Grid1D
from eulercore.initial_conditions import cell_average
from eulercore.poisson import (
    PERIODIC,
    PoissonBC,
    apply_laplacian,
    assemble_laplacian,
    dirichlet,
    fill_ghosts,
    neumann,
    solve_poisson,
)


# =============================================================================
# 1) Setup and helpers
# =============================================================================
def p_exact(x):
    return np.sin(np.pi * x) + 0.5 * x + 0.2


# Exact dp/dx (for the Neumann boundary values)
def dp_exact(x):
    return np.pi * np.cos(np.pi * x) + 0.5


# Right-hand side f = d^2p/dx^2
def f_exact(x):
    return -np.pi**2 * np.sin(np.pi * x)


BCS = {
    "dirichlet-dirichlet": (dirichlet(p_exact(0.0)), dirichlet(p_exact(1.0))),
    "neumann-dirichlet": (neumann(dp_exact(0.0)), dirichlet(p_exact(1.0))),
    "dirichlet-neumann": (dirichlet(p_exact(0.0)), neumann(dp_exact(1.0))),
    "neumann-neumann": (neumann(dp_exact(0.0)), neumann(dp_exact(1.0))),
}
ALL_KINDS = list(BCS.values()) + [PERIODIC]
NONSINGULAR = ["dirichlet-dirichlet", "neumann-dirichlet", "dirichlet-neumann"]


# Same boundary kinds with value 0
def homogeneous(bc):
    return tuple(PoissonBC(s.kind, 0.0) for s in bc)


# Interior cells as a NumPy array
def interior_np(g, a):
    return to_numpy(a)[g.interior]


# L1 and max error against the exact solution (up to a constant if singular)
def errors(g, p, singular):
    x = interior_np(g, g.x_centres)
    e = interior_np(g, p) - p_exact(x)
    if singular:
        e -= e.mean()
    return np.abs(e).sum() * g.dx, np.abs(e).max()


# =============================================================================
# 2) Ghost cells and operator
# =============================================================================
@pytest.mark.parametrize("ng", [1, 2, 3])
@pytest.mark.parametrize(
    "bc", [(dirichlet(0.3), dirichlet(2.3)), (neumann(2.0), dirichlet(2.3)), (dirichlet(0.3), neumann(2.0))]
)
def test_ghosts_exact_for_linear_function(ng, bc):
    # p = 0.3 + 2x satisfies all three bc sets; reflections must reproduce it in every ghost layer.
    g = Grid1D(0.0, 1.0, 8, n_ghost=ng)
    p = g.zeros()
    p[g.interior] = 0.3 + 2.0 * g.x_centres[g.interior]
    fill_ghosts(p, g, bc)
    np.testing.assert_allclose(to_numpy(p), to_numpy(0.3 + 2.0 * g.x_centres), atol=1e-14)


@pytest.mark.parametrize("ng", [1, 2])
@pytest.mark.parametrize("bc", ALL_KINDS)
def test_matrix_equals_matrix_free_operator(ng, bc):
    g = Grid1D(0.0, 1.0, 9, n_ghost=ng)
    A = assemble_laplacian(g, homogeneous(bc))
    v = np.random.default_rng(0).normal(size=g.n_total)
    w = to_numpy(apply_laplacian(xp.asarray(v), g, homogeneous(bc)))
    np.testing.assert_allclose(A @ v[g.interior], w, rtol=0, atol=1e-11)


@pytest.mark.parametrize("bc", ALL_KINDS)
def test_matrix_symmetric_and_definite(bc):
    g = Grid1D(0.0, 1.0, 12, n_ghost=1)
    A = assemble_laplacian(g, homogeneous(bc)).toarray()
    np.testing.assert_array_equal(A, A.T)
    eig = np.linalg.eigvalsh(A)
    if any(s.kind == "dirichlet" for s in bc):
        assert eig.max() < 0.0  # negative definite
    else:
        assert abs(eig.max()) < 1e-10 * abs(eig.min())  # one zero eigenvalue: constants
        assert eig[-2] < 0.0
        np.testing.assert_allclose(A @ np.ones(g.n), 0.0, atol=1e-10)


@pytest.mark.parametrize("bc", [BCS["neumann-neumann"], (neumann(-1.0), neumann(3.0))])
def test_discrete_gauss_theorem(bc):
    # sum_i (L p)_i dx = dp/dx(right) - dp/dx(left) for every p: telescoping gradient fluxes.
    g = Grid1D(0.0, 1.0, 20, n_ghost=1)
    p = xp.asarray(np.random.default_rng(1).normal(size=g.n_total))
    total = float(to_numpy(xp.sum(apply_laplacian(p, g, bc)))) * g.dx
    assert total == pytest.approx(bc[1].value - bc[0].value, abs=1e-12)


def test_dirichlet_boundary_truncation_error_is_order_one():
    # p = x^2, p'' = 2. Interior cells exact; Dirichlet boundary cell gives 1.5 for every dx,
    # yet the global error is O(dx^2) (see test_manufactured_solution_second_order).
    for n in (10, 100, 1000):
        g = Grid1D(0.0, 1.0, n, n_ghost=1)
        p = g.x_centres**2
        Lp = to_numpy(apply_laplacian(p, g, (dirichlet(0.0), dirichlet(1.0))))
        np.testing.assert_allclose(Lp[1:-1], 2.0, rtol=1e-8)
        assert Lp[0] == pytest.approx(1.5, rel=1e-8)


# =============================================================================
# 3) Discretisation error (1D-3 validation)
# =============================================================================
NS = [16, 32, 64, 128, 256]


# Thresholds: measured L1 at N = 64 plus about 25 % margin.
@pytest.mark.parametrize(
    "name, max_l1_at_64",
    [
        ("dirichlet-dirichlet", 8.0e-5),
        ("neumann-dirichlet", 8.0e-5),
        ("dirichlet-neumann", 8.0e-5),
        ("neumann-neumann", 3.4e-5),
    ],
)
def test_manufactured_solution_second_order(name, max_l1_at_64):
    bc = BCS[name]
    l1, linf = [], []
    for n in NS:
        g = Grid1D(0.0, 1.0, n, n_ghost=1)
        res = solve_poisson(cell_average(f_exact, g), g, bc)
        e1, einf = errors(g, res.p, name == "neumann-neumann")
        l1.append(e1)
        linf.append(einf)
    assert l1[NS.index(64)] < max_l1_at_64
    assert observed_order(NS, l1).min() > 1.95
    assert observed_order(NS, linf)[-1] > 1.95


def test_periodic_manufactured_solution():
    l1 = []
    for n in NS:
        g = Grid1D(0.0, 1.0, n, n_ghost=1)
        res = solve_poisson(cell_average(lambda x: -4 * np.pi**2 * np.cos(2 * np.pi * x), g), g, PERIODIC)
        x = interior_np(g, g.x_centres)
        e = interior_np(g, res.p) - (np.cos(2 * np.pi * x) - np.cos(2 * np.pi * x).mean())
        l1.append(np.abs(e).sum() * g.dx)
    assert observed_order(NS, l1).min() > 1.95


def test_returned_ghosts_satisfy_bc():
    g = Grid1D(0.0, 1.0, 32, n_ghost=1)
    bc = BCS["neumann-dirichlet"]
    p = to_numpy(solve_poisson(cell_average(f_exact, g), g, bc).p)
    assert (p[1] - p[0]) / g.dx == pytest.approx(dp_exact(0.0), rel=1e-12)
    assert 0.5 * (p[-1] + p[-2]) == pytest.approx(p_exact(1.0), rel=1e-12)


# =============================================================================
# 4) Solvers
# =============================================================================
@pytest.mark.parametrize("name", list(BCS))
@pytest.mark.parametrize("method", ["jacobi", "gs", "sor", "cg"])
def test_iterative_solvers_match_direct(name, method):
    g = Grid1D(0.0, 1.0, 32, n_ghost=1)
    f = cell_average(f_exact, g)
    ref = interior_np(g, solve_poisson(f, g, BCS[name]).p)
    omega = 0.8 if (method == "jacobi" and name == "neumann-neumann") else None
    res = solve_poisson(f, g, BCS[name], method, tol=1e-12, omega=omega)
    assert res.converged
    np.testing.assert_allclose(interior_np(g, res.p), ref, atol=1e-9 * np.abs(ref).max())


@pytest.mark.parametrize("method", ["direct", "jacobi", "gs", "sor", "cg"])
def test_zero_rhs_gives_linear_profile(method):
    # f = 0 with Dirichlet values 1 and 3: the lifting alone must produce p = 1 + 2x.
    g = Grid1D(0.0, 1.0, 16, n_ghost=1)
    res = solve_poisson(g.zeros(), g, (dirichlet(1.0), dirichlet(3.0)), method, tol=1e-13)
    np.testing.assert_allclose(interior_np(g, res.p), 1.0 + 2.0 * interior_np(g, g.x_centres), atol=1e-10)


# Number of iterations of `method` to reach tol = 1e-8 on N = n cells
def iterations(method, n, bc=None, **kw):
    g = Grid1D(0.0, 1.0, n, n_ghost=1)
    bc = bc or BCS["dirichlet-dirichlet"]
    res = solve_poisson(cell_average(f_exact, g), g, bc, method, tol=1e-8, **kw)
    assert res.converged
    return res.iterations


def test_iteration_count_scaling():
    it = {m: (iterations(m, 16), iterations(m, 32)) for m in ["jacobi", "gs", "sor", "cg"]}
    # Jacobi and GS: ~N^2 (spectral radius 1 - O(dx^2)); GS needs about half of Jacobi.
    assert 3.3 < it["jacobi"][1] / it["jacobi"][0] < 4.5
    assert 3.3 < it["gs"][1] / it["gs"][0] < 4.5
    assert 0.45 < it["gs"][1] / it["jacobi"][1] < 0.55
    # SOR with optimal omega and CG: ~N
    assert 1.6 < it["sor"][1] / it["sor"][0] < 2.4
    assert it["cg"][1] <= 32


def test_cg_needs_at_most_n_iterations():
    # Exact arithmetic: CG terminates after (number of distinct eigenvalues) steps.
    rng = np.random.default_rng(2)
    for n in (16, 32):
        g = Grid1D(0.0, 1.0, n, n_ghost=1)
        rhs = g.zeros()
        rhs[g.interior] = xp.asarray(rng.normal(size=n))
        res = solve_poisson(rhs, g, (dirichlet(0.0), dirichlet(0.0)), "cg", tol=1e-12)
        assert res.converged and res.iterations <= n


def test_cg_one_iteration_for_eigenvector():
    # cos(2 pi x) is an eigenvector of the periodic discrete Laplacian.
    g = Grid1D(0.0, 1.0, 64, n_ghost=1)
    rhs = cell_average(lambda x: np.cos(2 * np.pi * x), g)
    assert solve_poisson(rhs, g, PERIODIC, "cg", tol=1e-12).iterations == 1


def test_plain_jacobi_fails_for_pure_neumann():
    # Checkerboard v_i = (-1)^i: L v = 2 D v, i.e. eigenvalue -1 of the Jacobi
    # iteration matrix, also in the Neumann boundary cells. Damping removes it.
    g = Grid1D(0.0, 1.0, 32, n_ghost=1)
    f = cell_average(f_exact, g)
    bc = BCS["neumann-neumann"]
    assert not solve_poisson(f, g, bc, "jacobi", tol=1e-8, maxiter=20000).converged
    assert solve_poisson(f, g, bc, "jacobi", tol=1e-8, omega=0.8, maxiter=20000).converged


@pytest.mark.parametrize("n, converges", [(32, False), (33, True)])
def test_plain_jacobi_periodic_depends_on_parity(n, converges):
    # Periodic: the checkerboard exists only for even n and must be present in the rhs.
    g = Grid1D(0.0, 1.0, n, n_ghost=1)
    v = np.random.default_rng(3).normal(size=n)
    rhs = g.zeros()
    rhs[g.interior] = xp.asarray(v - v.mean())
    res = solve_poisson(rhs, g, PERIODIC, "jacobi", tol=1e-8, maxiter=20000)
    assert res.converged == converges


# =============================================================================
# 5) Singular problems
# =============================================================================
@pytest.mark.parametrize("method", ["direct", "gs", "cg"])
def test_singular_solution_has_zero_mean(method):
    g = Grid1D(0.0, 1.0, 32, n_ghost=1)
    res = solve_poisson(cell_average(f_exact, g), g, BCS["neumann-neumann"], method, tol=1e-12)
    assert abs(float(np.mean(interior_np(g, res.p)))) < 1e-13


def test_incompatible_rhs_raises_or_is_projected():
    # Point values instead of cell averages: sum(f) dx misses g_R - g_L by O(dx^2).
    g = Grid1D(0.0, 1.0, 32, n_ghost=1)
    f_point = xp.asarray(f_exact(to_numpy(g.x_centres)))
    bc = BCS["neumann-neumann"]
    with pytest.raises(ValueError, match="incompatible"):
        solve_poisson(f_point, g, bc)
    res = solve_poisson(f_point, g, bc, enforce_compatibility=True)
    assert errors(g, res.p, True)[1] < 1e-2


def test_input_checks():
    g = Grid1D(0.0, 1.0, 8, n_ghost=1)
    with pytest.raises(ValueError):
        solve_poisson(g.zeros(), g, PERIODIC, method="multigrid")
    with pytest.raises(ValueError):
        solve_poisson(g.zeros(), g, (PoissonBC("periodic"), dirichlet(0.0)))
    with pytest.raises(ValueError):
        PoissonBC("robin")
