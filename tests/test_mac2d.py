"""Tests and validation of the 2D MAC grid and its operators (step 2D-1).

References: exactness on linear/quadratic fields, second order on smooth
fields (ghosts set from the exact function), D G = L = Kronecker-sum matrix.
"""

import numpy as np
import pytest
import scipy.sparse as sp

from eulercore.analysis import observed_order
from eulercore.backend import to_numpy, xp
from eulercore.grid import Grid2D
from eulercore.mac2d import (
    assemble_laplacian,
    divergence,
    fill_ghosts_p,
    fill_periodic_uv,
    gradient,
    laplacian,
)
from eulercore.poisson import PERIODIC, dirichlet, neumann


# =============================================================================
# 1) Setup and helpers
# =============================================================================
BCS = {
    "periodic": (PERIODIC, PERIODIC),
    "neumann": ((neumann(), neumann()), (neumann(), neumann())),
    "dirichlet": ((dirichlet(), dirichlet()), (dirichlet(), dirichlet())),
    "channel": ((dirichlet(), neumann()), PERIODIC),  # x: inlet/outlet, y: periodic
}


# Small non-square test grid
def grid(nx=12, ny=9, ng=2):
    return Grid2D(0.0, 1.0, nx, 0.0, 0.7, ny, n_ghost=ng)


# Evaluate func at the (X, Y) positions of a grid location (cells, u-faces or v-faces)
def at(coords, func):
    X, Y = coords
    return xp.asarray(func(to_numpy(X), to_numpy(Y)))


# =============================================================================
# 2) Grid
# =============================================================================
def test_grid2d_shapes_and_locations():
    g = grid()
    assert g.p_shape == (16, 13) and g.u_shape == (17, 13) and g.v_shape == (16, 14)
    for coords, shape in [(g.p_coords(), g.p_shape), (g.u_coords(), g.u_shape), (g.v_coords(), g.v_shape)]:
        assert coords[0].shape == shape
    Xu, Yu = (to_numpy(c) for c in g.u_coords())
    Xp, Yp = (to_numpy(c) for c in g.p_coords())
    # u[i, j] is the left face of cell (i, j), v[i, j] its bottom face
    np.testing.assert_allclose(Xu[:-1, :], Xp - 0.5 * g.dx, atol=1e-14)
    np.testing.assert_allclose(Yu[:-1, :], Yp, atol=1e-14)
    Xv, Yv = (to_numpy(c) for c in g.v_coords())
    np.testing.assert_allclose(Yv[:, :-1], Yp - 0.5 * g.dy, atol=1e-14)
    # boundary faces are part of the interior slices
    xu = to_numpy(g.u_coords()[0])[g.u_interior]
    assert xu[0, 0] == 0.0 and xu[-1, 0] == 1.0
    yv = to_numpy(g.v_coords()[1])[g.v_interior]
    assert yv[0, 0] == 0.0 and yv[0, -1] == pytest.approx(0.7, abs=1e-15)


# =============================================================================
# 3) Exactness
# =============================================================================
def test_gradient_exact_for_linear_field():
    g = grid()
    p = at(g.p_coords(), lambda x, y: 1.0 + 2.0 * x - 3.0 * y)
    gx, gy = gradient(p, g)
    np.testing.assert_allclose(to_numpy(gx)[g.u_interior], 2.0, rtol=1e-12)
    np.testing.assert_allclose(to_numpy(gy)[g.v_interior], -3.0, rtol=1e-12)


def test_divergence_exact_for_linear_field():
    g = grid()
    u = at(g.u_coords(), lambda x, y: 1.0 + 2.0 * x + 5.0 * y)
    v = at(g.v_coords(), lambda x, y: -1.0 + 4.0 * x - 3.0 * y)
    np.testing.assert_allclose(to_numpy(divergence(u, v, g))[g.p_interior], -1.0, rtol=1e-12)


def test_laplacian_exact_for_quadratic_field():
    g = grid()
    p = at(g.p_coords(), lambda x, y: x**2 + 3.0 * x * y - 2.0 * y**2)
    np.testing.assert_allclose(to_numpy(laplacian(p, g))[g.p_interior], -2.0, rtol=1e-10)


def test_divergence_telescopes_to_boundary_flux():
    # Discrete Gauss: sum(div) dx dy = net outflow through the four boundaries.
    g = grid()
    rng = np.random.default_rng(0)
    u = xp.asarray(rng.normal(size=g.u_shape))
    v = xp.asarray(rng.normal(size=g.v_shape))
    total = float(to_numpy(xp.sum(divergence(u, v, g)))) * g.dx * g.dy
    un, vn = to_numpy(u)[g.u_interior], to_numpy(v)[g.v_interior]
    flux = (un[-1, :] - un[0, :]).sum() * g.dy + (vn[:, -1] - vn[:, 0]).sum() * g.dx
    assert total == pytest.approx(flux, abs=1e-12)


# =============================================================================
# 4) Second order (2D-1 validation)
# =============================================================================
NS = [16, 32, 64, 128]
K = 2.0 * np.pi


# Smooth periodic test field
def p_smooth(x, y):
    return np.sin(K * x) * np.cos(K * y) + 0.3 * np.cos(K * x + 0.5)


# Max errors of gradient, divergence and Laplacian on an n x n grid
def max_errors(n):
    g = Grid2D(0.0, 1.0, n, 0.0, 1.0, n, n_ghost=1)
    p = at(g.p_coords(), p_smooth)
    gx, gy = gradient(p, g)
    gx_ex = at(g.u_coords(), lambda x, y: K * np.cos(K * x) * np.cos(K * y) - 0.3 * K * np.sin(K * x + 0.5))
    gy_ex = at(g.v_coords(), lambda x, y: -K * np.sin(K * x) * np.sin(K * y))
    e_grad = max(
        np.abs(to_numpy(gx - gx_ex)[g.u_interior]).max(),
        np.abs(to_numpy(gy - gy_ex)[g.v_interior]).max(),
    )
    # divergence of the exact gradient field (point values on the faces)
    div = divergence(gx_ex, gy_ex, g)
    lap_ex = at(g.p_coords(), lambda x, y: -2 * K**2 * np.sin(K * x) * np.cos(K * y) - 0.3 * K**2 * np.cos(K * x + 0.5))
    e_div = np.abs(to_numpy(div - lap_ex)[g.p_interior]).max()
    e_lap = np.abs(to_numpy(laplacian(p, g) - lap_ex)[g.p_interior]).max()
    return e_grad, e_div, e_lap


def test_operators_second_order():
    errs = np.array([max_errors(n) for n in NS])  # rows: N, columns: grad, div, lap
    for k, name in enumerate(["gradient", "divergence", "laplacian"]):
        order = observed_order(NS, errs[:, k])
        assert order.min() > 1.95, (name, order)


# =============================================================================
# 5) D G = L = matrix (2D-1 validation)
# =============================================================================
@pytest.mark.parametrize("name", list(BCS))
@pytest.mark.parametrize("ng", [1, 2])
def test_div_grad_equals_laplacian_equals_matrix(name, ng):
    g = grid(ng=ng)
    bc = BCS[name]
    p = xp.asarray(np.random.default_rng(1).normal(size=g.p_shape))
    gx, gy = gradient(p, g, bc)
    dg = to_numpy(divergence(gx, gy, g))[g.p_interior]
    lap = to_numpy(laplacian(p, g, bc))[g.p_interior]
    mat = (assemble_laplacian(g, bc) @ to_numpy(p)[g.p_interior].ravel()).reshape(g.nx, g.ny)
    scale = np.abs(lap).max()
    np.testing.assert_allclose(dg, lap, rtol=0, atol=1e-13 * scale)
    np.testing.assert_allclose(mat, lap, rtol=0, atol=1e-13 * scale)


def test_gradient_is_minus_adjoint_of_divergence():
    # <G p, w>_faces = -<p, D w>_cells on a periodic domain (summation by parts).
    g = grid(nx=10, ny=8, ng=1)
    rng = np.random.default_rng(2)
    p = xp.asarray(rng.normal(size=g.p_shape))
    u = xp.asarray(rng.normal(size=g.u_shape))
    v = xp.asarray(rng.normal(size=g.v_shape))
    fill_periodic_uv(u, v, g)
    gx, gy = gradient(p, g, BCS["periodic"])
    ng = g.n_ghost
    # independent periodic faces: drop the duplicate last face
    lhs = (to_numpy(gx * u)[ng : ng + g.nx, ng : ng + g.ny].sum() + to_numpy(gy * v)[ng : ng + g.nx, ng : ng + g.ny].sum())
    rhs = -(to_numpy(p) * to_numpy(divergence(u, v, g)))[g.p_interior].sum()
    assert lhs == pytest.approx(rhs, rel=1e-12)


# =============================================================================
# 6) Checkerboard
# =============================================================================
# Periodic 'wide' Laplacian D_c G_c of a collocated grid (stencil spacing 2h).
def collocated_laplacian_matrix(n, h):
    e = np.ones(n)
    L1 = sp.diags([e[:-2], -2 * e, e[:-2]], [-2, 0, 2], format="lil") / (4 * h * h)
    L1[0, n - 2] += 1 / (4 * h * h)
    L1[1, n - 1] += 1 / (4 * h * h)
    L1[n - 2, 0] += 1 / (4 * h * h)
    L1[n - 1, 1] += 1 / (4 * h * h)
    I = sp.identity(n)  # noqa: E741
    return (sp.kron(L1, I) + sp.kron(I, L1)).toarray()


def test_checkerboard_is_seen_by_mac_but_not_by_collocated_gradient():
    n = 8
    g = Grid2D(0.0, 1.0, n, 0.0, 1.0, n, n_ghost=1)
    i, j = np.meshgrid(np.arange(g.p_shape[0]), np.arange(g.p_shape[1]), indexing="ij")
    p = xp.asarray((-1.0) ** (i + j))
    gx, _ = gradient(p, g, BCS["periodic"])
    assert np.abs(to_numpy(gx)[g.u_interior]).min() == pytest.approx(2.0 / g.dx)
    pn = to_numpy(p)
    central = (pn[2:, 1:-1] - pn[:-2, 1:-1]) / (2 * g.dx)  # collocated gradient
    np.testing.assert_array_equal(central, 0.0)


def test_null_space_mac_vs_collocated():
    # Periodic, even n: MAC Laplacian has only constants in its null space,
    # the collocated wide Laplacian also three checkerboard modes.
    n = 8
    g = Grid2D(0.0, 1.0, n, 0.0, 1.0, n, n_ghost=1)
    eig_mac = np.linalg.eigvalsh(assemble_laplacian(g, BCS["periodic"]).toarray())
    eig_col = np.linalg.eigvalsh(collocated_laplacian_matrix(n, g.dx))
    tol = 1e-10 * np.abs(eig_mac).max()
    assert np.sum(np.abs(eig_mac) < tol) == 1
    assert np.sum(np.abs(eig_col) < tol) == 4


# =============================================================================
# 7) Ghost filling
# =============================================================================
def test_fill_ghosts_p_exact_for_linear_field():
    # Dirichlet/Neumann reflections reproduce linear fields if the bc values match.
    g = grid(ng=2)
    f = lambda x, y: 0.4 + 1.5 * x  # noqa: E731  (no y-dependence: scalar bc values suffice)
    p = at(g.p_coords(), f)
    exact = to_numpy(p).copy()
    p[:2, :] = p[-2:, :] = 0.0
    p[:, :2] = p[:, -2:] = 0.0
    bc = ((dirichlet(0.4), neumann(1.5)), (neumann(0.0), neumann(0.0)))
    fill_ghosts_p(p, g, bc)
    np.testing.assert_allclose(to_numpy(p), exact, atol=1e-13)


def test_fill_periodic_uv():
    g = grid(nx=6, ny=5, ng=2)
    rng = np.random.default_rng(3)
    u = xp.asarray(rng.normal(size=g.u_shape))
    v = xp.asarray(rng.normal(size=g.v_shape))
    fill_periodic_uv(u, v, g)
    un, vn = to_numpy(u), to_numpy(v)
    ng, nx, ny = 2, 6, 5
    np.testing.assert_array_equal(un[ng + nx], un[ng])  # duplicate boundary face
    np.testing.assert_array_equal(un[ng - 1], un[ng + nx - 1])  # ghost face
    np.testing.assert_array_equal(un[:, :ng], un[:, ny : ny + ng])  # y: cell-type periodic
    np.testing.assert_array_equal(vn[:, ng + ny], vn[:, ng])
    np.testing.assert_array_equal(vn[:ng, :], vn[nx : nx + ng, :])
