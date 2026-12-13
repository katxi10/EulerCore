"""Tests for boundary filling, slope limiters and face reconstruction (step 1D-1)."""

import numpy as np
import pytest

from eulercore.backend import to_numpy, xp
from eulercore.boundary import fill_periodic
from eulercore.grid import Grid1D
from eulercore.reconstruction import LIMITERS, SCHEMES, reconstruct


# =============================================================================
# 1) Setup
# =============================================================================
TVD_LIMITERS = ["minmod", "vanleer", "superbee"]


# =============================================================================
# 2) Periodic boundary
# =============================================================================
@pytest.mark.parametrize("ng", [1, 2, 3])
def test_fill_periodic(ng):
    g = Grid1D(0.0, 1.0, 6, n_ghost=ng)
    phi = g.zeros(nvar=2)
    phi[:, g.interior] = xp.asarray([[1.0, 2, 3, 4, 5, 6], [10.0, 20, 30, 40, 50, 60]])
    fill_periodic(phi, g)
    p = to_numpy(phi)
    inner = p[:, g.interior]
    np.testing.assert_array_equal(p[:, :ng], inner[:, -ng:])
    np.testing.assert_array_equal(p[:, g.n_total - ng :], inner[:, :ng])


def test_fill_periodic_too_few_cells():
    g = Grid1D(0.0, 1.0, 1, n_ghost=2)
    with pytest.raises(ValueError):
        fill_periodic(g.zeros(), g)


# =============================================================================
# 3) Limiters
# =============================================================================
@pytest.mark.parametrize("name", TVD_LIMITERS)
def test_limiter_zero_at_extremum(name):
    dm = xp.asarray([1.0, -2.0, 0.0, 3.0])
    dp = xp.asarray([-1.0, 0.5, 1.0, 0.0])
    np.testing.assert_array_equal(to_numpy(LIMITERS[name](dm, dp)), 0.0)


@pytest.mark.parametrize("name", list(LIMITERS))
def test_limiter_exact_for_linear_data(name):
    d = xp.asarray([-2.0, -0.1, 0.3, 5.0])
    np.testing.assert_allclose(to_numpy(LIMITERS[name](d, d)), to_numpy(d), rtol=1e-15)


@pytest.mark.parametrize("name", list(LIMITERS))
def test_limiter_symmetric(name):
    rng = np.random.default_rng(seed=1)
    dm = xp.asarray(rng.normal(size=100))
    dp = xp.asarray(rng.normal(size=100))
    np.testing.assert_allclose(
        to_numpy(LIMITERS[name](dm, dp)), to_numpy(LIMITERS[name](dp, dm)), rtol=1e-15
    )


def test_limiter_ordering_and_tvd_region():
    # Same-sign slopes: |minmod| <= |vanleer| <= |superbee| <= 2 * min(|dm|, |dp|)
    rng = np.random.default_rng(seed=2)
    dm = xp.asarray(rng.uniform(0.01, 1.0, 200))
    dp = xp.asarray(rng.uniform(0.01, 1.0, 200))
    mm, vl, sb = (to_numpy(LIMITERS[k](dm, dp)) for k in TVD_LIMITERS)
    bound = 2.0 * np.minimum(to_numpy(dm), to_numpy(dp))
    assert np.all(mm <= vl + 1e-15)
    assert np.all(vl <= sb + 1e-15)
    assert np.all(sb <= bound + 1e-15)


# =============================================================================
# 4) Reconstruction
# =============================================================================
def linear_field(g, slope=2.5, offset=-0.7):
    # Cell average of a linear function = value at the centre.
    return offset + slope * g.x_centres


@pytest.mark.parametrize(
    "scheme, limiter",
    [("central", None), ("quick", None)] + [("muscl", k) for k in LIMITERS],
)
def test_reconstruction_exact_for_linear_field(scheme, limiter):
    g = Grid1D(0.0, 1.0, 8, n_ghost=2)
    phi = linear_field(g)
    phiL, phiR = reconstruct(phi, g, scheme, limiter or "vanleer")
    exact = to_numpy(-0.7 + 2.5 * g.x_faces)[g.interior_faces]
    np.testing.assert_allclose(to_numpy(phiL), exact, rtol=0, atol=1e-14)
    np.testing.assert_allclose(to_numpy(phiR), exact, rtol=0, atol=1e-14)


def test_upwind_reconstruction_uses_neighbour_cells():
    g = Grid1D(0.0, 1.0, 5, n_ghost=1)
    phi = xp.arange(g.n_total, dtype=xp.float64)
    phiL, phiR = reconstruct(phi, g, "upwind")
    np.testing.assert_array_equal(to_numpy(phiL), np.arange(0, 6))  # cell j-1
    np.testing.assert_array_equal(to_numpy(phiR), np.arange(1, 7))  # cell j


@pytest.mark.parametrize("scheme", SCHEMES)
def test_reconstruction_shapes_with_extra_axis(scheme):
    g = Grid1D(0.0, 1.0, 7, n_ghost=2)
    phi = xp.asarray(np.random.default_rng(3).normal(size=(3, g.n_total)))
    phiL, phiR = reconstruct(phi, g, scheme)
    assert phiL.shape == phiR.shape == (3, g.n + 1)
    # Each variable row is reconstructed independently.
    L1, R1 = reconstruct(phi[1], g, scheme)
    np.testing.assert_array_equal(to_numpy(phiL[1]), to_numpy(L1))
    np.testing.assert_array_equal(to_numpy(phiR[1]), to_numpy(R1))


def test_reconstruction_input_checks():
    g1 = Grid1D(0.0, 1.0, 8, n_ghost=1)
    phi = g1.zeros()
    with pytest.raises(ValueError):
        reconstruct(phi, g1, "muscl")  # needs 2 ghost cells
    with pytest.raises(ValueError):
        reconstruct(phi, g1, "quick")
    g2 = Grid1D(0.0, 1.0, 8, n_ghost=2)
    with pytest.raises(ValueError):
        reconstruct(g2.zeros(), g2, "lax-wendroff")
    with pytest.raises(ValueError):
        reconstruct(g2.zeros(), g2, "muscl", limiter="koren")
