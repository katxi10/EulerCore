"""Tests for eulercore.grid (step 1D-0)."""

import numpy as np
import pytest

from eulercore.backend import to_numpy, xp
from eulercore.grid import Grid1D


# =============================================================================
# 1) Setup
# =============================================================================
GRIDS = [
    (0.0, 1.0, 10, 2),
    (-1.0, 3.0, 7, 1),
    (0.1, 0.7, 50, 3),  # 0.1 and 0.7 are not exact binary fractions
    (2.0, 5.0, 1, 0),
]


@pytest.fixture(params=GRIDS, ids=lambda p: f"[{p[0]},{p[1]}] n={p[2]} ng={p[3]}")
def grid(request):
    return Grid1D(*request.param)


# =============================================================================
# 2) Geometry
# =============================================================================
def test_sizes(grid):
    assert grid.n_total == grid.n + 2 * grid.n_ghost
    assert grid.x_centres.shape == (grid.n_total,)
    assert grid.x_faces.shape == (grid.n_total + 1,)
    assert grid.x_centres[grid.interior].shape == (grid.n,)
    assert grid.x_faces[grid.interior_faces].shape == (grid.n + 1,)
    assert grid.zeros().shape == (grid.n_total,)
    assert grid.zeros(nvar=3).shape == (3, grid.n_total)


def test_boundary_faces_are_exact(grid):
    xf = to_numpy(grid.x_faces[grid.interior_faces])
    assert xf[0] == grid.x_min
    assert xf[-1] == grid.x_max


def test_sum_of_cell_widths_equals_length(grid):
    # 1D-0 validation: the interior cells tile the domain exactly once.
    widths = np.diff(to_numpy(grid.x_faces[grid.interior_faces]))
    assert widths.sum() == pytest.approx(grid.length, rel=1e-14)


def test_uniform_spacing(grid):
    widths = np.diff(to_numpy(grid.x_faces))
    np.testing.assert_allclose(widths, grid.dx, rtol=1e-12)
    assert grid.dx == pytest.approx((grid.x_max - grid.x_min) / grid.n, rel=1e-15)


def test_centres_are_face_midpoints(grid):
    xf = to_numpy(grid.x_faces)
    xc = to_numpy(grid.x_centres)
    np.testing.assert_allclose(xc, 0.5 * (xf[:-1] + xf[1:]), rtol=1e-15)


def test_face_j_is_left_face_of_cell_j(grid):
    # The index convention every flux/update routine relies on.
    xf = to_numpy(grid.x_faces)
    xc = to_numpy(grid.x_centres)
    np.testing.assert_allclose(xf[:-1], xc - 0.5 * grid.dx, rtol=0, atol=1e-13)
    np.testing.assert_allclose(xf[1:], xc + 0.5 * grid.dx, rtol=0, atol=1e-13)


def test_ghost_cells_lie_outside_domain(grid):
    xc = to_numpy(grid.x_centres)
    ng = grid.n_ghost
    assert np.all(xc[:ng] < grid.x_min)
    assert np.all(xc[grid.n_total - ng :] > grid.x_max)
    assert np.all((xc[grid.interior] > grid.x_min) & (xc[grid.interior] < grid.x_max))


def test_flux_difference_telescopes(grid):
    # Discrete conservation: with one flux per face, the sum of all interior
    # flux differences equals the difference of the two boundary fluxes.
    rng = np.random.default_rng(seed=0)
    F = xp.asarray(rng.normal(size=grid.n_total + 1))
    dF = (F[1:] - F[:-1])[grid.interior]
    Fb = to_numpy(F[grid.interior_faces])
    assert float(to_numpy(xp.sum(dF))) == pytest.approx(Fb[-1] - Fb[0], abs=1e-12)


# =============================================================================
# 3) Input checks
# =============================================================================
@pytest.mark.parametrize(
    "args",
    [(1.0, 1.0, 10), (1.0, 0.0, 10), (0.0, 1.0, 0), (0.0, 1.0, 2.5), (0.0, 1.0, 10, -1)],
)
def test_invalid_input_raises(args):
    with pytest.raises(ValueError):
        Grid1D(*args)
