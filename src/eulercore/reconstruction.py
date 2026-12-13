"""Reconstruction of face states from cell averages (1D, last axis).

For every interior face j (face j = left face of cell j, see grid.py) the
reconstruction returns a left state phiL (from the cell on the left, j-1) and a
right state phiR (from the cell on the right, j). A numerical flux then turns
(phiL, phiR) into a face flux; for linear advection that is pure upwinding.

Returned arrays have shape (..., grid.n + 1), ordered like
grid.x_faces[grid.interior_faces].

Schemes
-------
upwind   first order: phiL = phi[j-1], phiR = phi[j]                 (n_ghost >= 1)
central  phiL = phiR = (phi[j-1] + phi[j]) / 2                       (n_ghost >= 1)
quick    quadratic upwind-biased interpolation (Leonard 1979)         (n_ghost >= 2)
muscl    piecewise linear with a slope limiter                        (n_ghost >= 2)

Limiters (for muscl) take the one-sided differences dm = phi[i] - phi[i-1] and
dp = phi[i+1] - phi[i] and return the limited slope times dx:
minmod, vanleer, superbee, none (unlimited central slope, Fromm's scheme).
"""

from eulercore.backend import xp


# =============================================================================
# 1) Slope limiters
# =============================================================================
# Smaller of the two slopes if they have the same sign, else 0.
def minmod(dm, dp):
    return xp.where(dm * dp > 0.0, xp.sign(dm) * xp.minimum(xp.abs(dm), xp.abs(dp)), 0.0)


# Harmonic mean 2*dm*dp / (dm + dp) if same sign, else 0.
def vanleer(dm, dp):
    same_sign = dm * dp > 0.0
    # Safe denominator: xp.where evaluates both branches.
    denom = xp.where(same_sign, dm + dp, 1.0)
    return xp.where(same_sign, 2.0 * dm * dp / denom, 0.0)


# Most compressive TVD limiter: max(minmod(2dm, dp), minmod(dm, 2dp)).
def superbee(dm, dp):
    adm, adp = xp.abs(dm), xp.abs(dp)
    s = xp.maximum(xp.minimum(2.0 * adm, adp), xp.minimum(adm, 2.0 * adp))
    return xp.where(dm * dp > 0.0, xp.sign(dm) * s, 0.0)


# Central slope (dm + dp) / 2 without limiting (Fromm). Not TVD.
def unlimited(dm, dp):
    return 0.5 * (dm + dp)


LIMITERS = {
    "minmod": minmod,
    "vanleer": vanleer,
    "superbee": superbee,
    "none": unlimited,
}

SCHEMES = ("upwind", "central", "quick", "muscl")

_MIN_GHOSTS = {"upwind": 1, "central": 1, "quick": 2, "muscl": 2}


# =============================================================================
# 2) Reconstruction
# =============================================================================
# Left and right states at the n + 1 interior faces.
#
# Parameters:
#   phi : array, shape (..., grid.n_total)
#       Cell averages with filled ghost cells.
#   grid : Grid1D
#   scheme : str
#       One of SCHEMES.
#   limiter : str
#       Key of LIMITERS, only used by scheme="muscl".
#
# Returns:
#   phiL, phiR : arrays, shape (..., grid.n + 1)
def reconstruct(phi, grid, scheme="muscl", limiter="vanleer"):
    if scheme not in _MIN_GHOSTS:
        raise ValueError(f"unknown scheme {scheme!r}, choose from {SCHEMES}")
    ng, n = grid.n_ghost, grid.n
    if ng < _MIN_GHOSTS[scheme]:
        raise ValueError(f"scheme {scheme!r} needs n_ghost >= {_MIN_GHOSTS[scheme]}, got {ng}")

    # Cells left (j-1) and right (j) of the interior faces j = ng ... ng+n.
    left = phi[..., ng - 1 : ng + n]
    right = phi[..., ng : ng + n + 1]

    if scheme == "upwind":
        return left, right

    if scheme == "central":
        mid = 0.5 * (left + right)
        return mid, mid

    # Second neighbours: j-2 (left of left) and j+1 (right of right).
    left2 = phi[..., ng - 2 : ng + n - 1]
    right2 = phi[..., ng + 1 : ng + n + 2]

    if scheme == "quick":
        # Upwind cell U, downwind cell D, far-upwind cell UU:
        # phi_face = 6/8 phi_U + 3/8 phi_D - 1/8 phi_UU
        phiL = 0.75 * left + 0.375 * right - 0.125 * left2
        phiR = 0.75 * right + 0.375 * left - 0.125 * right2
        return phiL, phiR

    # muscl: limited slopes in the cells ng-1 ... ng+n (both neighbours of every face).
    try:
        limit = LIMITERS[limiter]
    except KeyError:
        raise ValueError(f"unknown limiter {limiter!r}, choose from {tuple(LIMITERS)}") from None
    cells = phi[..., ng - 1 : ng + n + 1]
    dm = cells - phi[..., ng - 2 : ng + n]
    dp = phi[..., ng : ng + n + 2] - cells
    s = limit(dm, dp)
    phiL = left + 0.5 * s[..., :-1]
    phiR = right - 0.5 * s[..., 1:]
    return phiL, phiR


__all__ = ["reconstruct", "LIMITERS", "SCHEMES", "minmod", "vanleer", "superbee", "unlimited"]
