"""1D Poisson equation d^2p/dx^2 = f on a cell-centred grid.

Finite-volume Laplacian (three-point stencil, one gradient flux per face):

    (L p)_i = (p[i-1] - 2 p[i] + p[i+1]) / dx^2

Boundary conditions act through ghost cells (the boundary is a face):

    dirichlet  p = g at the face         ghost = 2g - p_0        (odd reflection)
    neumann    dp/dx = g at the face     ghost = p_0 - g dx (left), p_0 + g dx (right)
    periodic

Inhomogeneous boundary values are lifted to the right-hand side,

    L_inhom(p) = L_hom(p) + L_inhom(0),

so every solver works with the linear operator L_hom (needed by CG) and the
modified right-hand side f - L_inhom(0).

Pure Neumann and periodic problems are singular (constants are in the null
space). They need a compatible right-hand side, sum(f) dx = g_R - g_L
(discrete Gauss theorem), and the free constant is fixed by mean(p) = 0.

Solvers behind one interface, solve_poisson(rhs, grid, bc, method):

    direct   sparse LU (scipy.sparse.linalg.spsolve)
    jacobi   (weighted) Jacobi
    gs       Gauss-Seidel, red-black ordering (vectorised, GPU-friendly)
    sor      red-black SOR, default omega = 2 / (1 + sin(pi dx / L))
    cg       conjugate gradients on -L (symmetric positive (semi-)definite)

All iterative solvers are matrix-free and use xp only.
"""

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from eulercore.backend import to_numpy, xp


# =============================================================================
# 1) Boundary conditions
# =============================================================================
# Boundary condition for one side: kind in {"dirichlet", "neumann", "periodic"}.
#
# value: p at the face (dirichlet) or dp/dx at the face (neumann; the
# x-derivative, not the outward normal derivative).
@dataclass(frozen=True)
class PoissonBC:
    kind: str
    value: float = 0.0

    def __post_init__(self):
        if self.kind not in ("dirichlet", "neumann", "periodic"):
            raise ValueError(f"unknown boundary kind {self.kind!r}")


# Short constructors: dirichlet(value) prescribes p, neumann(value) prescribes dp/dx
def dirichlet(value=0.0):
    return PoissonBC("dirichlet", value)


def neumann(value=0.0):
    return PoissonBC("neumann", value)


PERIODIC = (PoissonBC("periodic"), PoissonBC("periodic"))


# Check that bc is a (left, right) pair and periodic is set on both sides or none
def _check_bc(bc):
    left, right = bc
    if (left.kind == "periodic") != (right.kind == "periodic"):
        raise ValueError("periodic must be set on both sides")
    return left, right


# True if constants are in the null space (no Dirichlet side).
def is_singular(bc):
    return all(side.kind != "dirichlet" for side in bc)


# Same boundary kinds with value 0 (the bc of the matrix L_hom)
def _homogeneous(bc):
    return tuple(PoissonBC(side.kind, 0.0) for side in bc)


# Fill all ghost layers of p (in place) consistent with the boundary condition.
#
# Ghost layer k (k = 0 next to the boundary) is the reflection of interior
# cell k across the boundary face, at distance s = (k + 1/2) dx:
# dirichlet: 2g - p_k; neumann: p_k -/+ 2 s g (left/right).
def fill_ghosts(p, grid, bc):
    left, right = _check_bc(bc)
    ng, n = grid.n_ghost, grid.n
    if ng == 0:
        return p
    if n < ng:
        raise ValueError(f"need n >= n_ghost, got n={n}, n_ghost={ng}")
    if left.kind == "periodic":
        p[..., :ng] = p[..., n : n + ng]
        p[..., ng + n :] = p[..., ng : 2 * ng]
        return p
    s = (xp.arange(ng, dtype=xp.float64) + 0.5) * grid.dx  # distance of layer k
    inner_left = p[..., ng : 2 * ng]  # cells 0 ... ng-1
    inner_right = p[..., n : n + ng][..., ::-1]  # cells n-1 ... n-ng
    # left ghosts are stored from the outside in: index ng-1-k is layer k
    if left.kind == "dirichlet":
        ghost_left = 2.0 * left.value - inner_left
    else:
        ghost_left = inner_left - 2.0 * s * left.value
    if right.kind == "dirichlet":
        ghost_right = 2.0 * right.value - inner_right
    else:
        ghost_right = inner_right + 2.0 * s * right.value
    p[..., :ng] = ghost_left[..., ::-1]
    p[..., ng + n :] = ghost_right
    return p


# =============================================================================
# 2) Operator
# =============================================================================
# (L p)_i on the interior cells, shape (n,). Fills the ghost cells of p in place.
def apply_laplacian(p, grid, bc):
    fill_ghosts(p, grid, bc)
    ng, n = grid.n_ghost, grid.n
    return (p[..., ng - 1 : ng + n - 1] - 2.0 * p[..., ng : ng + n] + p[..., ng + 1 : ng + n + 1]) / grid.dx**2


# Diagonal of L_hom: -2/dx^2, boundary cells -3/dx^2 (dirichlet) or -1/dx^2 (neumann).
def laplacian_diagonal(grid, bc):
    left, right = _check_bc(bc)
    d = xp.full(grid.n, -2.0 / grid.dx**2)
    corr = {"dirichlet": -1.0, "neumann": 1.0, "periodic": 0.0}
    d[0] += corr[left.kind] / grid.dx**2
    d[-1] += corr[right.kind] / grid.dx**2
    return d


# Sparse matrix of L_hom on the n interior cells (scipy CSR, host).
def assemble_laplacian(grid, bc):
    left, right = _check_bc(bc)
    n, h2 = grid.n, grid.dx**2
    diag = to_numpy(laplacian_diagonal(grid, bc))
    off = np.ones(n - 1) / h2
    A = sp.diags([off, diag, off], [-1, 0, 1], format="lil")
    if left.kind == "periodic":
        if n == 1:
            A[0, 0] = 0.0
        else:
            A[0, n - 1] += 1.0 / h2
            A[n - 1, 0] += 1.0 / h2
    return A.tocsr()


# f - L_inhom(0) on the interior cells: moves the boundary values to the rhs.
def lifted_rhs(f, grid, bc):
    zero = grid.zeros()
    return f[..., grid.interior] - apply_laplacian(zero, grid, bc)


# sum(f) dx - (g_R - g_L): must vanish for a pure Neumann/periodic problem.
def compatibility_defect(f, grid, bc):
    left, right = _check_bc(bc)
    total = float(to_numpy(xp.sum(f[..., grid.interior]))) * grid.dx
    if left.kind == "periodic":
        return total
    return total - (right.value - left.value)


# =============================================================================
# 3) Solvers
# =============================================================================
# p: full array incl. ghost cells; residuals: relative residual per iteration.
@dataclass
class PoissonResult:
    p: object
    iterations: int = 0
    converged: bool = True
    residuals: list = field(default_factory=list)


# Euclidean norm as a Python float
def _norm(v):
    return float(to_numpy(xp.sqrt(xp.sum(v * v))))


# Shared loop for Jacobi (one colour) and red-black GS/SOR (two colours).
#
# x <- x + omega * (b - L x) / D on the cells of each colour in turn.
def _iterate_stationary(b, grid, bc_hom, colors, omega, tol, maxiter, x0):
    n = grid.n
    D = laplacian_diagonal(grid, bc_hom)
    p = grid.zeros()
    if x0 is not None:
        p[grid.interior] = x0
    b_norm = _norm(b)
    masks = [xp.asarray(np.arange(n) % 2 == c) for c in range(2)] if colors == 2 else [None]
    residuals = []
    r = b - apply_laplacian(p, grid, bc_hom)
    for it in range(1, maxiter + 1):
        for mask in masks:
            update = omega * r / D
            if mask is not None:
                update = xp.where(mask, update, 0.0)
            p[grid.interior] += update
            r = b - apply_laplacian(p, grid, bc_hom)
        rel = _norm(r) / b_norm
        residuals.append(rel)
        if rel < tol:
            return p, it, True, residuals
    return p, maxiter, False, residuals


# Conjugate gradients for A x = c with A = -L_hom, c = -b (A is SPD / SPSD).
def _cg(b, grid, bc_hom, tol, maxiter, x0, singular):
    p = grid.zeros()
    if x0 is not None:
        p[grid.interior] = x0

        # Matrix-free product A v = -L_hom v on the interior cells
    def A(v):
        w = grid.zeros()
        w[grid.interior] = v
        return -apply_laplacian(w, grid, bc_hom)

    c = -b
    c_norm = _norm(c)
    x = p[grid.interior].copy()
    r = c - A(x)
    if singular:  # keep r in the range of A (orthogonal to constants)
        r = r - xp.mean(r)
    d = r.copy()
    rr = float(to_numpy(xp.sum(r * r)))
    residuals = []
    for it in range(1, maxiter + 1):
        Ad = A(d)
        alpha = rr / float(to_numpy(xp.sum(d * Ad)))
        x = x + alpha * d
        r = r - alpha * Ad
        if singular:
            r = r - xp.mean(r)
        rr_new = float(to_numpy(xp.sum(r * r)))
        rel = math.sqrt(rr_new) / c_norm
        residuals.append(rel)
        if rel < tol:
            p[grid.interior] = x
            return p, it, True, residuals
        d = r + (rr_new / rr) * d
        rr = rr_new
    p[grid.interior] = x
    return p, maxiter, False, residuals


# Sparse LU solve (host); singular problems pin cell 0 to fix the free constant
def _direct(b, grid, bc_hom, singular):
    A = assemble_laplacian(grid, bc_hom).tolil()
    rhs = to_numpy(b).copy()
    if singular:  # pin cell 0 (consistent system: the removed row is dependent)
        A[0, :] = 0.0
        A[0, 0] = 1.0
        rhs[0] = 0.0
    x = spla.spsolve(A.tocsr(), rhs)
    p = grid.zeros()
    p[grid.interior] = xp.asarray(x)
    return p


METHODS = ("direct", "jacobi", "gs", "sor", "cg")


# Solve d^2p/dx^2 = rhs with boundary conditions bc = (left, right).
#
# Parameters:
#   rhs : array, shape (grid.n_total,)
#       Right-hand side (cell values incl. ghosts; ghosts are ignored).
#   grid : Grid1D
#   bc : (PoissonBC, PoissonBC)
#   method : one of METHODS
#   tol : float
#       Relative residual ||b - L p|| / ||b|| for the iterative methods.
#   maxiter : int, default 100 * n^2 (stationary) or 10 * n (cg)
#   omega : float
#       Relaxation factor: jacobi default 1, sor default 2 / (1 + sin(pi / n)).
#   x0 : array, shape (n,), optional initial guess (iterative methods).
#   enforce_compatibility : bool
#       For singular problems: subtract the mean of the compatibility defect
#       from rhs instead of raising.
#
# Returns:
#   PoissonResult with p (ghost cells filled with the inhomogeneous bc);
#   singular problems are normalised to mean(p) = 0.
def solve_poisson(
    rhs,
    grid,
    bc,
    method="direct",
    tol=1e-10,
    maxiter=None,
    omega=None,
    x0=None,
    enforce_compatibility=False,
    compat_tol=1e-10,
):
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}, choose from {METHODS}")
    bc = _check_bc(bc)
    bc_hom = _homogeneous(bc)
    singular = is_singular(bc)
    b = lifted_rhs(rhs, grid, bc)

    if singular:
        defect = compatibility_defect(rhs, grid, bc)
        scale = float(to_numpy(xp.sum(xp.abs(rhs[grid.interior])))) * grid.dx + sum(abs(s.value) for s in bc)
        if abs(defect) > compat_tol * max(scale, 1.0):
            if not enforce_compatibility:
                raise ValueError(
                    f"incompatible rhs for a singular problem: sum(f) dx - (g_R - g_L) = {defect:.3e}"
                )
        # Remove the defect (round-off or enforced) so that b is in the range of L.
        b = b - xp.mean(b)

    if _norm(b) == 0.0:  # trivial problem: p = 0 (plus boundary values via ghosts)
        result = PoissonResult(grid.zeros())
    elif method == "direct":
        p = _direct(b, grid, bc_hom, singular)
        result = PoissonResult(p)
    elif method == "cg":
        maxiter = maxiter or 10 * grid.n
        p, it, conv, res = _cg(b, grid, bc_hom, tol, maxiter, x0, singular)
        result = PoissonResult(p, it, conv, res)
    else:
        maxiter = maxiter or 100 * grid.n**2
        if method == "jacobi":
            colors, w = 1, omega or 1.0
        elif method == "gs":
            colors, w = 2, 1.0
        else:  # sor
            colors, w = 2, omega or 2.0 / (1.0 + math.sin(math.pi / grid.n))
        p, it, conv, res = _iterate_stationary(b, grid, bc_hom, colors, w, tol, maxiter, x0)
        result = PoissonResult(p, it, conv, res)

    if singular:
        result.p[grid.interior] -= xp.mean(result.p[grid.interior])
    fill_ghosts(result.p, grid, bc)
    return result


__all__ = [
    "PoissonBC",
    "dirichlet",
    "neumann",
    "PERIODIC",
    "is_singular",
    "fill_ghosts",
    "apply_laplacian",
    "laplacian_diagonal",
    "assemble_laplacian",
    "lifted_rhs",
    "compatibility_defect",
    "PoissonResult",
    "METHODS",
    "solve_poisson",
]
