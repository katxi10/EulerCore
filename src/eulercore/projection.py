"""1D staggered (MAC) arrangement and the projection step.

Layout on a Grid1D:

    p   cell array, shape (n_total,)  incl. ghost cells (as in poisson.py)
    u   face array, shape (n + 1,)    the faces x_faces[interior_faces];
        u[0] and u[n] sit on the boundary faces. Periodic: u[n] == u[0].

Discrete operators (one value per face / per cell, no averaging):

    divergence  (u[i+1] - u[i]) / dx                    face -> cell
    gradient    (p[i] - p[i-1]) / dx                    cell -> face (ghosts carry the bc)

and divergence(gradient(p)) is exactly the three-point Laplacian of
poisson.py. Hence the projection

    L p = (rho/dt) div u*,     u = u* - (dt/rho) grad p

gives div u = 0 to round-off (with the direct solver), not just O(dx^2).

Boundary conditions per side:

    velocity(v)  normal velocity prescribed on the boundary face -> dp/dx = 0
    pressure(p)  pressure prescribed on the boundary face        -> p Dirichlet
    PERIODIC     both sides periodic
"""

from dataclasses import dataclass

from eulercore.backend import to_numpy, xp
from eulercore.poisson import PERIODIC as POISSON_PERIODIC
from eulercore.poisson import dirichlet, fill_ghosts, neumann, solve_poisson


# =============================================================================
# 1) Boundary conditions
# =============================================================================
# kind in {"velocity", "pressure", "periodic"}; value: u or p on the boundary face.
@dataclass(frozen=True)
class FlowBC:
    kind: str
    value: float = 0.0

    def __post_init__(self):
        if self.kind not in ("velocity", "pressure", "periodic"):
            raise ValueError(f"unknown flow boundary kind {self.kind!r}")


# Short constructors: velocity(value) prescribes u on the boundary face, pressure(value) prescribes p
def velocity(value=0.0):
    return FlowBC("velocity", value)


def pressure(value=0.0):
    return FlowBC("pressure", value)


PERIODIC = (FlowBC("periodic"), FlowBC("periodic"))


# True if both sides are periodic (mixed periodic / non-periodic raises)
def _is_periodic(bc):
    left, right = bc
    if (left.kind == "periodic") != (right.kind == "periodic"):
        raise ValueError("periodic must be set on both sides")
    return left.kind == "periodic"


# Poisson boundary conditions for p implied by the flow boundary conditions.
def pressure_bc(bc):
    if _is_periodic(bc):
        return POISSON_PERIODIC
    return tuple(neumann(0.0) if s.kind == "velocity" else dirichlet(s.value) for s in bc)


# Impose prescribed boundary-face velocities (and u[n] = u[0] if periodic), in place.
def apply_velocity_bc(u, bc):
    if _is_periodic(bc):
        u[-1] = u[0]
        return u
    left, right = bc
    if left.kind == "velocity":
        u[0] = left.value
    if right.kind == "velocity":
        u[-1] = right.value
    return u


# Quadrature weights of the faces: dx inside, dx/2 on non-periodic boundary faces.
#
# Periodic: the n independent faces get dx, the duplicate face n gets 0.
# The weights sum to the domain length.
def face_weights(grid, bc):
    w = xp.full(grid.n + 1, grid.dx)
    if _is_periodic(bc):
        w[-1] = 0.0
    else:
        w[0] = w[-1] = 0.5 * grid.dx
    return w


# =============================================================================
# 2) Operators
# =============================================================================
# Cell divergence (u[i+1] - u[i]) / dx as a cell array incl. (zero) ghosts.
def divergence(u, grid):
    div = grid.zeros()
    div[grid.interior] = (u[1:] - u[:-1]) / grid.dx
    return div


# Face gradient (p[i] - p[i-1]) / dx on the n + 1 interior faces.
#
# The ghost cells of p are filled with the Poisson boundary conditions bc_p,
# so the boundary-face gradient is the one the boundary condition implies.
def gradient(p, grid, bc_p):
    fill_ghosts(p, grid, bc_p)
    ng, n = grid.n_ghost, grid.n
    return (p[ng : ng + n + 1] - p[ng - 1 : ng + n]) / grid.dx


# d(u^2/2)/dx on the faces, central on the staggered grid.
#
# The momentum control volume of face i spans cell centres i-1 ... i; the flux
# u_c^2/2 uses the cell-centre velocity u_c = (u[i] + u[i+1])/2. Faces with a
# prescribed velocity get 0 (they are not updated). Pressure faces use the
# one-sided difference (F_c[0] - u_face^2/2) / (dx/2).
def convection(u, grid, bc):
    uc = 0.5 * (u[:-1] + u[1:])
    Fc = 0.5 * uc * uc
    conv = xp.zeros_like(u)
    conv[1:-1] = (Fc[1:] - Fc[:-1]) / grid.dx
    if _is_periodic(bc):
        conv[0] = (Fc[0] - Fc[-1]) / grid.dx
        conv[-1] = conv[0]
        return conv
    left, right = bc
    if left.kind == "pressure":
        conv[0] = (Fc[0] - 0.5 * u[0] * u[0]) / (0.5 * grid.dx)
    if right.kind == "pressure":
        conv[-1] = (0.5 * u[-1] * u[-1] - Fc[-1]) / (0.5 * grid.dx)
    return conv


# =============================================================================
# 3) Projection
# =============================================================================
# Project u_star onto divergence-free fields.
#
# Solves L p = (rho/dt) div u*, then u = u* - (dt/rho) grad p.
#
# Parameters:
#   u_star : face array, shape (n + 1,)
#   grid : Grid1D (n_ghost >= 1)
#   dt, rho : float
#   bc : (FlowBC, FlowBC)
#   method, solver_kw : passed to solve_poisson
#
# Returns:
#   u : face array, divergence-free
#   p : cell array incl. ghosts (pure velocity/periodic bc: mean(p) = 0)
def project(u_star, grid, dt, bc, rho=1.0, method="direct", **solver_kw):
    if u_star.shape != (grid.n + 1,):
        raise ValueError(f"u_star must have shape ({grid.n + 1},), got {u_star.shape}")
    bc_p = pressure_bc(bc)
    u = apply_velocity_bc(u_star.copy(), bc)
    rhs = (rho / dt) * divergence(u, grid)
    try:
        p = solve_poisson(rhs, grid, bc_p, method, **solver_kw).p
    except ValueError as err:
        if "incompatible" in str(err):
            raise ValueError(
                "no divergence-free field exists: prescribed boundary velocities differ "
                f"(net inflow {bc[0].value - bc[1].value:+.3e})"
            ) from err
        raise
    u = u - (dt / rho) * gradient(p, grid, bc_p)
    apply_velocity_bc(u, bc)  # exact boundary values (round-off) and periodic copy
    return u, p


# max |div u| over the interior cells (host float).
def max_divergence(u, grid):
    return float(to_numpy(xp.max(xp.abs(divergence(u, grid)[grid.interior]))))


# =============================================================================
# 4) Time loop
# =============================================================================
# Projection method (forward Euler + projection) for 1D incompressible Euler.
#
#     u* = u^n - dt d(u^2/2)/dx,    (u^{n+1}, p^{n+1}) = project(u*)
#
# The initial field is projected first (a non-solenoidal u0 is not admissible).
# That projection uses homogeneous pressure values: it must only remove the
# divergence, not already apply one step of the physical pressure drop.
#
# Returns:
#   u : face array at t_end
#   p : cell array (pressure of the last step)
#   history : dict with arrays "t" and "U" (domain-averaged velocity, face weights)
def solve_incompressible_1d(u0, grid, t_end, n_steps, bc, rho=1.0, method="direct", **solver_kw):
    dt = t_end / n_steps
    w = face_weights(grid, bc)
    L = float(to_numpy(xp.sum(w)))

    # Trapezoidal mean of a face velocity field
    def mean_u(v):
        return float(to_numpy(xp.sum(w * v))) / L

    bc_init = tuple(FlowBC(s.kind, 0.0) if s.kind == "pressure" else s for s in bc)
    u, p = project(u0, grid, dt, bc_init, rho, method, **solver_kw)
    ts, Us = [0.0], [mean_u(u)]
    for k in range(1, n_steps + 1):
        u_star = u - dt * convection(u, grid, bc)
        u, p = project(u_star, grid, dt, bc, rho, method, **solver_kw)
        ts.append(k * dt)
        Us.append(mean_u(u))
    return u, p, {"t": ts, "U": Us}


__all__ = [
    "FlowBC",
    "velocity",
    "pressure",
    "PERIODIC",
    "pressure_bc",
    "apply_velocity_bc",
    "face_weights",
    "divergence",
    "gradient",
    "convection",
    "project",
    "max_divergence",
    "solve_incompressible_1d",
]
