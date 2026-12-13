"""Validation case 1D-4: staggered projection and the pressure-driven pipe.

1. projection.png  a non-uniform u* projected for three boundary-condition sets,
                   with the pressure the projection needs
2. pipe.png        U(t) of an inviscid pipe with prescribed p_in, p_out vs. the
                   exact linear acceleration, and the pressure profile
3. stdout          max |div u| after projection for each solver

Run from the repository root:

    .venv/bin/python cases/projection_1d.py

Output goes to output/projection_1d/ (git-ignored).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from eulercore.backend import to_numpy, xp  # noqa: E402
from eulercore.grid import Grid1D  # noqa: E402
from eulercore.plotting import LINE, MARKER, SERIES, TEXT, plot_exact, style_axes  # noqa: E402
from eulercore.projection import (  # noqa: E402
    PERIODIC,
    face_weights,
    max_divergence,
    pressure,
    project,
    solve_incompressible_1d,
    velocity,
)


# =============================================================================
# 1) Settings
# =============================================================================
OUT = Path(__file__).resolve().parent.parent / "output" / "projection_1d"
N = 32
DT = 0.1
RHO = 1.0

CASES = {
    "Periodic → mean of u*": PERIODIC,
    "Pressure | pressure (Δp = 0) → trapezoidal mean": (pressure(0.0), pressure(0.0)),
    "Velocity inlet 1.3 | pressure outlet → u_in": (velocity(1.3), pressure(0.0)),
}


# =============================================================================
# 2) Helper functions
# =============================================================================
def u_star_field(g):
    xf = to_numpy(g.x_faces[g.interior_faces])
    rng = np.random.default_rng(0)
    return xf, xp.asarray(1.0 + 0.5 * np.sin(2 * np.pi * xf) + 0.2 * rng.normal(size=xf.size))


# =============================================================================
# 3) Plots and studies
# =============================================================================
def plot_projection():
    g = Grid1D(0.0, 1.0, N, n_ghost=1)
    xf, u_star = u_star_field(g)
    xc = to_numpy(g.x_centres)[g.interior]
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.5), sharex=True, constrained_layout=True)
    for col, (title, bc) in enumerate(CASES.items()):
        u, p = project(u_star, g, DT, bc, RHO)
        ax = axes[0, col]
        ax.plot(xf, to_numpy(u_star), color=SERIES[1], label="u* (input)", **LINE, **MARKER)
        ax.plot(xf, to_numpy(u), color=SERIES[0], label="Pu* (projected)", **LINE, **MARKER)
        ax.set_title(title, color=TEXT, loc="left", fontsize=10.5)
        style_axes(ax)
        ax = axes[1, col]
        ax.plot(xc, to_numpy(p)[g.interior], color=SERIES[2], label="pressure p", **LINE, **MARKER)
        ax.set_xlabel("x", color=TEXT)
        style_axes(ax)
    axes[0, 0].set_ylabel("velocity on faces", color=TEXT)
    axes[1, 0].set_ylabel(f"p (Δt = {DT}, ρ = {RHO})", color=TEXT)
    handles = sum((a.get_legend_handles_labels()[0] for a in (axes[0, 0], axes[1, 0])), [])
    labels = sum((a.get_legend_handles_labels()[1] for a in (axes[0, 0], axes[1, 0])), [])
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, labelcolor=TEXT)
    fig.suptitle(f"Projection of a non-uniform field on the staggered grid, N = {N}",
                 color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.savefig(OUT / "projection.png", dpi=150)
    plt.close(fig)


# Print max |div u| after one projection for every boundary-condition set
def divergence_table():
    g = Grid1D(0.0, 1.0, N, n_ghost=1)
    _, u_star = u_star_field(g)
    print(f"\nmax |div u| after one projection, N = {N} (|div u*| = {max_divergence(u_star, g):.2e})")
    print(f"{'boundary conditions':52s}" + "".join(f"{m:>11s}" for m in ["direct", "cg", "sor", "gs"]))
    for title, bc in CASES.items():
        row = []
        for m in ["direct", "cg", "sor", "gs"]:
            u, _ = project(u_star, g, DT, bc, RHO, m, tol=1e-12)
            row.append(max_divergence(u, g))
        print(f"{title:52s}" + "".join(f"{v:11.2e}" for v in row))


# Pressure-driven pipe: U(t) vs. the exact linear acceleration -> pipe.png
def plot_pipe():
    L, rho, t_end, n_steps = 2.0, 1.2, 1.0, 10
    runs = [(1.0, 0.0), (0.5, 0.0), (0.0, 0.5)]
    fig, (ax_u, ax_p) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    g = Grid1D(0.0, L, N, n_ghost=1)
    xc = to_numpy(g.x_centres)[g.interior]
    for (p_in, p_out), color in zip(runs, SERIES):
        bc = (pressure(p_in), pressure(p_out))
        u, p, hist = solve_incompressible_1d(xp.full(N + 1, 0.2), g, t_end, n_steps, bc, rho)
        t = np.array(hist["t"])
        exact = 0.2 - (p_out - p_in) * t / (rho * L)
        plot_exact(ax_u, t, exact, label="Exact" if color == SERIES[0] else None)
        ax_u.plot(t, hist["U"], color=color, ls="none", label=f"p_in = {p_in}, p_out = {p_out}", **MARKER)
        ax_p.plot(xc, to_numpy(p)[g.interior], color=color, label=f"p_in = {p_in}, p_out = {p_out}", **LINE)
        print(f"pipe p_in={p_in} p_out={p_out}: max |U - exact| = {np.abs(np.array(hist['U']) - exact).max():.2e}")
    ax_u.set_xlabel("t", color=TEXT)
    ax_u.set_ylabel("U (uniform velocity)", color=TEXT)
    ax_u.set_title(f"dU/dt = −(p_out − p_in)/(ρL), L = {L}, ρ = {rho}", color=TEXT, loc="left", fontsize=11)
    ax_u.legend(frameon=False, labelcolor=TEXT, loc="upper left")
    style_axes(ax_u)
    ax_p.set_xlabel("x", color=TEXT)
    ax_p.set_ylabel("p", color=TEXT)
    ax_p.set_title("Pressure at t_end: linear between the boundary values", color=TEXT, loc="left", fontsize=11)
    style_axes(ax_p)
    fig.suptitle(f"Inviscid pipe with prescribed pressure difference, N = {N}, Δt = {t_end / n_steps}",
                 color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.savefig(OUT / "pipe.png", dpi=150)
    plt.close(fig)


# =============================================================================
# 4) Run
# =============================================================================
if __name__ == "__main__":
    # Create output folder
    OUT.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # 1) Projection of u* for all boundary conditions
    # =========================================================================
    plot_projection()
    divergence_table()


    # =========================================================================
    # 2) Pressure-driven pipe
    # =========================================================================
    plot_pipe()


    # =========================================================================
    # 3) Check: projected velocity = trapezoidal mean of u*
    # =========================================================================
    g = Grid1D(0.0, 1.0, N, n_ghost=1)
    w = to_numpy(face_weights(g, CASES["Pressure | pressure (Δp = 0) → trapezoidal mean"]))
    _, u_star = u_star_field(g)
    print(f"\ntrapezoidal mean of u* = {(w * to_numpy(u_star)).sum():.12f}, "
          f"plain mean = {to_numpy(u_star)[:-1].mean():.12f}")

    print(f"\nFigures written to {OUT}")
