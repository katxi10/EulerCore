"""Validation case 1D-3: 1D Poisson equation d^2p/dx^2 = f.

Manufactured solution p = sin(pi x) + x/2 + 1/5 on [0, 1].

1. solution.png     numerical vs exact for four boundary-condition sets, N = 16
2. convergence.png  L1 error vs N (direct solver)              + convergence.csv
3. iterations.png   iterations to a 1e-8 residual vs N          + iterations.csv
4. residuals.png    residual history for N = 64

Run from the repository root:

    .venv/bin/python cases/poisson_1d.py

Output goes to output/poisson_1d/ (git-ignored).
"""

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from eulercore.analysis import observed_order  # noqa: E402
from eulercore.backend import to_numpy  # noqa: E402
from eulercore.grid import Grid1D  # noqa: E402
from eulercore.initial_conditions import cell_average  # noqa: E402
from eulercore.plotting import (  # noqa: E402
    LINE,
    MARKER,
    SERIES,
    TEXT,
    add_reference_slope,
    plot_exact,
    style_axes,
)
from eulercore.poisson import PERIODIC, dirichlet, neumann, solve_poisson  # noqa: E402


# =============================================================================
# 1) Settings
# =============================================================================
OUT = Path(__file__).resolve().parent.parent / "output" / "poisson_1d"
TOL = 1e-8


# =============================================================================
# 2) Manufactured solution
# =============================================================================
def p_exact(x):
    return np.sin(np.pi * x) + 0.5 * x + 0.2


# Exact dp/dx (for the Neumann boundary values)
def dp_exact(x):
    return np.pi * np.cos(np.pi * x) + 0.5


# Right-hand side f = d^2p/dx^2
def f_exact(x):
    return -np.pi**2 * np.sin(np.pi * x)


# =============================================================================
# 3) Boundary conditions and solvers
# =============================================================================
BCS = {
    "Dirichlet | Dirichlet": (dirichlet(p_exact(0.0)), dirichlet(p_exact(1.0))),
    "Neumann | Dirichlet": (neumann(dp_exact(0.0)), dirichlet(p_exact(1.0))),
    "Dirichlet | Neumann": (dirichlet(p_exact(0.0)), neumann(dp_exact(1.0))),
    "Neumann | Neumann": (neumann(dp_exact(0.0)), neumann(dp_exact(1.0))),
}
# One colour per solver across figures.
SOLVERS = {
    "jacobi": ("Jacobi", SERIES[0]),
    "gs": ("Gauss-Seidel (red-black)", SERIES[1]),
    "sor": ("SOR (optimal ω)", SERIES[2]),
    "cg": ("Conjugate gradients", SERIES[3]),
}


# =============================================================================
# 4) Helper functions
# =============================================================================
def interior(g, a):
    return to_numpy(a)[g.interior]


# L1 error against the exact solution; singular problems are compared up to a constant
def l1_error(g, p, singular):
    x = interior(g, g.x_centres)
    e = interior(g, p) - p_exact(x)
    if singular:
        e -= e.mean()
    return np.abs(e).sum() * g.dx


# =============================================================================
# 5) Plots and studies
# =============================================================================
def plot_solutions():
    n = 16
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True, constrained_layout=True)
    xf = np.linspace(0.0, 1.0, 400)
    for ax, (name, bc) in zip(axes, BCS.items()):
        g = Grid1D(0.0, 1.0, n, n_ghost=1)
        p = interior(g, solve_poisson(cell_average(f_exact, g), g, bc).p)
        exact = p_exact(xf)
        if name == "Neumann | Neumann":  # defined up to a constant: compare at zero mean
            exact = exact - p_exact(interior(g, g.x_centres)).mean() + p.mean()
        plot_exact(ax, xf, exact)
        ax.plot(interior(g, g.x_centres), p, color=SERIES[0], ls="none", label="Finite volume, N = 16", **MARKER)
        ax.set_title(name, color=TEXT, loc="left", fontsize=11)
        ax.set_xlabel("x", color=TEXT)
        style_axes(ax)
    axes[0].set_ylabel("p", color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, labelcolor=TEXT)
    fig.suptitle("Poisson p'' = -π² sin(πx), exact p = sin(πx) + x/2 + 1/5 (Neumann | Neumann: zero mean)",
                 color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.savefig(OUT / "solution.png", dpi=150)
    plt.close(fig)


# L1 error vs N with the direct solver -> convergence.png/.csv
def convergence_study():
    ns = [16, 32, 64, 128, 256, 512]
    errors = {}
    for name, bc in BCS.items():
        errs = []
        for n in ns:
            g = Grid1D(0.0, 1.0, n, n_ghost=1)
            res = solve_poisson(cell_average(f_exact, g), g, bc)
            errs.append(l1_error(g, res.p, name == "Neumann | Neumann"))
        errors[name] = errs
    errs = []
    for n in ns:
        g = Grid1D(0.0, 1.0, n, n_ghost=1)
        res = solve_poisson(cell_average(lambda x: -4 * np.pi**2 * np.cos(2 * np.pi * x), g), g, PERIODIC)
        x = interior(g, g.x_centres)
        e = interior(g, res.p) - (np.cos(2 * np.pi * x) - np.cos(2 * np.pi * x).mean())
        errs.append(np.abs(e).sum() * g.dx)
    errors["Periodic (p = cos 2πx)"] = errs

    print("\nDiscretisation error (direct solver), L1")
    print(f"{'boundary conditions':26s}" + "".join(f"{'N=' + str(n):>11s}" for n in ns) + "   observed order")
    lines = ["bc," + ",".join(f"L1(N={n})" for n in ns)]
    for name, errs in errors.items():
        p = observed_order(ns, errs)
        print(f"{name:26s}" + "".join(f"{e:11.3e}" for e in errs) + "   " + " ".join(f"{q:5.2f}" for q in p))
        lines.append(f'"{name}",' + ",".join(f"{e:.6e}" for e in errs))
    (OUT / "convergence.csv").write_text("\n".join(lines) + "\n")

    # Dirichlet|Neumann and Neumann|Dirichlet coincide with Dirichlet|Dirichlet: plot three.
    shown = ["Dirichlet | Dirichlet", "Neumann | Neumann", "Periodic (p = cos 2πx)"]
    fig, ax = plt.subplots(figsize=(6.5, 5), constrained_layout=True)
    for name, color in zip(shown, SERIES):
        ax.loglog(ns, errors[name], color=color, label=name, **LINE, **MARKER)
    add_reference_slope(ax, ns, errors["Neumann | Neumann"][0] * 0.3, 2, "O(Δx²)")
    ax.set_xlabel("N (cells)", color=TEXT)
    ax.set_ylabel("L1 error", color=TEXT)
    ax.set_title("Poisson discretisation error\n(mixed Dirichlet/Neumann coincide with D | D, see CSV)",
                 color=TEXT, loc="left", fontsize=11)
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.minorticks_off()
    style_axes(ax)
    ax.legend(frameon=False, labelcolor=TEXT, loc="lower left")
    fig.savefig(OUT / "convergence.png", dpi=150)
    plt.close(fig)


# Iterations to a 1e-8 residual vs N for all iterative solvers -> iterations.png/.csv
def iteration_study():
    ns_for = {"jacobi": [16, 32, 64, 128], "gs": [16, 32, 64, 128],
              "sor": [16, 32, 64, 128, 256, 512], "cg": [16, 32, 64, 128, 256, 512]}
    bc = BCS["Dirichlet | Dirichlet"]
    counts = {}
    print(f"\nIterations to relative residual {TOL:g}, Dirichlet | Dirichlet")
    lines = ["solver,N,iterations,seconds"]
    for method, ns in ns_for.items():
        counts[method] = []
        for n in ns:
            g = Grid1D(0.0, 1.0, n, n_ghost=1)
            t0 = time.perf_counter()
            res = solve_poisson(cell_average(f_exact, g), g, bc, method, tol=TOL)
            dt = time.perf_counter() - t0
            counts[method].append(res.iterations)
            lines.append(f"{method},{n},{res.iterations},{dt:.4f}")
        print(f"  {SOLVERS[method][0]:26s}" + "  ".join(f"N={n}: {c}" for n, c in zip(ns, counts[method])))
    (OUT / "iterations.csv").write_text("\n".join(lines) + "\n")

    fig, ax = plt.subplots(figsize=(6.5, 5), constrained_layout=True)
    for method, ns in ns_for.items():
        label, color = SOLVERS[method]
        ax.loglog(ns, counts[method], color=color, label=label, **LINE, **MARKER)
    ns_all = ns_for["cg"]
    add_reference_slope(ax, ns_all, counts["jacobi"][0] * 1.8, -2, "∝ N²")
    add_reference_slope(ax, ns_all, counts["sor"][0] * 0.35, -1, "∝ N")
    ax.set_xlabel("N (cells)", color=TEXT)
    ax.set_ylabel(f"iterations to residual {TOL:g}", color=TEXT)
    ax.set_title("Iterative solvers, Dirichlet | Dirichlet", color=TEXT, loc="left", fontsize=11)
    ax.set_xticks(ns_all, [str(n) for n in ns_all])
    ax.minorticks_off()
    style_axes(ax)
    ax.legend(frameon=False, labelcolor=TEXT, loc="upper left")
    fig.savefig(OUT / "iterations.png", dpi=150)
    plt.close(fig)


# Residual history of all iterative solvers for N = 64 -> residuals.png
def residual_history():
    n = 64
    g = Grid1D(0.0, 1.0, n, n_ghost=1)
    f = cell_average(f_exact, g)
    fig, ax = plt.subplots(figsize=(6.5, 5), constrained_layout=True)
    for method, (label, color) in SOLVERS.items():
        res = solve_poisson(f, g, BCS["Dirichlet | Dirichlet"], method, tol=1e-12)
        ax.semilogy(np.arange(1, res.iterations + 1), res.residuals, color=color, label=label, **LINE)
    ax.set_xscale("log")
    ax.set_xlabel("iteration", color=TEXT)
    ax.set_ylabel("relative residual", color=TEXT)
    ax.set_title(f"Residual history, Dirichlet | Dirichlet, N = {n}", color=TEXT, loc="left", fontsize=11)
    style_axes(ax)
    ax.legend(frameon=False, labelcolor=TEXT, loc="lower left")
    fig.savefig(OUT / "residuals.png", dpi=150)
    plt.close(fig)


# =============================================================================
# 6) Run
# =============================================================================
if __name__ == "__main__":
    # Create output folder
    OUT.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # 1) Solutions for all boundary conditions
    # =========================================================================
    plot_solutions()


    # =========================================================================
    # 2) Convergence study (discretisation error)
    # =========================================================================
    convergence_study()


    # =========================================================================
    # 3) Iteration counts of the solvers
    # =========================================================================
    iteration_study()


    # =========================================================================
    # 4) Residual history
    # =========================================================================
    residual_history()

    print(f"\nFigures and tables written to {OUT}")
