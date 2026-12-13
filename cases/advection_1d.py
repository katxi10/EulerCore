"""Validation case 1D-1: linear advection of a Gaussian and a square pulse.

Advects both pulses over one period on [0, 1] (a = 1, t_end = 1) so the exact
solution equals the initial state, then

1. plots the profiles for all schemes at N = 100       -> profiles.png
2. runs a convergence study on a smooth Gaussian        -> convergence.png/.csv

Run from the repository root:

    .venv/bin/python cases/advection_1d.py

Output goes to output/advection_1d/ (git-ignored).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from eulercore.advection import solve_advection  # noqa: E402
from eulercore.analysis import l1_error, observed_order  # noqa: E402
from eulercore.backend import to_numpy  # noqa: E402
from eulercore.grid import Grid1D  # noqa: E402
from eulercore.initial_conditions import gaussian, square  # noqa: E402
from eulercore.plotting import EXACT, SERIES, TEXT, TEXT_2, style_axes  # noqa: E402


# =============================================================================
# 1) Settings
# =============================================================================
OUT = Path(__file__).resolve().parent.parent / "output" / "advection_1d"

# (label, scheme, limiter, integrator); colour slots in fixed order.
# Upwind uses forward Euler (the classic scheme, exact at CFL = 1); the others SSP-RK3.
SCHEMES = [
    ("Upwind (Euler)", "upwind", None, "euler"),
    ("Central", "central", None, "ssprk3"),
    ("QUICK", "quick", None, "ssprk3"),
    ("MUSCL minmod", "muscl", "minmod", "ssprk3"),
    ("MUSCL van Leer", "muscl", "vanleer", "ssprk3"),
]
COLORS = SERIES[:5]

CFL = 0.5
N_PROFILE = 100
NS = [50, 100, 200, 400, 800]

PROFILES = {
    "Gaussian (σ = 0.05)": lambda g: gaussian(g, 0.5, 0.05),
    "Square pulse (width 0.3)": lambda g: square(g, 0.5, 0.3),
}
SMOOTH = ("Gaussian (σ = 0.1)", lambda g: gaussian(g, 0.5, 0.1))


# =============================================================================
# 2) Helper functions
# =============================================================================
def run(n, profile, scheme, limiter, integrator):
    g = Grid1D(0.0, 1.0, n)
    phi0 = profile(g)
    phi, _ = solve_advection(phi0, g, 1.0, 1.0, CFL, scheme, limiter or "vanleer", integrator)
    return g, phi0, phi


# =============================================================================
# 3) Plots and studies
# =============================================================================
def plot_profiles():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for ax, (title, profile) in zip(axes, PROFILES.items()):
        for (label, scheme, limiter, integrator), color in zip(SCHEMES, COLORS):
            g, phi0, phi = run(N_PROFILE, profile, scheme, limiter, integrator)
            x = to_numpy(g.x_centres[g.interior])
            ax.plot(x, to_numpy(phi[g.interior]), color=color, lw=1.6,
                    solid_capstyle="round", label=label)
        ax.fill_between(x, to_numpy(phi0[g.interior]), color=EXACT, alpha=0.18,
                        lw=0, label="Exact", zorder=0)
        ax.plot(x, to_numpy(phi0[g.interior]), color=EXACT, lw=1.0, zorder=0)
        ax.set_title(title, color=TEXT, loc="left", fontsize=11)
        ax.set_xlabel("x", color=TEXT)
        ax.set_xlim(0.15, 0.85)
        style_axes(ax)
    axes[0].set_ylabel("φ (cell average)", color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=6, frameon=False,
               labelcolor=TEXT)
    fig.suptitle(f"Linear advection after one period, N = {N_PROFILE}, CFL = {CFL}",
                 color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.savefig(OUT / "profiles.png", dpi=150)
    plt.close(fig)


# L1 error vs N for all schemes on the smooth Gaussian -> convergence.png/.csv
def convergence_study():
    title, profile = SMOOTH
    errors = {}
    for label, scheme, limiter, integrator in SCHEMES:
        errs = []
        for n in NS:
            g, phi0, phi = run(n, profile, scheme, limiter, integrator)
            errs.append(l1_error(phi, phi0, g))
        errors[label] = errs

    # Table on stdout and as CSV.
    header = "scheme," + ",".join(f"L1(N={n})" for n in NS) + "," + ",".join(
        f"p({a}-{b})" for a, b in zip(NS[:-1], NS[1:]))
    lines = [header]
    print(f"\nConvergence, {title}, one period, CFL = {CFL}")
    print(f"{'scheme':16s}" + "".join(f"{'N=' + str(n):>11s}" for n in NS) + "   observed order")
    for label, errs in errors.items():
        p = observed_order(NS, errs)
        print(f"{label:16s}" + "".join(f"{e:11.3e}" for e in errs) + "   "
              + " ".join(f"{q:5.2f}" for q in p))
        lines.append(label + "," + ",".join(f"{e:.6e}" for e in errs) + ","
                     + ",".join(f"{q:.4f}" for q in p))
    (OUT / "convergence.csv").write_text("\n".join(lines) + "\n")

    fig, ax = plt.subplots(figsize=(6.5, 5), constrained_layout=True)
    ns = np.array(NS, dtype=float)
    for (label, errs), color in zip(errors.items(), COLORS):
        ax.loglog(ns, errs, color=color, lw=1.6, marker="o", ms=6,
                  markeredgecolor="white", markeredgewidth=1.2, label=label)
    # Reference slopes, anchored below the curves at the coarsest grid.
    e_min = min(min(e) for e in errors.values())
    for order, anchor, text in [(1, errors["Upwind (Euler)"][0] * 0.6, "O(Δx)"),
                                (2, errors["QUICK"][0] * 0.3, "O(Δx²)")]:
        ref = anchor * (ns / ns[0]) ** (-order)
        ax.loglog(ns, ref, color=TEXT_2, lw=0.9, ls=(0, (4, 3)))
        ax.annotate(text, (ns[-1], ref[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=TEXT_2, fontsize=10)
    ax.set_ylim(bottom=min(e_min, ref[-1]) * 0.5)
    ax.set_xlabel("N (cells)", color=TEXT)
    ax.set_ylabel("L1 error", color=TEXT)
    ax.set_title(f"Convergence, {title}, one period", color=TEXT, loc="left", fontsize=11)
    ax.set_xticks(NS, [str(n) for n in NS])
    ax.minorticks_off()
    style_axes(ax)
    ax.legend(frameon=False, labelcolor=TEXT, loc="lower left")
    fig.savefig(OUT / "convergence.png", dpi=150)
    plt.close(fig)


# =============================================================================
# 4) Run
# =============================================================================
if __name__ == "__main__":
    # Create output folder
    OUT.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # 1) Profiles of all schemes at N = 100
    # =========================================================================
    plot_profiles()


    # =========================================================================
    # 2) Convergence study on a smooth Gaussian
    # =========================================================================
    convergence_study()

    print(f"\nFigures and table written to {OUT}")
