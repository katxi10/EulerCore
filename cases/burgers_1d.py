"""Validation case 1D-2: inviscid Burgers equation.

1. sine.png         u0 = 0.5 + sin(2 pi x): steepening, breaking, moving shock
2. riemann.png      Riemann problems: shock, transonic rarefaction, stationary shock
3. conservation.png conservative vs. non-conservative form: shock speed
4. convergence.png/.csv  L1 convergence before breaking (t = t_b / 2)

Run from the repository root:

    .venv/bin/python cases/burgers_1d.py

Output goes to output/burgers_1d/ (git-ignored).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from eulercore import burgers_exact as ex  # noqa: E402
from eulercore.analysis import l1_error, observed_order  # noqa: E402
from eulercore.backend import to_numpy  # noqa: E402
from eulercore.boundary import fill_transmissive  # noqa: E402
from eulercore.burgers import solve_burgers  # noqa: E402
from eulercore.grid import Grid1D  # noqa: E402
from eulercore.plotting import (  # noqa: E402
    LINE,
    MARKER,
    SERIES,
    TEXT,
    add_reference_slope,
    plot_exact,
    style_axes,
)


# =============================================================================
# 1) Settings
# =============================================================================
OUT = Path(__file__).resolve().parent.parent / "output" / "burgers_1d"
CFL = 0.5
MEAN = 0.5
T_B = ex.breaking_time()

# One colour per method across all figures: (label, flux, scheme, limiter, colour)
METHODS = {
    "godunov1": ("Godunov, 1st order", "godunov", "upwind", "vanleer", SERIES[0]),
    "rusanov1": ("Rusanov, 1st order", "rusanov", "upwind", "vanleer", SERIES[1]),
    "roe1": ("Roe (no entropy fix), 1st order", "roe", "upwind", "vanleer", SERIES[2]),
    "godunov_vl": ("Godunov, MUSCL van Leer", "godunov", "muscl", "vanleer", SERIES[3]),
    "godunov_mm": ("Godunov, MUSCL minmod", "godunov", "muscl", "minmod", SERIES[4]),
    "rusanov_vl": ("Rusanov, MUSCL van Leer", "rusanov", "muscl", "vanleer", SERIES[5]),
}
NONCONS_COLOR = SERIES[6]


# =============================================================================
# 2) Helper functions
# =============================================================================
def interior(g, a):
    return to_numpy(a[g.interior])


# Shared legend, title, file name and close for the Burgers figures
def finish(fig, axes, name, title, ncol):
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=ncol, frameon=False, labelcolor=TEXT)
    fig.suptitle(title, color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


# =============================================================================
# 3) Plots and studies
# =============================================================================
def plot_sine():
    n = 64
    times = [0.5 * T_B, T_B, 2.0 * T_B]
    keys = ["godunov1", "rusanov1", "godunov_vl"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True, constrained_layout=True)
    for ax, t in zip(axes, times):
        g = Grid1D(0.0, 1.0, n)
        x = to_numpy(g.x_centres[g.interior])
        plot_exact(ax, x, interior(g, ex.sine_wave(g, t, mean=MEAN)))
        for key in keys:
            label, flux, scheme, lim, color = METHODS[key]
            u, _ = solve_burgers(ex.sine_wave(g, 0.0, mean=MEAN), g, t, CFL, flux, scheme, lim)
            ax.plot(x, interior(g, u), color=color, label=label, **LINE)
        ax.set_title(f"t = {t / T_B:.1f} t_b", color=TEXT, loc="left", fontsize=11)
        ax.set_xlabel("x", color=TEXT)
        style_axes(ax)
    axes[0].set_ylabel("u (cell average)", color=TEXT)
    finish(fig, axes, "sine.png",
           f"Burgers, u0 = 0.5 + sin(2πx), N = {n}, breaking time t_b = 1/(2π)", ncol=4)


# Riemann problems: shock, transonic rarefaction, stationary shock -> riemann.png
def plot_riemann():
    n, t, x0 = 100, 0.3, 0.5
    cases = [
        ("Shock 1 | 0 (s = 0.5)", 1.0, 0.0),
        ("Transonic rarefaction -1 | 1", -1.0, 1.0),
        ("Stationary shock 1 | -1 (s = 0)", 1.0, -1.0),
    ]
    keys = ["godunov1", "rusanov1", "roe1"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    for ax, (title, uL, uR) in zip(axes, cases):
        g = Grid1D(0.0, 1.0, n)
        x = to_numpy(g.x_centres[g.interior])
        plot_exact(ax, x, interior(g, ex.riemann(g, uL, uR, x0, t)))
        for key in keys:
            label, flux, scheme, lim, color = METHODS[key]
            u, _ = solve_burgers(ex.riemann(g, uL, uR, x0, 0.0), g, t, CFL, flux, scheme, lim,
                                 bc=fill_transmissive)
            # Roe = Godunov for shocks: draw Roe dashed so both stay visible.
            dash = {"ls": (0, (5, 3))} if key == "roe1" else {}
            ax.plot(x, interior(g, u), color=color, label=label, **LINE, **dash)
        ax.set_title(title, color=TEXT, loc="left", fontsize=11)
        ax.set_xlabel("x", color=TEXT)
        ax.set_xlim(0.2, 0.9)
        style_axes(ax)
    axes[0].set_ylabel("u (cell average)", color=TEXT)
    finish(fig, axes, "riemann.png", f"Burgers Riemann problems, N = {n}, t = {t}", ncol=4)


# Conservative vs. non-conservative form: wrong shock speed -> conservation.png
def plot_conservation():
    n, t, x0 = 200, 0.3, 0.5
    cases = [("Shock 1 | 0", 1.0, 0.0), ("Shock 2 | 1", 2.0, 1.0)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for ax, (title, uL, uR) in zip(axes, cases):
        g = Grid1D(0.0, 1.0, n)
        x = to_numpy(g.x_centres[g.interior])
        u0 = ex.riemann(g, uL, uR, x0, 0.0)
        plot_exact(ax, x, interior(g, ex.riemann(g, uL, uR, x0, t)))
        uc, _ = solve_burgers(u0, g, t, CFL, "godunov", "upwind", integrator="euler", bc=fill_transmissive)
        un, _ = solve_burgers(u0, g, t, CFL, integrator="euler", bc=fill_transmissive, conservative=False)
        ax.plot(x, interior(g, uc), color=METHODS["godunov1"][4],
                label="Conservative, d(u²/2)/dx (Godunov)", **LINE)
        ax.plot(x, interior(g, un), color=NONCONS_COLOR, label="Non-conservative, u du/dx (upwind)", **LINE)
        s = ex.riemann_shock_speed(uL, uR)
        ax.set_title(f"{title}: exact shock at x = {x0 + s * t:.2f}", color=TEXT, loc="left", fontsize=11)
        ax.set_xlabel("x", color=TEXT)
        ax.set_xlim(0.3, 1.0)
        style_axes(ax)
    axes[0].set_ylabel("u (cell average)", color=TEXT)
    finish(fig, axes, "conservation.png",
           f"Conservative vs. non-conservative form, N = {n}, t = {t}, forward Euler", ncol=3)


# L1 convergence before breaking (t = t_b / 2) -> convergence.png/.csv
def convergence_study():
    ns = [50, 100, 200, 400, 800]
    t = 0.5 * T_B
    keys = ["godunov1", "rusanov1", "godunov_mm", "godunov_vl", "rusanov_vl"]
    errors = {}
    for key in keys:
        label, flux, scheme, lim, _ = METHODS[key]
        errs = []
        for n in ns:
            g = Grid1D(0.0, 1.0, n)
            u, _ = solve_burgers(ex.sine_wave(g, 0.0, mean=MEAN), g, t, CFL, flux, scheme, lim)
            errs.append(l1_error(u, ex.sine_wave(g, t, mean=MEAN), g))
        errors[key] = errs

    print(f"\nConvergence before breaking, t = t_b/2, u0 = 0.5 + sin(2πx), CFL = {CFL}")
    print(f"{'method':32s}" + "".join(f"{'N=' + str(n):>11s}" for n in ns) + "   observed order")
    lines = ["method," + ",".join(f"L1(N={n})" for n in ns) + ","
             + ",".join(f"p({a}-{b})" for a, b in zip(ns[:-1], ns[1:]))]
    for key, errs in errors.items():
        label = METHODS[key][0]
        p = observed_order(ns, errs)
        print(f"{label:32s}" + "".join(f"{e:11.3e}" for e in errs) + "   " + " ".join(f"{q:5.2f}" for q in p))
        lines.append(f'"{label}",' + ",".join(f"{e:.6e}" for e in errs) + "," + ",".join(f"{q:.4f}" for q in p))
    (OUT / "convergence.csv").write_text("\n".join(lines) + "\n")

    fig, ax = plt.subplots(figsize=(6.5, 5), constrained_layout=True)
    # Rusanov coincides with Godunov here (smooth data: uL ~ uR, fluxes differ by
    # O(|uR - uL|)); it stays in the table but is left out of the plot.
    for key in ["godunov1", "godunov_mm", "godunov_vl"]:
        label, *_, color = METHODS[key]
        ax.loglog(ns, errors[key], color=color, label=label, **LINE, **MARKER)
    add_reference_slope(ax, ns, errors["godunov1"][0] * 0.55, 1, "O(Δx)")
    add_reference_slope(ax, ns, errors["godunov_vl"][0] * 0.35, 2, "O(Δx²)")
    ax.set_xlabel("N (cells)", color=TEXT)
    ax.set_ylabel("L1 error", color=TEXT)
    ax.set_title("Convergence before breaking, t = t_b/2\n(Rusanov within 2 % of Godunov, see CSV)",
                 color=TEXT, loc="left", fontsize=11)
    ax.set_xticks(ns, [str(n) for n in ns])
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
    # 1) Sine wave before and after breaking
    # =========================================================================
    plot_sine()


    # =========================================================================
    # 2) Riemann problems (shock and rarefaction)
    # =========================================================================
    plot_riemann()


    # =========================================================================
    # 3) Conservative vs. non-conservative form
    # =========================================================================
    plot_conservation()


    # =========================================================================
    # 4) Convergence study before breaking
    # =========================================================================
    convergence_study()

    print(f"\nFigures and table written to {OUT}")
