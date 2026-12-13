"""Validation case 2D-1: MAC grid layout and discrete operators.

1. layout.png       where p, u and v live (interior and one ghost layer)
2. convergence.png  max error of gradient, divergence and Laplacian vs N  + convergence.csv
3. spectrum.png     Laplacian eigenvalues: MAC vs. collocated vs. exact -> checkerboard

Run from the repository root:

    .venv/bin/python cases/mac_operators_2d.py

Output goes to output/mac_operators_2d/ (git-ignored).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from eulercore.analysis import observed_order  # noqa: E402
from eulercore.backend import to_numpy, xp  # noqa: E402
from eulercore.grid import Grid2D  # noqa: E402
from eulercore.mac2d import divergence, gradient, laplacian  # noqa: E402
from eulercore.plotting import (  # noqa: E402
    EXACT,
    GRID,
    LINE,
    MARKER,
    SERIES,
    TEXT,
    TEXT_2,
    add_reference_slope,
    plot_exact,
    style_axes,
)


# =============================================================================
# 1) Settings
# =============================================================================
OUT = Path(__file__).resolve().parent.parent / "output" / "mac_operators_2d"
K = 2.0 * np.pi


# =============================================================================
# 2) Manufactured solution
# =============================================================================
def p_smooth(x, y):
    return np.sin(K * x) * np.cos(K * y) + 0.3 * np.cos(K * x + 0.5)


# Exact dp/dx of the manufactured solution
def dpdx(x, y):
    return K * np.cos(K * x) * np.cos(K * y) - 0.3 * K * np.sin(K * x + 0.5)


# Exact dp/dy of the manufactured solution
def dpdy(x, y):
    return -K * np.sin(K * x) * np.sin(K * y)


# Exact Laplacian of the manufactured solution
def lap_p(x, y):
    return -2 * K**2 * np.sin(K * x) * np.cos(K * y) - 0.3 * K**2 * np.cos(K * x + 0.5)


# Evaluate func at the (X, Y) positions of a grid location (cells, u-faces or v-faces)
def at(coords, func):
    X, Y = coords
    return xp.asarray(func(to_numpy(X), to_numpy(Y)))


# =============================================================================
# 3) Plots and studies
# =============================================================================
def plot_layout():
    g = Grid2D(0.0, 4.0, 4, 0.0, 3.0, 3, n_ghost=1)
    fig, ax = plt.subplots(figsize=(7.5, 6), constrained_layout=True)
    xf, yf = to_numpy(g.x.x_faces), to_numpy(g.y.x_faces)
    ax.axvspan(xf[0], xf[1], color=GRID, alpha=0.6, lw=0)
    ax.axvspan(xf[-2], xf[-1], color=GRID, alpha=0.6, lw=0)
    ax.axhspan(yf[0], yf[1], color=GRID, alpha=0.6, lw=0)
    ax.axhspan(yf[-2], yf[-1], color=GRID, alpha=0.6, lw=0)
    for x in xf:
        ax.axvline(x, color=TEXT_2, lw=0.6)
    for y in yf:
        ax.axhline(y, color=TEXT_2, lw=0.6)
    ax.plot([0, 4, 4, 0, 0], [0, 0, 3, 3, 0], color=TEXT, lw=2.0)  # physical boundary

    # Markers for one variable: filled inside the domain, open in the ghost layer
    def scatter(coords, interior, color, marker, label):
        X, Y = (to_numpy(c) for c in coords)
        mask = np.zeros(X.shape, bool)
        mask[interior] = True
        ax.plot(X[mask], Y[mask], ls="none", marker=marker, ms=9, color=color,
                markeredgecolor="white", markeredgewidth=1.2, label=label)
        ax.plot(X[~mask], Y[~mask], ls="none", marker=marker, ms=9, markerfacecolor="white",
                markeredgecolor=color, markeredgewidth=1.4)

    scatter(g.p_coords(), g.p_interior, SERIES[0], "s", "p (cell centres)")
    scatter(g.u_coords(), g.u_interior, SERIES[1], ">", "u (x-faces)")
    scatter(g.v_coords(), g.v_interior, SERIES[2], "^", "v (y-faces)")
    # label one cell: interior cell (i, j) = (1, 1) has array index (2, 2) with one ghost layer
    ax.annotate("p[i, j]", (1.5, 1.5), xytext=(8, 8), textcoords="offset points", color=TEXT, fontsize=10)
    ax.annotate("u[i, j]", (1.0, 1.5), xytext=(6, -16), textcoords="offset points", color=TEXT, fontsize=10)
    ax.annotate("u[i+1, j]", (2.0, 1.5), xytext=(6, -16), textcoords="offset points", color=TEXT, fontsize=10)
    ax.annotate("v[i, j]", (1.5, 1.0), xytext=(8, -14), textcoords="offset points", color=TEXT, fontsize=10)
    ax.annotate("v[i, j+1]", (1.5, 2.0), xytext=(8, 6), textcoords="offset points", color=TEXT, fontsize=10)
    ax.set_aspect("equal")
    ax.set_xticks(xf)
    ax.set_yticks(yf)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title("MAC grid, 4 × 3 cells, one ghost layer (shaded; hollow markers = ghost values)",
                 color=TEXT, loc="left", fontsize=11)
    fig.legend(loc="outside lower center", ncol=3, frameon=False, labelcolor=TEXT)
    fig.savefig(OUT / "layout.png", dpi=150)
    plt.close(fig)


# Max error of gradient, divergence and Laplacian vs N -> convergence.png/.csv
def convergence_study():
    ns = [16, 32, 64, 128, 256]
    names = ["gradient (faces)", "divergence (cells)", "Laplacian (cells)"]
    errs = {k: [] for k in names}
    for n in ns:
        g = Grid2D(0.0, 1.0, n, 0.0, 1.0, n, n_ghost=1)
        p = at(g.p_coords(), p_smooth)  # ghosts from the exact function
        gx, gy = gradient(p, g)
        ex_x, ex_y = at(g.u_coords(), dpdx), at(g.v_coords(), dpdy)
        errs[names[0]].append(max(np.abs(to_numpy(gx - ex_x)[g.u_interior]).max(),
                                  np.abs(to_numpy(gy - ex_y)[g.v_interior]).max()))
        lap_ex = at(g.p_coords(), lap_p)
        errs[names[1]].append(np.abs(to_numpy(divergence(ex_x, ex_y, g) - lap_ex)[g.p_interior]).max())
        errs[names[2]].append(np.abs(to_numpy(laplacian(p, g) - lap_ex)[g.p_interior]).max())

    print("\nMax error of the MAC operators, p = sin(2πx) cos(2πy) + 0.3 cos(2πx + 0.5)")
    print(f"{'operator':22s}" + "".join(f"{'N=' + str(n):>11s}" for n in ns) + "   observed order")
    lines = ["operator," + ",".join(f"Linf(N={n})" for n in ns)]
    for name, e in errs.items():
        print(f"{name:22s}" + "".join(f"{v:11.3e}" for v in e) + "   "
              + " ".join(f"{q:5.2f}" for q in observed_order(ns, e)))
        lines.append(f'"{name}",' + ",".join(f"{v:.6e}" for v in e))
    (OUT / "convergence.csv").write_text("\n".join(lines) + "\n")

    fig, ax = plt.subplots(figsize=(6.5, 5), constrained_layout=True)
    for (name, e), color in zip(errs.items(), SERIES):
        ax.loglog(ns, e, color=color, label=name, **LINE, **MARKER)
    add_reference_slope(ax, ns, errs[names[0]][0] * 0.3, 2, "O(h²)")
    ax.set_xlabel("N (cells per direction)", color=TEXT)
    ax.set_ylabel("max error", color=TEXT)
    ax.set_title("MAC operators on a smooth periodic field", color=TEXT, loc="left", fontsize=11)
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.minorticks_off()
    style_axes(ax)
    ax.legend(frameon=False, labelcolor=TEXT, loc="lower left")
    fig.savefig(OUT / "convergence.png", dpi=150)
    plt.close(fig)


# Laplacian eigenvalues: MAC vs. collocated vs. exact -> spectrum.png
def plot_spectrum():
    theta = np.linspace(0.0, np.pi, 400)  # k h
    fig, ax = plt.subplots(figsize=(6.5, 4.6), constrained_layout=True)
    plot_exact(ax, theta, theta**2, label="exact  k²h²")
    ax.plot(theta, 4.0 * np.sin(theta / 2) ** 2, color=SERIES[0], label="MAC  4 sin²(kh/2)", **LINE)
    ax.plot(theta, np.sin(theta) ** 2, color=SERIES[1], label="collocated  sin²(kh)", **LINE)
    ax.plot([np.pi], [0.0], ls="none", color=SERIES[1], **MARKER)
    ax.annotate("checkerboard: invisible\nto the collocated operator", (np.pi, 0.0), xytext=(-150, 40),
                textcoords="offset points", color=TEXT_2, fontsize=9,
                arrowprops={"arrowstyle": "-", "color": EXACT, "lw": 0.8})
    ax.set_xlim(0, np.pi * 1.02)
    ax.set_ylim(0, 6)
    ax.set_xticks([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi], ["0", "π/4", "π/2", "3π/4", "π"])
    ax.set_xlabel("kh (wavenumber × grid spacing)", color=TEXT)
    ax.set_ylabel("−λ h²  (1D Laplacian eigenvalue)", color=TEXT)
    ax.set_title("Why staggering: eigenvalues of D·G per direction", color=TEXT, loc="left", fontsize=11)
    style_axes(ax)
    ax.legend(frameon=False, labelcolor=TEXT, loc="upper left")
    fig.savefig(OUT / "spectrum.png", dpi=150)
    plt.close(fig)


# =============================================================================
# 4) Run
# =============================================================================
if __name__ == "__main__":
    # Create output folder
    OUT.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # 1) Sketch of the staggered grid layout
    # =========================================================================
    plot_layout()


    # =========================================================================
    # 2) Convergence study of D, G and L
    # =========================================================================
    convergence_study()


    # =========================================================================
    # 3) Laplacian eigenvalues: MAC vs. collocated (checkerboard)
    # =========================================================================
    plot_spectrum()

    print(f"\nFigures and table written to {OUT}")
