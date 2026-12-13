"""Shared matplotlib styling for validation cases.

Categorical colours in fixed slot order (validated palette); text and axes in
neutral greys, never in series colours.
"""


# =============================================================================
# 1) Colours and line styles
# =============================================================================
SERIES = [
    "#257de0",  # 1 blue
    "#f47230",  # 2 orange
    "#00b894",  # 3 aqua
    "#f2a600",  # 4 yellow
    "#ee7fac",  # 5 magenta
    "#008a17",  # 6 green
    "#6a4ce2",  # 7 violet
    "#ec4647",  # 8 red
]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"
EXACT = "#9c9c9c"

LINE = {"lw": 1.6, "solid_capstyle": "round"}
MARKER = {"marker": "o", "ms": 6, "markeredgecolor": "white", "markeredgewidth": 1.2}


# =============================================================================
# 2) Axes helpers
# =============================================================================
# Recessive solid grid, no top/right spines, grey axes, dark tick labels.
def style_axes(ax):
    ax.grid(True, color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT)


# Exact solution as a thick light-grey line behind the numerical results.
def plot_exact(ax, x, y, label="Exact"):
    ax.plot(x, y, color=EXACT, lw=3.5, alpha=0.6, label=label, zorder=0, solid_capstyle="round")


# Dashed reference line e = anchor * (n / n0)^-order, labelled at the right end.
def add_reference_slope(ax, ns, anchor, order, text):
    ref = [anchor * (n / ns[0]) ** (-order) for n in ns]
    ax.loglog(ns, ref, color=TEXT_2, lw=0.9, ls=(0, (4, 3)))
    ax.annotate(text, (ns[-1], ref[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", color=TEXT_2, fontsize=10)
    return ref


__all__ = ["SERIES", "TEXT", "TEXT_2", "GRID", "EXACT", "LINE", "MARKER",
           "style_axes", "plot_exact", "add_reference_slope"]
