"""Colours, line styles and Matplotlib defaults shared by the suite's figures."""

from typing import NamedTuple

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from fast_numerical_integration.types import FloatArray

# The reference palette from the dataviz skill (validated in light mode).
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
# Categorical slots in fixed order. The first three (blue, orange, aqua) pass
# the all-pairs CVD and normal-vision checks, so they encode the three engines.
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQUENTIAL = "Blues"


class Style(NamedTuple):
    color: str
    linestyle: str
    marker: str


ENGINES = ("cython", "scipy", "scipy + compiled RHS")
ENGINE_STYLE = {
    "cython": Style(CATEGORICAL[0], "-", "o"),
    "scipy": Style(CATEGORICAL[1], "-", "s"),
    # Aqua is < 3:1 on the light surface: dashed line + legend label as relief.
    "scipy + compiled RHS": Style(CATEGORICAL[2], "--", "^"),
}
ENGINE_LABEL = {
    "cython": "Cython (native RHS)",
    "scipy": "SciPy (NumPy RHS)",
    "scipy + compiled RHS": "SciPy (compiled RHS)",
}


def overlay(ax: Axes, engine: str, x: FloatArray, y: FloatArray) -> None:
    """Draw one engine's curve so that coincident curves stay visible.

    SciPy is a wide halo underneath and Cython a thin core on top (the legend explains
    the encoding).

    Parameters
    ----------
    ax : Axes
        Axes to draw on.
    engine : str
        One of :data:`ENGINES`.
    x : FloatArray
        Abscissas.
    y : FloatArray
        Ordinates.
    """
    st = ENGINE_STYLE[engine]
    if engine == "cython":
        ax.plot(x, y, color=st.color, linestyle=st.linestyle, linewidth=1.1, zorder=3,
                label=ENGINE_LABEL[engine])
    else:
        ax.plot(x, y, color=st.color, linestyle=st.linestyle, linewidth=3.4, alpha=0.55, zorder=2,
                solid_capstyle="round", label=ENGINE_LABEL[engine])


def apply_style() -> None:
    """Set Matplotlib's defaults for the suite's figures."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlecolor": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.5, "lines.markersize": 5, "axes.axisbelow": True,
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "legend.frameon": False, "legend.fontsize": 8,
    })


EVENT_RUN_STYLE = {
    "scipy": ENGINE_STYLE["scipy"],
    "cython + Python events": Style(CATEGORICAL[2], "--", "^"),
    "cython + native events": ENGINE_STYLE["cython"],
}
