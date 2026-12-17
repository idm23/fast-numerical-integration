"""Figures for one catalog problem, and the speedup summary."""

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from fast_numerical_integration.comparison.runs import BENCH_RTOL, DETAIL_RTOL, METHODS, ProblemResult
from fast_numerical_integration.comparison.style import (
    CATEGORICAL,
    ENGINE_LABEL,
    ENGINE_STYLE,
    ENGINES,
    INK,
    INK_2,
    SEQUENTIAL,
    overlay,
)
from fast_numerical_integration.problems import classics, problem
from fast_numerical_integration.types import FloatArray

if TYPE_CHECKING:
    pass




def _plot_solution(ax: Axes, p: problem.Problem, tq: FloatArray, ref: FloatArray) -> None:
    labels = p.labels or tuple(f"y{i + 1}" for i in range(p.n))
    opts = dict(p.plot_opts)
    bodies = opts.get("bodies", [])
    scale = opts.get("scale", (1.0,) * p.n)
    if p.plot == "orbit":
        for k, (i, j) in enumerate(p.plot_pairs):
            c = CATEGORICAL[k % len(CATEGORICAL)]
            lab = labels[k] if p.labels and k < len(p.labels) else None
            ax.plot(ref[i], ref[j], color=c, linewidth=1.0, label=lab)
            ax.plot(ref[i, 0], ref[j, 0], "o", color=c, markersize=4)
        if opts.get("sun"):
            ax.plot(0, 0, marker="*", color=INK_2, markersize=9, linestyle="none")
        for bx, by, name in bodies if isinstance(bodies, list) else []:
            ax.plot(bx, by, "o", color=INK_2, markersize=5)
            ax.annotate(name, (bx, by), textcoords="offset points", xytext=(4, 4), color=INK_2, fontsize=8)
        ax.set_aspect("equal", adjustable="datalim")
        i, j = p.plot_pairs[0]
        ax.set_xlabel(f"y[{i}]")
        ax.set_ylabel(f"y[{j}]")
        if p.labels:
            ax.legend(loc="best", ncol=2 if len(p.plot_pairs) > 4 else 1)
    elif p.plot == "phase":
        i, j = p.plot_pairs[0]
        ax.plot(ref[i], ref[j], color=CATEGORICAL[0], linewidth=1.0)
        ax.plot(ref[i, 0], ref[j, 0], "o", color=CATEGORICAL[0], markersize=5)
        ax.annotate("start", (ref[i, 0], ref[j, 0]), textcoords="offset points", xytext=(5, 5),
                    color=INK_2, fontsize=8)
        ax.set_xlabel(labels[i])
        ax.set_ylabel(labels[j])
        if opts.get("symlog_y"):
            ax.set_yscale("symlog", linthresh=1.0)
    elif p.plot == "heatmap" or p.n > len(CATEGORICAL):
        from matplotlib.colors import LogNorm

        # |y_i| spans many decades (C4 ends at 1e-14): log colour scale, one hue.
        mag = np.maximum(np.abs(ref), 1e-16)
        im = ax.imshow(mag, aspect="auto", origin="lower", cmap=SEQUENTIAL,
                       norm=LogNorm(vmin=max(mag.min(), 1e-12), vmax=mag.max()),
                       extent=(tq[0], tq[-1], 0.5, p.n + 0.5), interpolation="nearest")
        plt.colorbar(im, ax=ax, label="|y_i| (log)", fraction=0.046, pad=0.02)
        ax.set_xlabel("t")
        ax.set_ylabel("component i")
        ax.grid(False)
    else:
        factors = scale if isinstance(scale, tuple) else (1.0,) * p.n
        for k in range(p.n):
            ax.plot(tq, ref[k] * factors[k], color=CATEGORICAL[k % len(CATEGORICAL)], label=labels[k])
        if opts.get("logy"):
            ax.set_yscale("log")
        ax.set_xlabel("t")
        ax.set_ylabel("y")
        if p.n > 1:
            ax.legend(loc="best")
    ax.set_title("Solution (reference)")


def _plot_detail(ax: Axes, p: problem.Problem, res: ProblemResult) -> None:
    if p.group == "stability":
        for engine in ("scipy", "cython"):
            d = res.detail[engine]
            overlay(ax, engine, d.h_t, d.h)
        ax.set_yscale("log")
        ax.set_xlabel("t")
        ax.set_ylabel("accepted step size h")
        ax.set_title(f"Step size (DOP853, rtol={DETAIL_RTOL:g})")
        if p.name == "linear_stiff":
            x_star = 6.394  # DOP853 real stability boundary (tests/stability)
            ax.axhline(x_star / abs(classics.LINEAR_STIFF_LAMBDA), color=INK_2, linewidth=0.8, linestyle=":")
            ax.annotate("stability limit 6.39/|λ|", (0.02, x_star / abs(classics.LINEAR_STIFF_LAMBDA)),
                        xycoords=("axes fraction", "data"), textcoords="offset points", xytext=(0, 4),
                        color=INK_2, fontsize=8)
    elif p.group == "long_time" and p.invariants:
        for engine in ("scipy", "cython"):
            d = res.detail[engine]
            if d.inv is not None:
                overlay(ax, engine, d.t[1:], np.maximum(d.inv[1:], 1e-17))
        ax.set_yscale("log")
        ax.set_xlabel("t")
        ax.set_ylabel("relative drift")
        ax.set_title(f"Conserved quantity: {res.detail['cython'].inv_name} (DOP853, rtol={DETAIL_RTOL:g})")
    else:
        for engine in ("scipy", "cython"):
            d = res.detail[engine]
            overlay(ax, engine, d.t[1:], np.maximum(d.err[1:], 1e-17))
        ax.set_yscale("log")
        ax.set_xlabel("t")
        ax.set_ylabel("max |y - y_ref| / max |y_ref|")
        ax.set_title(f"Error along the trajectory (DOP853, rtol={DETAIL_RTOL:g})")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="best")


def _plot_work_precision(ax: Axes, res: ProblemResult) -> None:
    for engine in ("cython", "scipy"):
        pts = res.sweep[engine]
        st = ENGINE_STYLE[engine]
        t = np.array([q.time for q in pts]) * 1e3
        e = np.maximum(np.array([q.err for q in pts]), 1e-17)
        ax.plot(t, e, color=st.color, linestyle=st.linestyle, marker=st.marker, label=ENGINE_LABEL[engine])
    # Selective labels: the tolerance at each end of the cython curve.
    pts = res.sweep["cython"]
    for q in (pts[0], pts[-1]):
        ax.annotate(f"rtol {q.rtol:.0e}", (q.time * 1e3, max(q.err, 1e-17)), textcoords="offset points",
                    xytext=(6, -2), color=INK_2, fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("wall time (ms)")
    ax.set_ylabel("error")
    ax.set_title("Work-precision (DOP853)")
    ax.legend(loc="best")


def _plot_timing_bars(ax: Axes, res: ProblemResult) -> None:
    engines = [e for e in ENGINES if (e, "DOP853") in res.bench]
    x = np.arange(len(METHODS))
    width = 0.8 / len(engines)
    for k, engine in enumerate(engines):
        times = [res.bench[(engine, m)].time * 1e3 for m in METHODS]
        ax.bar(x + (k - (len(engines) - 1) / 2) * width, times, width * 0.92,
               color=ENGINE_STYLE[engine].color, label=ENGINE_LABEL[engine])
    for i, m in enumerate(METHODS):
        speedup = res.bench[("scipy", m)].time / res.bench[("cython", m)].time
        top = max(res.bench[(e, m)].time for e in engines) * 1e3
        ax.annotate(f"{speedup:,.0f}\u00d7 faster", (x[i], top), textcoords="offset points", xytext=(0, 3),
                    ha="center", color=INK, fontsize=8)
    ax.set_xticks(x, METHODS)
    ax.set_yscale("log")
    ax.set_ylabel("wall time (ms, log)")
    ax.set_title(f"Wall time at rtol={BENCH_RTOL:g}")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(engines), fontsize=7)
    ax.margins(y=0.25)


def plot_problem(res: ProblemResult, path: Path) -> None:
    """Draw one problem's four panels: solution, error, work against precision, timings.

    Parameters
    ----------
    res : ProblemResult
        The problem's measurements.
    path : Path
        Where the figure is written.

    Raises
    ------
    ValueError
        If the problem has no reference solution.
    """
    p = res.problem
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
    if res.reference is None:
        raise ValueError(f"no reference solution for {p.name}")
    tq, ref = res.reference
    _plot_solution(axes[0, 0], p, tq, ref)
    _plot_detail(axes[0, 1], p, res)
    _plot_work_precision(axes[1, 0], res)
    _plot_timing_bars(axes[1, 1], res)
    fig.suptitle(f"{p.name}: {p.title}", fontsize=12, fontweight="bold", x=0.01, ha="left")
    note = (f"{p.n} state variables · t ∈ [{p.t_span[0]:g}, {p.t_span[1]:.4g}] · "
            f"reference: {p.ref_source or 'DOP853 at rtol 1e-13'}")
    fig.text(0.01, 0.945, note, color=INK_2, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_summary(results: Sequence[ProblemResult], path: Path) -> None:
    """Draw the speedup over SciPy of every problem.

    Parameters
    ----------
    results : Sequence[ProblemResult]
        The problems' measurements.
    path : Path
        Where the figure is written.
    """
    names = [r.problem.name for r in results]
    vs_numpy = np.array([r.bench[("scipy", "DOP853")].time / r.bench[("cython", "DOP853")].time
                         for r in results])
    has_compiled = all(("scipy + compiled RHS", "DOP853") in r.bench for r in results)
    order = np.argsort(vs_numpy)
    n_panels = 2 if has_compiled else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(5.2 * n_panels + 1, 0.24 * len(results) + 1.6),
                             sharey=True, squeeze=False)
    panels = [("vs SciPy with NumPy RHS (end-to-end)", vs_numpy)]
    if has_compiled:
        vs_comp = np.array([r.bench[("scipy + compiled RHS", "DOP853")].time
                            / r.bench[("cython", "DOP853")].time for r in results])
        panels.append(("vs SciPy calling the same compiled RHS (integrator only)", vs_comp))
    for ax, (title, vals) in zip(axes[0], panels, strict=True):
        y = np.arange(len(results))
        ax.barh(y, vals[order], height=0.72, color=CATEGORICAL[0])
        for yi, v in zip(y, vals[order], strict=True):
            ax.annotate(f"{v:,.0f}\u00d7", (v, yi), textcoords="offset points", xytext=(3, -3), fontsize=7, color=INK)
        ax.set_xscale("log")
        ax.set_title(title)
        ax.set_xlabel("speedup of Cython DOP853 (log)")
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.15)
    axes[0, 0].set_yticks(np.arange(len(results)), [names[i] for i in order])
    fig.suptitle(f"Speedup per problem (DOP853, rtol={BENCH_RTOL:g}, best of several runs)",
                 fontsize=12, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
