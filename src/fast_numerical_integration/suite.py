"""Benchmark and visualize every catalog problem and event scenario: ``fni-suite``.

For each problem in :mod:`fast_numerical_integration.problems.catalog` this:

1. times RK23 / RK45 / DOP853 with three engines:

   - ``cython``: our engine with the native RHS;
   - ``scipy``: :func:`scipy.integrate.solve_ivp` with the NumPy RHS (typical usage);
   - ``scipy + compiled RHS``: SciPy calling the same native RHS object, which
     isolates the integrator's own overhead;

2. sweeps DOP853 over tolerances (work-precision: accuracy vs wall time);
3. records error vs time (or conserved-quantity drift, or step size, by group);
4. writes one figure per problem, one per event scenario, summary figures, and
   Markdown / CSV tables to ``outputs/suite/``.

Run ``uv run fni-suite`` (all problems; a few minutes, mostly SciPy's time)
or ``uv run fni-suite --problems D5 arenstorf --quick``.
"""

import argparse
import csv
import logging
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple, TypeAlias, TypeVar

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from scipy.integrate import solve_ivp as scipy_solve_ivp

from fast_numerical_integration.integrators import MethodName, solve_ivp
from fast_numerical_integration.problems import catalog, events
from fast_numerical_integration.results import DenseSolveSuccess, SolveResult
from fast_numerical_integration.testing import (
    ScipyResult,
    dense_output,
    event_states,
    event_times,
    scipy_status,
)
from fast_numerical_integration.types import FloatArray

logger = logging.getLogger(__name__)
R = TypeVar("R")

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = _REPO_ROOT / "outputs" / "suite"

METHODS: tuple[MethodName, ...] = ("RK23", "RK45", "DOP853")
BENCH_RTOL = 1e-6
SWEEP_RTOLS = (1e-4, 1e-6, 1e-8, 1e-10, 1e-12)
DETAIL_RTOL = 1e-8


def _atol(rtol: float) -> float:
    return rtol * 1e-3


# =============================================================================
# Visual style (reference palette from the dataviz skill; validated light mode)
# =============================================================================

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


def _overlay(ax: Axes, engine: str, x: FloatArray, y: FloatArray) -> None:
    """Draw engines so coincident curves stay visible: SciPy as a wide halo
    underneath, Cython as a thin core on top (legend explains the encoding)."""
    st = ENGINE_STYLE[engine]
    if engine == "cython":
        ax.plot(x, y, color=st.color, linestyle=st.linestyle, linewidth=1.1, zorder=3,
                label=ENGINE_LABEL[engine])
    else:
        ax.plot(x, y, color=st.color, linestyle=st.linestyle, linewidth=3.4, alpha=0.55, zorder=2,
                solid_capstyle="round", label=ENGINE_LABEL[engine])


def _style() -> None:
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


# =============================================================================
# Running and timing
# =============================================================================

def time_call(fn: Callable[[], R], budget: float = 0.4, max_reps: int = 7) -> tuple[float, R]:
    """Best-of-N wall time (seconds) within a time budget, plus the last result."""
    t0 = time.perf_counter()
    result = fn()
    best = time.perf_counter() - t0
    spent = best
    reps = 1
    while spent < budget and reps < max_reps:
        t0 = time.perf_counter()
        result = fn()
        dt = time.perf_counter() - t0
        best = min(best, dt)
        spent += dt
        reps += 1
    return best, result


#: A ``solve_ivp`` result: ours, or SciPy's.
Solution: TypeAlias = SolveResult | ScipyResult


def _engine_call(engine: str, p: catalog.Problem, method: MethodName, rtol: float, *,
                 t_eval: FloatArray | None = None, dense_output: bool = False) -> Callable[[], Solution]:
    atol = _atol(rtol)
    if engine == "cython":
        nat = p.native()
        return lambda: solve_ivp(nat, p.t_span, p.y0, method=method, rtol=rtol, atol=atol, t_eval=t_eval,
                                 dense_output=dense_output)
    fun = p.rhs if engine == "scipy" else p.native()
    return lambda: scipy_solve_ivp(fun, p.t_span, p.y0, method=method, rtol=rtol, atol=atol, t_eval=t_eval,
                                   dense_output=dense_output)


def _accuracy(p: catalog.Problem, sol: Solution) -> float:
    """End-point error (relative), or for blow-up problems the error at t = 0.9."""
    if p.expect_failure and p.exact is not None:
        idx = int(np.argmin(np.abs(sol.t - 0.9)))
        exact = p.exact(sol.t[idx:idx + 1])[:, 0]
        return float(np.max(np.abs(sol.y[:, idx] - exact)) / np.max(np.abs(exact)))
    return catalog.end_error(p, sol.y[:, -1])


def _t_eval_for(p: catalog.Problem) -> FloatArray | None:
    # Blow-up runs fail by design; include t = 0.9 in the output for accuracy.
    return np.array([0.0, 0.9]) if p.expect_failure else None


class Bench(NamedTuple):
    time: float
    nfev: int
    status: int
    err: float


class SweepPoint(NamedTuple):
    rtol: float
    time: float
    err: float
    nfev: int


@dataclass
class Detail:
    """A detailed DOP853 run: the error along the trajectory, steps and an invariant's drift."""

    t: FloatArray
    err: FloatArray
    h_t: FloatArray
    h: FloatArray
    inv_name: str = ""
    inv: FloatArray | None = None


@dataclass
class ProblemResult:
    problem: catalog.Problem
    bench: dict[tuple[str, str], Bench] = field(default_factory=dict)
    sweep: dict[str, list[SweepPoint]] = field(default_factory=dict)
    detail: dict[str, Detail] = field(default_factory=dict)
    reference: tuple[FloatArray, FloatArray] | None = None              # (tq, yq) for the solution panel


def run_problem(p: catalog.Problem, quick: bool = False) -> ProblemResult:
    res = ProblemResult(p)
    engines = ENGINES if not quick else ("cython", "scipy")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # overflow in rejected stiff trial steps
        for method in METHODS:
            for engine in engines:
                t, sol = time_call(_engine_call(engine, p, method, BENCH_RTOL, t_eval=_t_eval_for(p)))
                res.bench[(engine, method)] = Bench(t, sol.nfev, scipy_status(sol), _accuracy(p, sol))

        rtols = SWEEP_RTOLS if not quick else SWEEP_RTOLS[1::2]
        for engine in ("cython", "scipy"):
            pts = []
            for rtol in rtols:
                t, sol = time_call(_engine_call(engine, p, "DOP853", rtol, t_eval=_t_eval_for(p)))
                pts.append(SweepPoint(rtol, t, _accuracy(p, sol), sol.nfev))
            res.sweep[engine] = pts

        # Detailed DOP853 runs: error along the trajectory, step sizes, invariants.
        t_end = 0.99 if p.expect_failure else p.t_span[1]
        tq = np.linspace(p.t_span[0], t_end, 600)
        ref = catalog.reference(p, tq)
        res.reference = (tq, ref)
        scale = max(float(np.max(np.abs(ref))), 1e-300)
        for engine in ("cython", "scipy"):
            sol = _engine_call(engine, p, "DOP853", DETAIL_RTOL, dense_output=True)()
            dense = dense_output(sol)
            if dense is None:
                raise RuntimeError(f"{engine} gave no dense output for {p.name}")
            y = dense(tq)
            d = Detail(tq, np.max(np.abs(y - ref), axis=0) / scale, sol.t[1:], np.abs(np.diff(sol.t)))
            if p.invariants:
                name, inv = next(iter(p.invariants.items()))
                v = inv(y)
                d.inv_name = name
                d.inv = np.abs(v - inv(p.y0[:, None])) / max(abs(float(inv(p.y0[:, None])[0])), 1.0)
            res.detail[engine] = d
    return res


# =============================================================================
# Figures
# =============================================================================

def _plot_solution(ax: Axes, p: catalog.Problem, tq: FloatArray, ref: FloatArray) -> None:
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


def _plot_detail(ax: Axes, p: catalog.Problem, res: ProblemResult) -> None:
    if p.group == "stability":
        for engine in ("scipy", "cython"):
            d = res.detail[engine]
            _overlay(ax, engine, d.h_t, d.h)
        ax.set_yscale("log")
        ax.set_xlabel("t")
        ax.set_ylabel("accepted step size h")
        ax.set_title(f"Step size (DOP853, rtol={DETAIL_RTOL:g})")
        if p.name == "linear_stiff":
            x_star = 6.394  # DOP853 real stability boundary (tests/stability)
            ax.axhline(x_star / abs(catalog.LINEAR_STIFF_LAMBDA), color=INK_2, linewidth=0.8, linestyle=":")
            ax.annotate("stability limit 6.39/|λ|", (0.02, x_star / abs(catalog.LINEAR_STIFF_LAMBDA)),
                        xycoords=("axes fraction", "data"), textcoords="offset points", xytext=(0, 4),
                        color=INK_2, fontsize=8)
    elif p.group == "long_time" and p.invariants:
        for engine in ("scipy", "cython"):
            d = res.detail[engine]
            if d.inv is not None:
                _overlay(ax, engine, d.t[1:], np.maximum(d.inv[1:], 1e-17))
        ax.set_yscale("log")
        ax.set_xlabel("t")
        ax.set_ylabel("relative drift")
        ax.set_title(f"Conserved quantity: {res.detail['cython'].inv_name} (DOP853, rtol={DETAIL_RTOL:g})")
    else:
        for engine in ("scipy", "cython"):
            d = res.detail[engine]
            _overlay(ax, engine, d.t[1:], np.maximum(d.err[1:], 1e-17))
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


# =============================================================================
# Event scenarios
# =============================================================================

class EventRun(NamedTuple):
    time: float
    t_events: list[FloatArray]
    nfev: int


@dataclass
class EventOutcome:
    """An event scenario's runs, by engine, with a trajectory to draw."""

    scenario: events.EventScenario
    runs: dict[str, EventRun]
    trajectory: tuple[FloatArray, FloatArray]
    y_events: list[FloatArray] = field(default_factory=list)


def _run(solution: Solution) -> tuple[list[FloatArray], int]:
    return event_times(solution), solution.nfev


def run_event_scenario(sc: events.EventScenario) -> EventOutcome:
    rtol, atol = DETAIL_RTOL, _atol(DETAIL_RTOL)
    runs: dict[str, EventRun] = {}
    if isinstance(sc.params, events.BallParams):
        h0, e, n = sc.params.h0, sc.params.e, sc.params.n_bounces

        def bounce(solve: events.Solve, native_rhs: bool = True, native_event: bool = True) -> events.Bounces:
            return events.bounce(solve, h0, e, n, native_rhs=native_rhs, native_event=native_event,
                                 method="DOP853", rtol=rtol, atol=atol)

        bounces: dict[str, Callable[[], events.Bounces]] = {
            "scipy": lambda: bounce(scipy_solve_ivp, native_rhs=False, native_event=False),
            "cython + Python events": lambda: bounce(solve_ivp, native_event=False),
            "cython + native events": lambda: bounce(solve_ivp),
        }
        for name, fn in bounces.items():
            t, r = time_call(fn)
            runs[name] = EventRun(t, [r.times], r.nfev)
        r = bounce(solve_ivp)
        # Smooth curve from each flight's dense output (steps alone are too sparse).
        segs = [(d, np.linspace(d.t_min, d.t_max, 200)) for d in r.dense if d is not None]
        trajectory = (np.concatenate([tq for _, tq in segs]), np.concatenate([d(tq) for d, tq in segs], axis=1))
        return EventOutcome(sc, runs, trajectory)
    solves: dict[str, Callable[[], Solution]] = {
        "scipy": lambda: scipy_solve_ivp(sc.rhs, sc.t_span, sc.y0, events=sc.python_events(), method="DOP853",
                                         rtol=rtol, atol=atol),
        "cython + Python events": lambda: solve_ivp(sc.native(), sc.t_span, sc.y0, events=sc.python_events(),
                                                    method="DOP853", rtol=rtol, atol=atol),
        "cython + native events": lambda: solve_ivp(sc.native(), sc.t_span, sc.y0, events=sc.native_events(),
                                                    method="DOP853", rtol=rtol, atol=atol),
    }
    for name, fn in solves.items():
        t, r = time_call(fn)
        runs[name] = EventRun(t, *_run(r))
    dense = solve_ivp(sc.native(), sc.t_span, sc.y0, dense_output=True, method="DOP853", rtol=rtol, atol=atol)
    if not isinstance(dense, DenseSolveSuccess):
        raise RuntimeError(f"no dense output for {sc.name}: {dense.message}")
    sol = dense.sol
    tq = np.linspace(*sc.t_span, 2000)
    located = solve_ivp(sc.native(), sc.t_span, sc.y0, events=sc.native_events(), method="DOP853", rtol=rtol,
                        atol=atol)
    return EventOutcome(sc, runs, (tq, sol(tq)), event_states(located))


EVENT_RUN_STYLE = {
    "scipy": ENGINE_STYLE["scipy"],
    "cython + Python events": Style(CATEGORICAL[2], "--", "^"),
    "cython + native events": ENGINE_STYLE["cython"],
}


def plot_event_scenario(out: EventOutcome, path: Path) -> None:
    sc = out.scenario
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    ax = axes[0]
    t, y = out.trajectory
    if sc.name == "kepler_apsides":
        ax.plot(y[0], y[1], color=INK_2, linewidth=0.8)
        for k, (ye, lab) in enumerate(zip(out.y_events, sc.event_labels, strict=True)):
            ax.plot(ye[:, 0], ye[:, 1], "o", color=CATEGORICAL[k], markersize=7, label=lab,
                    markeredgecolor=SURFACE, markeredgewidth=1.2)
        ax.plot(0, 0, marker="*", color=INK_2, markersize=9)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    elif sc.name == "pendulum":
        ax.plot(y[0], y[1], color=INK_2, linewidth=0.8)
        for k, (ye, lab) in enumerate(zip(out.y_events, sc.event_labels, strict=True)):
            ax.plot(ye[:, 0], ye[:, 1], "o", color=CATEGORICAL[k], markersize=7, label=lab,
                    markeredgecolor=SURFACE, markeredgewidth=1.2)
        ax.set_xlabel("θ")
        ax.set_ylabel("ω")
    else:
        ax.plot(t, y[0], color=INK_2, linewidth=1.0)
        impacts = out.runs["cython + native events"].t_events[0]
        ax.plot(impacts, np.zeros_like(impacts), "o", color=CATEGORICAL[0], markersize=7, label="impact",
                markeredgecolor=SURFACE, markeredgewidth=1.2)
        ax.set_xlabel("t (s)")
        ax.set_ylabel("height (m)")
    ax.legend(loc="best")
    ax.set_title("Trajectory and located events")

    ax = axes[1]
    widths = {"scipy": 4.2, "cython + Python events": 2.4, "cython + native events": 1.0}
    alphas = {"scipy": 0.5, "cython + Python events": 0.75, "cython + native events": 1.0}
    n_exact = 0
    for z, (name, st) in enumerate(EVENT_RUN_STYLE.items()):
        found = out.runs[name].t_events
        errs = np.concatenate([np.abs(np.asarray(f) - e)
                               for f, e in zip(found, sc.expected_times, strict=True) if len(f) == len(e)])
        times = np.concatenate([np.asarray(e) for f, e in zip(found, sc.expected_times, strict=True)
                                if len(f) == len(e)])
        order = np.argsort(times)
        keep = errs[order] > 0            # exact hits (e.g. the event at t0) can't go on a log axis
        n_exact = max(n_exact, int(np.sum(~keep)))
        ax.plot(times[order][keep], errs[order][keep], color=st.color, linestyle=st.linestyle,
                linewidth=widths[name], alpha=alphas[name], zorder=2 + z, label=name)
    ax.set_yscale("log")
    ax.set_xlabel("exact event time")
    ax.set_ylabel("|t_found \u2212 t_exact|")
    title = f"Event-time error (DOP853, rtol={DETAIL_RTOL:g})"
    ax.set_title(title)
    if n_exact:
        ax.annotate(f"{n_exact} event(s) located exactly (not shown on log axis)", (0.02, 0.97),
                    xycoords="axes fraction", va="top", color=INK_2, fontsize=7)
    ax.legend(loc="lower right")

    ax = axes[2]
    names = list(EVENT_RUN_STYLE)
    vals = [out.runs[n].time * 1e3 for n in names]
    ax.bar(np.arange(3), vals, 0.6, color=[EVENT_RUN_STYLE[n].color for n in names])
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.3g} ms", (i, v), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
    ax.set_xticks(np.arange(3), ["SciPy\n(Python events)", "Cython\n(Python events)", "Cython\n(native events)"])
    ax.set_yscale("log")
    ax.set_ylabel("wall time (ms, log)")
    ax.set_title("Wall time")
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.2)
    fig.suptitle(sc.title, fontsize=12, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# =============================================================================
# Tables
# =============================================================================

def write_tables(results: Sequence[ProblemResult], event_outs: Sequence[EventOutcome], out_dir: Path) -> None:
    rows: list[dict[str, str | int | float]] = []
    for r in results:
        p = r.problem
        for m in METHODS:
            row: dict[str, str | int | float] = {"problem": p.name, "group": p.group, "n": p.n, "method": m}
            for e in ENGINES:
                b = r.bench.get((e, m))
                if b is None:
                    continue
                key = e.replace(" + compiled RHS", "_compiled").replace(" ", "_")
                row[f"{key}_ms"] = b.time * 1e3
                row[f"{key}_nfev"] = b.nfev
                row[f"{key}_error"] = b.err
            row["speedup"] = r.bench[("scipy", m)].time / r.bench[("cython", m)].time
            rows.append(row)
    with (out_dir / "summary.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = ["# Benchmark suite results", "",
             f"Wall times are best-of-several, at rtol={BENCH_RTOL:g} and atol={_atol(BENCH_RTOL):g}. "
             "Error is the max-norm end-point error relative to max(|y0|, |y_end|) "
             "(blow-up: error at t = 0.9).", "",
             "| problem | n | method | SciPy ms | SciPy (compiled RHS) ms | Cython ms | speedup "
             "| nfev SciPy / Cython | error SciPy / Cython |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        comp = f"{row['scipy_compiled_ms']:.3f}" if "scipy_compiled_ms" in row else "\u2013"
        lines.append(
            f"| {row['problem']} | {row['n']} | {row['method']} | {row['scipy_ms']:.3f} | {comp} | "
            f"{row['cython_ms']:.4f} | {row['speedup']:,.0f}\u00d7 | {row['scipy_nfev']} / {row['cython_nfev']} | "
            f"{row['scipy_error']:.1e} / {row['cython_error']:.1e} |")
    lines += ["", "## Event scenarios (DOP853, rtol=1e-8)", "",
              "| scenario | SciPy ms | Cython + Python events ms | Cython + native events ms | events found |",
              "|---|---:|---:|---:|---|"]
    for out in event_outs:
        sc = out.scenario
        counts = ", ".join(f"{lab}: {len(t)}"
                           for lab, t in zip(sc.event_labels, out.runs["cython + native events"].t_events, strict=True))
        lines.append(f"| {sc.title} | {out.runs['scipy'].time * 1e3:.3f} | "
                     f"{out.runs['cython + Python events'].time * 1e3:.3f} | "
                     f"{out.runs['cython + native events'].time * 1e3:.3f} | {counts} |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")


# =============================================================================
# CLI
# =============================================================================

def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--problems", nargs="*", help="problem names (default: all)")
    ap.add_argument("--quick", action="store_true", help="fewer tolerances, skip the compiled-RHS SciPy engine")
    ap.add_argument("--no-events", action="store_true", help="skip event scenarios")
    args = ap.parse_args(argv)
    out_dir: Path = args.out
    names: list[str] | None = args.problems

    _style()
    problems = catalog.all_problems() if not names else [catalog.get(n) for n in names]
    for group in catalog.GROUPS:
        (out_dir / group).mkdir(parents=True, exist_ok=True)
    (out_dir / "events").mkdir(parents=True, exist_ok=True)

    results: list[ProblemResult] = []
    for p in problems:
        t0 = time.perf_counter()
        res = run_problem(p, quick=args.quick)
        plot_problem(res, out_dir / p.group / f"{p.name}.png")
        results.append(res)
        scipy_time, cython_time = res.bench[("scipy", "DOP853")].time, res.bench[("cython", "DOP853")].time
        logger.info("%-20s DOP853 scipy %9.2f ms  cython %8.3f ms  speedup %7.0fx  [%.1fs]", p.name,
                    scipy_time * 1e3, cython_time * 1e3, scipy_time / cython_time, time.perf_counter() - t0)

    event_outs: list[EventOutcome] = []
    if not args.no_events:
        for sc in events.all_scenarios():
            out = run_event_scenario(sc)
            plot_event_scenario(out, out_dir / "events" / f"{sc.name}.png")
            event_outs.append(out)
            logger.info("%-20s scipy %8.2f ms  native events %8.3f ms", sc.name, out.runs["scipy"].time * 1e3,
                        out.runs["cython + native events"].time * 1e3)

    plot_summary(results, out_dir / "summary_speedup.png")
    write_tables(results, event_outs, out_dir)
    logger.info("\nWrote figures and tables to %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
