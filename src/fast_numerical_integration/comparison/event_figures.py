"""The figure of one event scenario."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fast_numerical_integration.comparison.runs import DETAIL_RTOL, EventOutcome
from fast_numerical_integration.comparison.style import CATEGORICAL, EVENT_RUN_STYLE, INK_2, SURFACE


def plot_event_scenario(out: EventOutcome, path: Path) -> None:
    """Draw one event scenario: its trajectory, the event-time errors and the timings.

    Parameters
    ----------
    out : EventOutcome
        The scenario's runs.
    path : Path
        Where the figure is written.
    """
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
