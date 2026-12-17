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
from collections.abc import Sequence
from pathlib import Path

from fast_numerical_integration.comparison.event_figures import plot_event_scenario
from fast_numerical_integration.comparison.figures import plot_problem, plot_summary
from fast_numerical_integration.comparison.runs import (
    BENCH_RTOL,
    METHODS,
    EventOutcome,
    ProblemResult,
    atol_for,
    run_event_scenario,
    run_problem,
)
from fast_numerical_integration.comparison.style import ENGINES, apply_style
from fast_numerical_integration.problems import catalog, events

logger = logging.getLogger(__name__)


_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = _REPO_ROOT / "outputs" / "suite"


# =============================================================================
# Tables
# =============================================================================

def write_tables(results: Sequence[ProblemResult], event_outs: Sequence[EventOutcome], out_dir: Path) -> None:
    """Write the measurements to ``summary.csv`` and ``summary.md``.

    Parameters
    ----------
    results : Sequence[ProblemResult]
        The catalog problems' measurements.
    event_outs : Sequence[EventOutcome]
        The event scenarios' runs.
    out_dir : Path
        Directory to write into.
    """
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
             f"Wall times are best-of-several, at rtol={BENCH_RTOL:g} and atol={atol_for(BENCH_RTOL):g}. "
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
    """Run the suite from the command line.

    Parameters
    ----------
    argv : Sequence[str] | None, default None
        Command-line arguments (default: ``sys.argv[1:]``).

    Returns
    -------
    int
        The process's exit code.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--problems", nargs="*", help="problem names (default: all)")
    ap.add_argument("--quick", action="store_true", help="fewer tolerances, skip the compiled-RHS SciPy engine")
    ap.add_argument("--no-events", action="store_true", help="skip event scenarios")
    args = ap.parse_args(argv)
    out_dir: Path = args.out
    names: list[str] | None = args.problems

    apply_style()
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
