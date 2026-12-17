"""Benchmark harness for three-body integrators.

Times :func:`scipy.integrate.solve_ivp` and our Cython engine across several
methods on a shared
:class:`~fast_numerical_integration.three_body.ThreeBodySystem`, reporting both
speed (wall time, RHS evaluations) and accuracy (energy drift and how closely a
periodic orbit returns to its start).

The Cython engine runs in two configurations. With the native compiled RHS it
shows the end-to-end speed-up. With the Python RHS it isolates the integrator
overhead, since the RHS cost is then the same as SciPy's.

:func:`benchmark_solver` accepts any callable that integrates the system, so
new engines can be added to the same table.
"""

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import fmean, pstdev
from typing import TypeAlias

import numpy as np
from scipy.integrate import solve_ivp

from fast_numerical_integration import integrators
from fast_numerical_integration.integrators import MethodName
from fast_numerical_integration.results import SolveResult
from fast_numerical_integration.testing import ScipyResult, scipy_status
from fast_numerical_integration.three_body import (
    ThreeBodySystem,
    figure_eight_system,
)

logger = logging.getLogger(__name__)

# SciPy solve_ivp methods to compare by default.
DEFAULT_METHODS: tuple[MethodName, ...] = ("RK23", "RK45", "DOP853")

# Integration engines to compare by default (see :func:`run_benchmarks`).
DEFAULT_ENGINES = ("scipy", "cython+pyrhs", "cython")


@dataclass(frozen=True)
class Timing:
    """How long one solver took on one system, over ``n_repeats`` runs."""

    label: str
    n_repeats: int
    best_ms: float
    mean_ms: float
    stdev_ms: float
    nfev: int

    @property
    def evals_per_ms(self) -> float:
        """RHS evaluations per millisecond of best wall time (throughput)."""
        return self.nfev / self.best_ms if self.best_ms > 0 else float("nan")


@dataclass(frozen=True)
class BenchmarkSuccess:
    """A solver that integrated the period: its timing and its accuracy."""

    timing: Timing
    #: The change in energy over the period.
    energy_drift: float
    #: The distance from the final state to the initial one (zero for an exact orbit).
    periodicity_error: float


@dataclass(frozen=True)
class BenchmarkFailure:
    """A solver that failed to integrate the period: its timing, and why."""

    timing: Timing
    message: str


BenchmarkResult: TypeAlias = BenchmarkSuccess | BenchmarkFailure

#: A solver takes a system and returns its ``solve_ivp`` result (ours or SciPy's), with
#: the state in columns, positions above velocities.
Solver = Callable[[ThreeBodySystem], SolveResult | ScipyResult]


def make_scipy_solver(method: MethodName, *, rtol: float, atol: float) -> Solver:
    """Build a solver that integrates one period of ``system`` with ``solve_ivp``.

    No ``t_eval`` is passed so we measure the raw integration cost rather than the
    overhead of densely sampling the solution.

    Parameters
    ----------
    method : MethodName
        Integration method.
    rtol : float
        Relative tolerance.
    atol : float
        Absolute tolerance.

    Returns
    -------
    Solver
        A solver taking a system and returning its solution.
    """

    def solver(system: ThreeBodySystem) -> SolveResult | ScipyResult:
        return solve_ivp(
            system.rhs,
            (0.0, system.period),
            system.y0,
            method=method,
            rtol=rtol,
            atol=atol,
        )

    return solver


def make_cython_solver(
    method: MethodName, *, rtol: float, atol: float, native_rhs: bool = True
) -> Solver:
    """Build a solver that integrates one period with the Cython engine.

    With ``native_rhs`` the compiled :class:`~fast_numerical_integration.nbody.NBodyGravity`
    kernel is used; otherwise the NumPy ``system.rhs`` is called back through
    Python on every evaluation.

    Parameters
    ----------
    method : MethodName
        Integration method.
    rtol : float
        Relative tolerance.
    atol : float
        Absolute tolerance.
    native_rhs : bool, default True
        Use the compiled right-hand side instead of calling back into Python.

    Returns
    -------
    Solver
        A solver taking a system and returning its solution.
    """

    def solver(system: ThreeBodySystem) -> SolveResult | ScipyResult:
        fun = system.native_rhs() if native_rhs else system.rhs
        return integrators.solve_ivp(
            fun,
            (0.0, system.period),
            system.y0,
            method=method,
            rtol=rtol,
            atol=atol,
        )

    return solver


def benchmark_solver(
    system: ThreeBodySystem,
    solver: Solver,
    label: str,
    *,
    n_repeats: int = 7,
    warmup: bool = True,
) -> BenchmarkResult:
    """Time ``solver`` on ``system`` over ``n_repeats`` runs and gauge accuracy.

    Timing reports the best run (least noisy estimate of achievable speed) plus
    the mean and population standard deviation across runs. Accuracy is taken
    from the final run's solution: energy drift over the interval and, for a
    periodic orbit, the distance between the final state and the start.

    Parameters
    ----------
    system : ThreeBodySystem
        The system to integrate.
    solver : Solver
        What is timed.
    label : str
        Name of the solver in the results.
    n_repeats : int, default 7
        Number of timed runs.
    warmup : bool, default True
        Run once untimed first.

    Returns
    -------
    BenchmarkResult
        Timing and accuracy.
    """
    if warmup:
        solver(system)  # prime caches / imports; result discarded

    if n_repeats < 1:
        raise ValueError("n_repeats must be at least 1")
    timings_ms: list[float] = []
    solutions = []
    for _ in range(n_repeats):
        start = time.perf_counter()
        solutions.append(solver(system))
        timings_ms.append((time.perf_counter() - start) * 1e3)
    solution = solutions[-1]

    best_ms, mean_ms = min(timings_ms), fmean(timings_ms)
    stdev_ms = pstdev(timings_ms) if len(timings_ms) > 1 else 0.0
    timing = Timing(label=label, n_repeats=n_repeats, best_ms=best_ms, mean_ms=mean_ms, stdev_ms=stdev_ms,
                    nfev=int(solution.nfev))
    if scipy_status(solution) < 0:
        return BenchmarkFailure(timing=timing, message=solution.message)
    y = np.asarray(solution.y)
    return BenchmarkSuccess(
        timing=timing, energy_drift=abs(system.energy(y[:, -1]) - system.energy(y[:, 0])),
        periodicity_error=float(np.linalg.norm(y[:, -1] - system.y0)),
    )


def run_benchmarks(
    system: ThreeBodySystem | None = None,
    methods: Sequence[MethodName] = DEFAULT_METHODS,
    *,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    n_repeats: int = 7,
    engines: Sequence[str] = DEFAULT_ENGINES,
) -> list[BenchmarkResult]:
    """Benchmark every ``method`` with each engine on ``system`` (default: figure-eight).

    ``engines`` is any subset of :data:`DEFAULT_ENGINES`: ``"scipy"`` (SciPy
    ``solve_ivp``), ``"cython"`` (Cython engine with the native RHS) and
    ``"cython+pyrhs"`` (Cython engine calling the Python RHS).

    Parameters
    ----------
    system : ThreeBodySystem | None, default None
        The system to integrate (default: the figure-eight orbit).
    methods : Sequence[MethodName], default DEFAULT_METHODS
        Integration methods to compare.
    rtol : float, default 1e-10
        Relative tolerance.
    atol : float, default 1e-12
        Absolute tolerance.
    n_repeats : int, default 7
        Number of timed runs per combination.
    engines : Sequence[str], default DEFAULT_ENGINES
        Engines to compare.

    Returns
    -------
    list[BenchmarkResult]
        One result per method and engine.
    """
    if system is None:
        system = figure_eight_system()

    results = []
    for method in methods:
        for engine in engines:
            if engine == "scipy":
                solver = make_scipy_solver(method, rtol=rtol, atol=atol)
            elif engine == "cython":
                solver = make_cython_solver(method, rtol=rtol, atol=atol)
            elif engine == "cython+pyrhs":
                solver = make_cython_solver(
                    method, rtol=rtol, atol=atol, native_rhs=False
                )
            else:
                raise ValueError(f"unknown engine {engine!r}")
            label = f"{engine} {method}"
            results.append(
                benchmark_solver(system, solver, label, n_repeats=n_repeats)
            )
    return results


def format_table(results: Sequence[BenchmarkResult]) -> str:
    """Render benchmark results as a fixed-width comparison table.

    Parameters
    ----------
    results : Sequence[BenchmarkResult]
        The benchmark results.

    Returns
    -------
    str
        The table, without a trailing newline.
    """
    width = max([len("solver")] + [len(r.timing.label) for r in results]) + 2
    header = (
        f"{'solver':<{width}}{'best (ms)':>11}{'mean±sd (ms)':>18}"
        f"{'nfev':>8}{'eval/ms':>10}{'E drift':>12}{'period err':>13}"
    )
    lines = [header, "-" * len(header)]
    for r in results:
        t = r.timing
        mean_sd = f"{t.mean_ms:.3f}±{t.stdev_ms:.3f}"
        timing = f"{t.label:<{width}}{t.best_ms:>11.3f}{mean_sd:>18}{t.nfev:>8}{t.evals_per_ms:>10.1f}"
        if isinstance(r, BenchmarkSuccess):
            lines.append(f"{timing}{r.energy_drift:>12.2e}{r.periodicity_error:>13.2e}")
        else:
            lines.append(f"{timing}{'-':>12}{'-':>13}  (FAILED: {r.message})")
    return "\n".join(lines)


def main() -> int:
    """Run the default benchmark suite and log a comparison table.

    Returns
    -------
    int
        The process's exit code.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    system = figure_eight_system()
    logger.info("Benchmarking '%s' over one period (T=%.4f)", system.name, system.period)
    logger.info("rtol=1e-10, atol=1e-12, 7 repeats each\n")
    results = run_benchmarks(system)
    logger.info("%s", format_table(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
