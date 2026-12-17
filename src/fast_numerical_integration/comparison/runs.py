"""Timed runs of the catalog problems and event scenarios with each engine."""

import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NamedTuple, TypeAlias, TypeVar

import numpy as np
from scipy.integrate import solve_ivp as scipy_solve_ivp

from fast_numerical_integration.comparison.style import ENGINES
from fast_numerical_integration.integrators import MethodName, solve_ivp
from fast_numerical_integration.problems import catalog, events, problem
from fast_numerical_integration.results import DenseSolveSuccess, SolveResult
from fast_numerical_integration.testing import (
    ScipyResult,
    dense_output,
    event_states,
    event_times,
    scipy_status,
)
from fast_numerical_integration.types import FloatArray

R = TypeVar("R")
METHODS: tuple[MethodName, ...] = ("RK23", "RK45", "DOP853")
BENCH_RTOL = 1e-6
SWEEP_RTOLS = (1e-4, 1e-6, 1e-8, 1e-10, 1e-12)
DETAIL_RTOL = 1e-8


def atol_for(rtol: float) -> float:
    """Absolute tolerance the suite pairs with a relative one.

    Parameters
    ----------
    rtol : float
        Relative tolerance.

    Returns
    -------
    float
        The absolute tolerance, ``rtol / 1000``.
    """
    return rtol * 1e-3


def time_call(fn: Callable[[], R], budget: float = 0.4, max_reps: int = 7) -> tuple[float, R]:
    """Best-of-N wall time (seconds) within a time budget, plus the last result.

    Parameters
    ----------
    fn : Callable[[], R]
        What to time.
    budget : float, default 0.4
        Stop repeating once this many seconds have been spent.
    max_reps : int, default 7
        Largest number of repeats.

    Returns
    -------
    tuple[float, R]
        The best time, and what the last call returned.
    """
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


def _engine_call(engine: str, p: problem.Problem, method: MethodName, rtol: float, *,
                 t_eval: FloatArray | None = None, dense_output: bool = False) -> Callable[[], Solution]:
    atol = atol_for(rtol)
    if engine == "cython":
        nat = p.native()
        return lambda: solve_ivp(nat, p.t_span, p.y0, method=method, rtol=rtol, atol=atol, t_eval=t_eval,
                                 dense_output=dense_output)
    fun = p.rhs if engine == "scipy" else p.native()
    return lambda: scipy_solve_ivp(fun, p.t_span, p.y0, method=method, rtol=rtol, atol=atol, t_eval=t_eval,
                                   dense_output=dense_output)


def _accuracy(p: problem.Problem, sol: Solution) -> float:
    """End-point error (relative), or for blow-up problems the error at t = 0.9."""
    if p.expect_failure and p.exact is not None:
        idx = int(np.argmin(np.abs(sol.t - 0.9)))
        exact = p.exact(sol.t[idx:idx + 1])[:, 0]
        return float(np.max(np.abs(sol.y[:, idx] - exact)) / np.max(np.abs(exact)))
    return catalog.end_error(p, sol.y[:, -1])


def _t_eval_for(p: problem.Problem) -> FloatArray | None:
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
    problem: problem.Problem
    bench: dict[tuple[str, str], Bench] = field(default_factory=dict)
    sweep: dict[str, list[SweepPoint]] = field(default_factory=dict)
    detail: dict[str, Detail] = field(default_factory=dict)
    reference: tuple[FloatArray, FloatArray] | None = None              # (tq, yq) for the solution panel


def run_problem(p: problem.Problem, quick: bool = False) -> ProblemResult:
    """Run one problem with every engine: timings, a tolerance sweep and a detailed run.

    Parameters
    ----------
    p : problem.Problem
        The problem.
    quick : bool, default False
        Use fewer tolerances and skip SciPy with the compiled right-hand side.

    Returns
    -------
    ProblemResult
        The measurements.
    """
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
    """Time one event scenario with each engine and record the event times each finds.

    Parameters
    ----------
    sc : events.EventScenario
        The scenario.

    Returns
    -------
    EventOutcome
        The runs, with a trajectory to draw.
    """
    rtol, atol = DETAIL_RTOL, atol_for(DETAIL_RTOL)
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
