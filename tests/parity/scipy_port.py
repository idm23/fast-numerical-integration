"""Helpers of the SciPy port: its test problems, and ``both``, which runs SciPy and our engine together."""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Literal, TypedDict, Unpack, overload

import numpy as np
import numpy.typing as npt
import pytest
from numpy.testing import (
    assert_allclose,
)
from scipy.integrate import solve_ivp as scipy_solve_ivp

from fast_numerical_integration.events import Event
from fast_numerical_integration.integrators import (
    DOP853,
    RK23,
    RK45,
    Events,
    MethodName,
    OdeSolution,
    RhsFunction,
    solve_ivp,
)
from fast_numerical_integration.results import SolveResult
from fast_numerical_integration.testing import (
    ScipyResult,
    event_times,
    matched_solve_ivp,
    scipy_status,
)
from fast_numerical_integration.types import FloatArray

if TYPE_CHECKING:
    from fast_numerical_integration.integrators import MethodConstructor
    from fast_numerical_integration.results import DenseSolveResult, SolveResult



METHODS: list[MethodName] = ["RK23", "RK45", "DOP853"]
#: The methods' constructors, as SciPy's solver classes are used.
CONSTRUCTORS: "list[MethodConstructor]" = [RK23, RK45, DOP853]
NAMES: "dict[MethodConstructor, MethodName]" = {RK23: "RK23", RK45: "RK45", DOP853: "DOP853"}


# These helpers are verbatim from scipy's test_ivp.py.

def fun_zero(t: float, y: FloatArray) -> FloatArray:
    """A right-hand side that is zero."""
    return np.zeros_like(y)


def fun_linear(t: float, y: FloatArray) -> FloatArray:
    """Right-hand side of a linear oscillator."""
    return np.array([-y[0] - 5 * y[1], y[0] + y[1]])


def sol_linear(t: FloatArray | float) -> FloatArray:
    """Exact solution of :func:`fun_linear`."""
    return np.vstack((-5 * np.sin(2 * t), 2 * np.cos(2 * t) + np.sin(2 * t)))


def fun_rational(t: float, y: FloatArray) -> FloatArray:
    """Right-hand side whose solution is rational in time."""
    return np.array([y[1] / t, y[1] * (y[0] + 2 * y[1] - 1) / (t * (y[0] - 1))])


def fun_rational_vectorized(t: float, y: FloatArray) -> FloatArray:
    """:func:`fun_rational` for states of shape (n, k)."""
    return np.vstack((y[1] / t, y[1] * (y[0] + 2 * y[1] - 1) / (t * (y[0] - 1))))


def jac_rational(t: float, y: FloatArray) -> FloatArray:
    """Jacobian of :func:`fun_rational`."""
    return np.array([
        [0, 1 / t],
        [-2 * y[1] ** 2 / (t * (y[0] - 1) ** 2), (y[0] + 4 * y[1] - 1) / (t * (y[0] - 1))],
    ])


def sol_rational(t: FloatArray | float) -> FloatArray:
    """Exact solution of :func:`fun_rational`."""
    return np.asarray((t / (t + 10), 10 * t / (t + 10) ** 2))


def compute_error(y: FloatArray, y_true: FloatArray, rtol: float, atol: float) -> FloatArray:
    """RMS error over the components, scaled by the tolerances."""
    e = (y - y_true) / (atol + rtol * np.abs(y_true))
    return np.linalg.norm(e, axis=0) / np.sqrt(e.shape[0])


class _Options(TypedDict, total=False):
    method: MethodName
    t_eval: npt.ArrayLike | None
    vectorized: bool
    args: Sequence[float]
    first_step: float | None
    max_step: float
    rtol: npt.ArrayLike
    atol: npt.ArrayLike


@overload
def both(fun: RhsFunction, t_span: Sequence[float], y0: npt.ArrayLike, *, events: Events, dense_output: Literal[True],
         **options: Unpack[_Options]) -> tuple["DenseSolveResult", ScipyResult]: ...
@overload
def both(fun: RhsFunction, t_span: Sequence[float], y0: npt.ArrayLike, *, events: None = None,
         dense_output: Literal[True], **options: Unpack[_Options]) -> tuple["DenseSolveResult", ScipyResult]: ...
@overload
def both(fun: RhsFunction, t_span: Sequence[float], y0: npt.ArrayLike, *, events: Events, dense_output: bool = False,
         **options: Unpack[_Options]) -> tuple["SolveResult", ScipyResult]: ...
@overload
def both(fun: RhsFunction, t_span: Sequence[float], y0: npt.ArrayLike, *, events: None = None,
         dense_output: bool = False, **options: Unpack[_Options]) -> tuple[SolveResult, ScipyResult]: ...
def both(fun: RhsFunction, t_span: Sequence[float], y0: npt.ArrayLike, *, events: Events | None = None,
         dense_output: bool = False, **options: Unpack[_Options]) -> tuple[SolveResult, ScipyResult]:
    """Run our engine, stock scipy, and scipy with our summation order.

    Status, message, event counts and times must agree with stock scipy. RHS
    evaluation count and output shape must agree *exactly* with the
    matched-order run, which is bit-identical to ours on every platform;
    stock scipy's counts can move with platform rounding. Returns
    (ours, stock scipy's).
    """
    ref: ScipyResult = scipy_solve_ivp(fun, t_span, y0, events=events, dense_output=dense_output, **options)
    matched = matched_solve_ivp(fun, t_span, y0, events=events, dense_output=dense_output, **options)
    res = solve_ivp(fun, t_span, y0, events=events, dense_output=dense_output, **options)
    assert scipy_status(res) == ref.status
    assert res.message == ref.message
    assert res.nfev == matched.nfev
    assert res.nfev == pytest.approx(ref.nfev, rel=0.1, abs=12)
    assert np.shape(res.t) == np.shape(matched.t) or (np.size(res.t) == 0 and len(matched.t) == 0)
    assert np.shape(res.y) == np.shape(matched.y) or (np.size(res.y) == 0 and len(matched.y) == 0)
    if ref.t_events is None:
        assert not res.events
    else:
        assert bool(res.events)
        assert [te.shape for te in event_times(res)] == [te.shape for te in ref.t_events]
        for te, te_ref in zip(event_times(res), ref.t_events, strict=True):
            assert_allclose(te, te_ref, rtol=1e-6, atol=1e-9)
    return res, ref


def rational_events() -> tuple[Event[[]], Event[[]], Event[[]]]:
    """Three events on :func:`fun_rational`'s solution."""
    def event_rational_1(t: float, y: FloatArray) -> float:
        return y[0] - y[1] ** 0.7

    def event_rational_2(t: float, y: FloatArray) -> float:
        return y[1] ** 0.6 - y[0]

    def event_rational_3(t: float, y: FloatArray) -> float:
        return t - 7.4

    return Event(event_rational_1), Event(event_rational_2), Event(event_rational_3, terminal=True)


def get_harmonic_oscillator() -> tuple[Callable[[float, FloatArray], list[float]], Event[[]]]:
    """A harmonic oscillator, and the event of its position crossing zero."""
    def f(t: float, y: FloatArray) -> list[float]:
        return [y[1], -y[0]]

    def event(t: float, y: FloatArray) -> float:
        return y[0]

    return f, Event(event)


def constant_segments(ts: Sequence[float], values: Sequence[Sequence[float]]) -> OdeSolution:
    """OdeSolution whose segments are constant (scipy's ConstantDenseOutput)."""
    times = np.asarray(ts, dtype=float)
    segments = [np.atleast_1d(np.asarray(v, dtype=float)) for v in values]
    n = segments[0].size
    ncoef = 4
    rows = [np.concatenate(([t_old, 0.0], v, np.zeros(ncoef * n)))
            for t_old, v in zip(times[:-1], segments, strict=True)]
    return OdeSolution(times, np.array(rows), 0, n, ncoef)
