"""Event-location edge cases.

Every case runs through SciPy, our engine with Python events, and our engine
with native events (where expressible), and all three must agree. Some cases
document *limitations shared with SciPy*: sign-change detection cannot see a
root pair inside one step, or a grazing touch. Those tests pin the behaviour
down rather than call it a failure.

Exact comparisons (RHS evaluation counts, step sequences) are made against
SciPy run with our summation order (``testing.matched_solve_ivp``), which is
bit-identical to our engine on every platform. Stock SciPy's rounding varies
with the platform's SIMD kernels and C runtime, so its exact counts can move
in rounding-sensitive regimes (seen on Linux aarch64, macOS and Windows CI).
"""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Literal, Unpack, overload

import numpy as np
import numpy.typing as npt
import pytest

from fast_numerical_integration.events import Event
from fast_numerical_integration.integrators import (
    ComponentCrossing,
    Events,
    MethodName,
    RhsFunction,
    solve_ivp,
)
from fast_numerical_integration.problems.native import LinearSystem, TimeEvent
from fast_numerical_integration.protocols import EventGuard, RightHandSide
from fast_numerical_integration.testing import ScipyResult, event_times, expect_success, matched_solve_ivp, scipy_status
from fast_numerical_integration.types import FloatArray, MethodOptions

if TYPE_CHECKING:
    from fast_numerical_integration.results import DenseSolveResult, SolveResult

METHODS: tuple[MethodName, ...] = ("RK23", "RK45", "DOP853")


def zero_rhs(t: float, y: FloatArray) -> FloatArray:
    """A right-hand side that is zero."""
    return np.zeros_like(y)


def unit_drift(t: float, y: FloatArray) -> FloatArray:
    """A right-hand side that is one."""
    return np.ones_like(y)


def _event(fun: Callable[[float, FloatArray], float], terminal: bool | int = False,
           direction: float = 0.0) -> Event[[]]:
    return Event(fun, terminal, direction)


def _time_event(t_e: float, terminal: bool | int = False, direction: float = 0.0) -> Event[[]]:
    return _event(lambda t, y: t - t_e, terminal, direction)


@overload
def both(fun: RhsFunction, t_span: Sequence[float], y0: npt.ArrayLike, *, events: Events,
         dense_output: Literal[True], t_eval: npt.ArrayLike | None = None,
         **options: Unpack[MethodOptions]) -> tuple["DenseSolveResult", ScipyResult]: ...
@overload
def both(fun: RhsFunction, t_span: Sequence[float], y0: npt.ArrayLike, *, events: Events,
         dense_output: bool = False, t_eval: npt.ArrayLike | None = None,
         **options: Unpack[MethodOptions]) -> tuple["SolveResult", ScipyResult]: ...
def both(fun: RhsFunction, t_span: Sequence[float], y0: npt.ArrayLike, *, events: Events,
         dense_output: bool = False, t_eval: npt.ArrayLike | None = None,
         **options: Unpack[MethodOptions]) -> tuple["SolveResult", ScipyResult]:
    """Run our engine and SciPy, and require the same outcome."""
    ref = matched_solve_ivp(fun, t_span, y0, events=events, dense_output=dense_output, t_eval=t_eval, **options)
    res = solve_ivp(fun, t_span, y0, events=events, dense_output=dense_output, t_eval=t_eval, **options)
    assert scipy_status(res) == ref.status
    assert res.nfev == ref.nfev
    assert ref.t_events is not None
    assert [t.size for t in event_times(res)] == [t.size for t in ref.t_events]
    for a, b in zip(event_times(res), ref.t_events, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)
    return res, ref


# --- boundaries of the interval ------------------------------------------------------------

@pytest.mark.parametrize("method", METHODS)
def test_event_exactly_at_t0(method: MethodName) -> None:
    """An event that is zero at the start is reported there."""
    # g(t0) = 0 and g increasing: scipy's rule (g <= 0 <= g_new) reports t0.
    res, _ = both(unit_drift, (0.0, 2.0), [0.0], method=method,
                  events=_event(lambda t, y: y[0]))
    np.testing.assert_array_equal(res.events[0].t, [0.0])
    # With direction = -1 the same zero at t0 is not a crossing.
    res, _ = both(unit_drift, (0.0, 2.0), [0.0], method=method,
                  events=_event(lambda t, y: y[0], direction=-1))
    assert res.events[0].t.size == 0


@pytest.mark.parametrize("method", METHODS)
def test_event_exactly_at_t_end(method: MethodName) -> None:
    """An event that is zero at the end is reported there."""
    res, _ = both(zero_rhs, (0.0, 2.0), [1.0], method=method, events=_time_event(2.0))
    np.testing.assert_array_equal(res.events[0].t, [2.0])
    native = solve_ivp(zero_rhs, (0.0, 2.0), [1.0], method=method, events=TimeEvent(2.0))
    np.testing.assert_array_equal(native.events[0].t, [2.0])


@pytest.mark.parametrize("method", METHODS)
def test_terminal_event_exactly_at_t_end(method: MethodName) -> None:
    """A terminal event at the end stops the integration."""
    res, _ = both(zero_rhs, (0.0, 2.0), [1.0], method=method, events=_time_event(2.0, terminal=True))
    assert scipy_status(res) == 1
    assert res.t[-1] == 2.0


# --- several events in a single step ----------------------------------------------------------

# Zero RHS: the error estimate is 0, so steps grow 10x each time; the step
# crossing t ~ 0.1 .. 1.1 contains all three event times below.
BIG_STEP_SPAN = (0.0, 10.0)
BIG_STEP_Y0 = (1.0,)


@pytest.mark.parametrize("method", METHODS)
def test_simultaneous_events_ordered_and_truncated_at_terminal(method: MethodName) -> None:
    """Events at 0.5 (plain), 0.6 (terminal), 0.7 (plain), all in one step:
    the 0.7 root comes after termination and must be dropped."""
    evs = [_time_event(0.7), _time_event(0.6, terminal=True), _time_event(0.5)]
    res, _ = both(zero_rhs, BIG_STEP_SPAN, BIG_STEP_Y0, method=method, events=evs)
    assert scipy_status(res) == 1
    assert res.events[0].t.size == 0
    np.testing.assert_allclose(res.events[1].t, [0.6])
    np.testing.assert_allclose(res.events[2].t, [0.5])
    assert res.t[-1] == pytest.approx(0.6)
    native = solve_ivp(zero_rhs, BIG_STEP_SPAN, BIG_STEP_Y0, method=method,
                       events=[TimeEvent(0.7), TimeEvent(0.6, terminal=True), TimeEvent(0.5)])
    for a, b in zip(event_times(native), event_times(res), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-15)


@pytest.mark.parametrize("method", METHODS)
def test_simultaneous_events_backward(method: MethodName) -> None:
    """Backwards, a terminal event hides the ones past it."""
    evs = [_time_event(-0.7), _time_event(-0.6, terminal=True), _time_event(-0.5)]
    res, _ = both(zero_rhs, (0.0, -10.0), [1.0], method=method, events=evs)
    assert scipy_status(res) == 1
    assert res.events[0].t.size == 0
    np.testing.assert_allclose(res.events[1].t, [-0.6])
    np.testing.assert_allclose(res.events[2].t, [-0.5])


@pytest.mark.parametrize("method", METHODS)
def test_two_terminal_events_earliest_wins(method: MethodName) -> None:
    """The earlier of two terminal events stops the integration."""
    evs = [_time_event(0.8, terminal=True), _time_event(0.4, terminal=True)]
    res, _ = both(zero_rhs, (0.0, 10.0), [1.0], method=method, events=evs)
    assert res.t[-1] == pytest.approx(0.4)
    assert res.events[0].t.size == 0


# --- limitations shared with scipy ---------------------------------------------------------------

@pytest.mark.parametrize("method", METHODS)
def test_root_pair_inside_one_step_is_missed(method: MethodName) -> None:
    """g = (t - 0.5)(t - 0.6): both roots fall in one step, g has the same sign
    at both ends, so sign-change detection sees nothing. Same in scipy."""
    res, _ = both(zero_rhs, (0.0, 10.0), [1.0], method=method,
                  events=_event(lambda t, y: (t - 0.5) * (t - 0.6)))
    assert res.events[0].t.size == 0


@pytest.mark.parametrize("method", METHODS)
def test_root_pair_found_when_steps_are_limited(method: MethodName) -> None:
    """The fix for the above: cap max_step below the root spacing."""
    res, _ = both(zero_rhs, (0.0, 1.0), [1.0], method=method, max_step=0.05,
                  events=_event(lambda t, y: (t - 0.5) * (t - 0.6)))
    np.testing.assert_allclose(res.events[0].t, [0.5, 0.6])


@pytest.mark.parametrize("method", METHODS)
def test_odd_number_of_roots_in_one_step_reports_one(method: MethodName) -> None:
    """Three roots in one step are reported as one, as SciPy does."""
    g = _event(lambda t, y: (t - 0.4) * (t - 0.5) * (t - 0.6))
    res, _ = both(zero_rhs, (0.0, 10.0), [1.0], method=method, events=g)
    assert res.events[0].t.size == 1
    assert np.min(np.abs(res.events[0].t[0] - np.array([0.4, 0.5, 0.6]))) < 1e-12


@pytest.mark.parametrize("method", METHODS)
def test_grazing_touch_is_missed(method: MethodName) -> None:
    """g = -(t - 1)^2 touches zero at t = 1 without changing sign."""
    res, _ = both(unit_drift, (0.0, 2.0), [0.0], method=method, max_step=0.1,
                  events=_event(lambda t, y: -(t - 1.0) ** 2 - 1e-12))
    assert res.events[0].t.size == 0


# --- unusual event functions ------------------------------------------------------------------

@pytest.mark.parametrize("method", METHODS)
def test_discontinuous_event_function(method: MethodName) -> None:
    """A step function: Brent's method converges onto the jump (y = 0.5 at t = 0.5)."""
    g = _event(lambda t, y: 1.0 if y[0] > 0.5 else -1.0)
    res, _ = both(unit_drift, (0.0, 2.0), [0.0], method=method, events=g)
    assert res.events[0].t[0] == pytest.approx(0.5, abs=1e-14)


@pytest.mark.parametrize("method", METHODS)
def test_time_event_located_to_machine_precision(method: MethodName) -> None:
    """A time event is located to machine precision."""
    for t_e in (0.1, 1.0 / 3.0, 7.77):
        res = solve_ivp(zero_rhs, (0.0, 10.0), [1.0], method=method, events=TimeEvent(t_e))
        assert res.events[0].t[0] == pytest.approx(t_e, rel=8 * np.finfo(float).eps)


# --- many events, direction filters -------------------------------------------------------------

OSC = np.array([[0.0, 1.0], [-1.0, 0.0]])


def _oscillator_crossings(method: MethodName, direction: float, n_periods: int, native: bool,
                          rtol: float, atol: float) -> "SolveResult":
    fun: RightHandSide | RhsFunction
    ev: EventGuard | Event[[]]
    if native:
        fun, ev = LinearSystem(OSC), ComponentCrossing(0, direction=direction)
    else:
        fun, ev = (lambda t, y: OSC @ y), _event(lambda t, y: y[0], direction=direction)
    # x = sin t: zeros at k pi (t = 0 included, since x' > 0 there).
    return solve_ivp(fun, (0.0, 2 * np.pi * n_periods + 1.0), [0.0, 1.0], method=method,
                     events=ev, rtol=rtol, atol=atol)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("direction,expected_k", [(0, "all"), (1, "even"), (-1, "odd")])
@pytest.mark.parametrize("native", [True, False], ids=["native", "python"])
def test_direction_filters_on_long_oscillation(method: MethodName, direction: float, expected_k: str,
                                               native: bool) -> None:
    """``direction`` selects the crossings over many periods."""
    n = 50
    res = _oscillator_crossings(method, direction, n, native, rtol=1e-10, atol=1e-12)
    k = np.arange(2 * n + 1)
    if expected_k == "even":
        k = k[k % 2 == 0]
    elif expected_k == "odd":
        k = k[k % 2 == 1]
    np.testing.assert_allclose(res.events[0].t, k * np.pi, atol=1e-6)


@pytest.mark.parametrize("method", METHODS)
def test_native_and_python_events_agree_exactly(method: MethodName) -> None:
    """Native and Python events give the same times."""
    a = _oscillator_crossings(method, 0, 20, native=True, rtol=1e-8, atol=1e-10)
    b = _oscillator_crossings(method, 0, 20, native=False, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(a.events[0].t, b.events[0].t, rtol=0, atol=1e-12)
    assert a.nfev == b.nfev


@pytest.mark.parametrize("method", METHODS)
def test_backward_direction_semantics_match_scipy(method: MethodName) -> None:
    """``direction`` refers to the sign change in the order integration visits
    g, so +1 integrating backwards finds the crossings where g decreases
    with t. Same as scipy."""
    for direction in (-1, 0, 1):
        both(lambda t, y: OSC @ y, (4 * np.pi + 0.5, 0.0), [np.sin(4 * np.pi + 0.5), np.cos(4 * np.pi + 0.5)],
             method=method, rtol=1e-9, atol=1e-12, events=_event(lambda t, y: y[0], direction=direction))


@pytest.mark.parametrize("method", METHODS)
def test_terminal_count_larger_than_available_crossings(method: MethodName) -> None:
    """A count that is never reached does not stop the integration."""
    res, _ = both(lambda t, y: OSC @ y, (0.0, 3 * np.pi + 0.5), [0.0, 1.0], method=method,
                  events=_event(lambda t, y: y[0], terminal=10))
    assert scipy_status(res) == 0
    assert res.events[0].t.size == 4


@pytest.mark.parametrize("method", METHODS)
def test_event_with_t_eval_and_dense_output_after_termination(method: MethodName) -> None:
    """After a terminal event: t_eval stops at the event; dense output covers
    up to the event; y at the event matches the interpolant."""
    t_eval = np.linspace(0.0, 10.0, 101)
    res, ref = both(lambda t, y: OSC @ y, (0.0, 10.0), [0.0, 1.0], method=method, t_eval=t_eval,
                    dense_output=True, rtol=1e-9, atol=1e-12,
                    events=_event(lambda t, y: y[0], terminal=3))
    t_stop = res.events[0].t[-1]
    assert t_stop == pytest.approx(2 * np.pi, abs=1e-7)
    assert res.t.max() <= t_stop
    np.testing.assert_allclose(expect_success(res).sol(res.events[0].t), res.events[0].y.T, atol=1e-12)
    np.testing.assert_array_equal(res.t, ref.t)


@pytest.mark.parametrize("method", METHODS)
def test_root_within_rounding_of_a_step_end(method: MethodName) -> None:
    """The scan sees a sign change between a step's ends, but re-evaluated on
    the dense output both ends lie on one side. The state at a step end and
    the interpolant there can differ in the last bits, so this happens when
    the root is within rounding of the end. The root is then that end, not an
    error (scipy's brentq raises "f(a) and f(b) must have different signs")."""
    first = solve_ivp(unit_drift, (0.0, 1.0), [0.0], method=method, rtol=1e-6, atol=1e-9)
    t_end = float(first.t[len(first.t) // 2])           # an interior step end
    seen: set[float] = set()

    def event(t: float, y: FloatArray) -> float:
        # +tiny at t_end the first time (the step's own state), -tiny when
        # evaluated there again (the dense output), as rounding can make it.
        value = t - t_end + 1e-300
        if t == t_end:
            value = 1e-300 if t not in seen else -1e-300
            seen.add(t)
        return value

    sol = solve_ivp(unit_drift, (0.0, 1.0), [0.0], method=method, rtol=1e-6, atol=1e-9,
                    events=[event])
    assert scipy_status(sol) == 0
    assert sol.events[0].t.tolist() == [t_end]
