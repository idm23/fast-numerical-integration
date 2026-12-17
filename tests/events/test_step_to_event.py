"""``step_to_event``: a terminal event reached by stepping to it, not on the
interpolant of the step that crossed it.

Where the rates are continuous but not smooth at the guard's zero (a kink), the
interpolant of a step across the kink is off by that step's error from past it,
so the state at the event carries an error the tolerance does not control.
Stepping from the step's start to the event sees only the rates before the kink.
"""

from collections.abc import Callable

import numpy as np
import pytest

from fast_numerical_integration.events import Event
from fast_numerical_integration.integrators import MethodName, integrate_hybrid, integrate_tangent
from fast_numerical_integration.testing import expect_success, scipy_status
from fast_numerical_integration.types import FloatArray

METHODS: tuple[MethodName, ...] = ("RK23", "RK45", "DOP853")


def _keep(event: int, t: float, y: FloatArray) -> FloatArray:
    return y


def _kinked(t: float, y: FloatArray) -> FloatArray:
    """x' = 1 below 1, x' = x above: from 0, x = t, then exp(t - 1) after t = 1."""
    return np.array([1.0 + max(0.0, y[0] - 1.0)])


def _minus_one(t: float, y: FloatArray) -> float:
    return y[0] - 1.0


_at_one = Event(_minus_one, terminal=True)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("rtol", [1e-6, 1e-9])
def test_a_kink_is_crossed_at_the_tolerance(method: MethodName, rtol: float) -> None:
    """Stepping to the event keeps the accuracy across a kink."""
    exact = np.exp(2.0)
    errors = {}
    for step_to in (False, True):
        r = integrate_hybrid(_kinked, (0.0, 3.0), [0.0], [_at_one], _keep, method=method, rtol=rtol,
                             atol=rtol * 1e-2, step_to_event=step_to)
        assert scipy_status(r) == 0 and r.resets.count == 1
        errors[step_to] = abs(r.y[0] - exact) / exact
        if step_to:     # recorded where it was reached: just past the kink, on the flow
            assert r.resets.t[0] == pytest.approx(1.0, abs=1e-12)
            assert r.resets.y_after[0][0] > 1.0
    assert errors[True] < 10 * rtol
    if method != "RK23":        # whose own error, not the interpolant's, dominates
        assert errors[True] < errors[False] / 5


def _spring(t: float, y: FloatArray) -> FloatArray:
    """A spring that stiffens past x = 0.5: the force has a kink there."""
    x, v = y
    return np.array([v, -x - 3.0 * max(0.0, x - 0.5)])


def _minus_half(t: float, y: FloatArray) -> float:
    return y[0] - 0.5


_at_half = Event(_minus_half, terminal=True)


@pytest.mark.parametrize("method", METHODS)
def test_each_crossing_fires_once(method: MethodName) -> None:
    """The stepped state is settled onto the guard's zero, so a crossing is not
    found again a moment later: as many events as crossings, both ways."""
    counts = {}
    for step_to in (False, True):
        r = integrate_hybrid(_spring, (0.0, 30.0), [0.0, 1.0], [_at_half], _keep, method=method, rtol=1e-9,
                             atol=1e-11, step_to_event=step_to, max_records=100)
        assert scipy_status(r) == 0
        counts[step_to] = r.resets.count
        assert np.all(np.diff(r.resets.t) > 0.1)          # half a period and more apart
    assert counts[True] == counts[False] > 6


def test_default_is_unchanged() -> None:
    """``step_to_event=False`` is the default."""
    a = integrate_hybrid(_spring, (0.0, 10.0), [0.0, 1.0], [_at_half], _keep, method="DOP853", rtol=1e-9,
                         atol=1e-11)
    b = integrate_hybrid(_spring, (0.0, 10.0), [0.0, 1.0], [_at_half], _keep, method="DOP853", rtol=1e-9,
                         atol=1e-11, step_to_event=False)
    assert np.array_equal(a.y, b.y) and a.nfev == b.nfev


def test_tangent_across_a_kink() -> None:
    """The rates are continuous at the kink, so the tangent passes it unchanged:
    d x(3) / d x0 = exp(3 - (1 - x0)) = x(3)."""
    def jac(t: float, y: FloatArray) -> FloatArray:
        return np.array([[1.0 if y[0] > 1.0 else 0.0]])

    r = expect_success(integrate_tangent(_kinked, (0.0, 3.0), [0.0], jac, events=[_at_one], reset=_keep, rtol=1e-10,
                          atol=1e-12, tangent_rtol=1e-10, tangent_atol=1e-12, step_to_event=True))
    assert scipy_status(r) == 0
    assert r.y[0] == pytest.approx(np.exp(2.0), rel=1e-9)
    assert r.X[0, 0] == pytest.approx(np.exp(2.0), rel=1e-7)


def _quantized(guard: Callable[[float, FloatArray], float], q: float) -> Event[[]]:
    """``guard`` rounded to multiples of ``q``: a guard with rounding noise, flat over
    a small interval about its zero (as one computed through long sums)."""
    def g(t: float, y: FloatArray) -> float:
        return float(np.round(guard(t, y) / q) * q)
    return Event(g, terminal=True)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("q", [2.0 ** -36, 2.0 ** -30])
def test_a_guard_at_its_rounding_fires_once(method: MethodName, q: float) -> None:
    """Near its zero the secant along the flow meets equal guard values: that is
    the guard's resolution, not a flow along which it does not move. The state
    still crosses, so each crossing fires once."""
    r = integrate_hybrid(_kinked, (0.0, 3.0), [0.0], [_quantized(_at_one, q)], _keep, method=method,
                         rtol=1e-9, atol=1e-11, step_to_event=True)
    assert scipy_status(r) == 0 and r.resets.count == 1
    assert r.resets.y_after[0][0] > 1.0
    r = integrate_hybrid(_spring, (0.0, 30.0), [0.0, 1.0], [_quantized(_at_half, q)], _keep, method=method,
                         rtol=1e-9, atol=1e-11, step_to_event=True, max_records=100)
    assert scipy_status(r) == 0
    assert np.all(np.diff(r.resets.t) > 0.1)
    clean = integrate_hybrid(_spring, (0.0, 30.0), [0.0, 1.0], [_at_half], _keep, method=method, rtol=1e-9,
                             atol=1e-11, step_to_event=True, max_records=100)
    assert r.resets.count == clean.resets.count
