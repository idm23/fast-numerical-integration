"""``step_to_event``: a terminal event reached by stepping to it, not on the
interpolant of the step that crossed it.

Where the rates are continuous but not smooth at the guard's zero (a kink), the
interpolant of a step across the kink is off by that step's error from past it,
so the state at the event carries an error the tolerance does not control.
Stepping from the step's start to the event sees only the rates before the kink.
"""

import numpy as np
import pytest

from fast_numerical_integration.integrators import integrate_hybrid, integrate_tangent

METHODS = ("RK23", "RK45", "DOP853")


def _keep(event, t, y):
    return y


def _kinked(t, y):
    """x' = 1 below 1, x' = x above: from 0, x = t, then exp(t - 1) after t = 1."""
    return np.array([1.0 + max(0.0, y[0] - 1.0)])


def _at_one(t, y):
    return y[0] - 1.0


_at_one.terminal = True


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("rtol", [1e-6, 1e-9])
def test_a_kink_is_crossed_at_the_tolerance(method, rtol):
    exact = np.exp(2.0)
    errors = {}
    for step_to in (False, True):
        r = integrate_hybrid(_kinked, (0.0, 3.0), [0.0], [_at_one], _keep, method=method, rtol=rtol,
                             atol=rtol * 1e-2, step_to_event=step_to)
        assert r.status == 0 and r.n_resets == 1
        errors[step_to] = abs(r.y[0] - exact) / exact
        if step_to:     # recorded where it was reached: just past the kink, on the flow
            assert r.t_resets[0] == pytest.approx(1.0, abs=1e-12)
            assert r.y_after_resets[0][0] > 1.0
    assert errors[True] < 10 * rtol
    if method != "RK23":        # whose own error, not the interpolant's, dominates
        assert errors[True] < errors[False] / 5


def _spring(t, y):
    """A spring that stiffens past x = 0.5: the force has a kink there."""
    x, v = y
    return np.array([v, -x - 3.0 * max(0.0, x - 0.5)])


def _at_half(t, y):
    return y[0] - 0.5


_at_half.terminal = True


@pytest.mark.parametrize("method", METHODS)
def test_each_crossing_fires_once(method):
    """The stepped state is settled onto the guard's zero, so a crossing is not
    found again a moment later: as many events as crossings, both ways."""
    counts = {}
    for step_to in (False, True):
        r = integrate_hybrid(_spring, (0.0, 30.0), [0.0, 1.0], [_at_half], _keep, method=method, rtol=1e-9,
                             atol=1e-11, step_to_event=step_to, max_records=100)
        assert r.status == 0
        counts[step_to] = r.n_resets
        assert np.all(np.diff(r.t_resets) > 0.1)          # half a period and more apart
    assert counts[True] == counts[False] > 6


def test_default_is_unchanged():
    a = integrate_hybrid(_spring, (0.0, 10.0), [0.0, 1.0], [_at_half], _keep, method="DOP853", rtol=1e-9,
                         atol=1e-11)
    b = integrate_hybrid(_spring, (0.0, 10.0), [0.0, 1.0], [_at_half], _keep, method="DOP853", rtol=1e-9,
                         atol=1e-11, step_to_event=False)
    assert np.array_equal(a.y, b.y) and a.nfev == b.nfev


def test_tangent_across_a_kink():
    """The rates are continuous at the kink, so the tangent passes it unchanged:
    d x(3) / d x0 = exp(3 - (1 - x0)) = x(3)."""
    jac = lambda t, y: np.array([[1.0 if y[0] > 1.0 else 0.0]])
    r = integrate_tangent(_kinked, (0.0, 3.0), [0.0], jac, events=[_at_one], reset=_keep, rtol=1e-10,
                          atol=1e-12, tangent_rtol=1e-10, tangent_atol=1e-12, step_to_event=True)
    assert r.status == 0
    assert r.y[0] == pytest.approx(np.exp(2.0), rel=1e-9)
    assert r.X[0, 0] == pytest.approx(np.exp(2.0), rel=1e-7)


def _quantized(guard, q):
    """``guard`` rounded to multiples of ``q``: a guard with rounding noise, flat over
    a small interval about its zero (as one computed through long sums)."""
    def g(t, y):
        return np.round(guard(t, y) / q) * q
    g.terminal = True
    return g


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("q", [2.0 ** -36, 2.0 ** -30])
def test_a_guard_at_its_rounding_fires_once(method, q):
    """Near its zero the secant along the flow meets equal guard values: that is
    the guard's resolution, not a flow along which it does not move. The state
    still crosses, so each crossing fires once."""
    r = integrate_hybrid(_kinked, (0.0, 3.0), [0.0], [_quantized(_at_one, q)], _keep, method=method,
                         rtol=1e-9, atol=1e-11, step_to_event=True)
    assert r.status == 0 and r.n_resets == 1
    assert r.y_after_resets[0][0] > 1.0
    r = integrate_hybrid(_spring, (0.0, 30.0), [0.0, 1.0], [_quantized(_at_half, q)], _keep, method=method,
                         rtol=1e-9, atol=1e-11, step_to_event=True, max_records=100)
    assert r.status == 0
    assert np.all(np.diff(r.t_resets) > 0.1)
    clean = integrate_hybrid(_spring, (0.0, 30.0), [0.0, 1.0], [_at_half], _keep, method=method, rtol=1e-9,
                             atol=1e-11, step_to_event=True, max_records=100)
    assert r.n_resets == clean.n_resets
