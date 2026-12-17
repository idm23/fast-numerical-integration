"""Event detection beyond scipy: splitting a step at located roots, and
``event_detection="interior"``.

Most cases integrate ``y' = 1`` over (0, 10) in a single step
(``first_step=10``: the error estimate is zero, so the step is accepted), so
exactly what the detector sees inside one step is under test. ``y = t``, so an
event written in ``y`` has its roots at known times.
"""

from collections.abc import Callable
from typing import cast

import numpy as np
import pytest

from fast_numerical_integration.events import Event
from fast_numerical_integration.integrators import (
    ComponentCrossing,
    EventDetection,
    MethodName,
    ScaleComponent,
    integrate,
    integrate_hybrid,
    solve_hybrid,
    solve_ivp,
)
from fast_numerical_integration.problems import native
from fast_numerical_integration.results import SolveResult
from fast_numerical_integration.testing import event_times, expect_success, scipy_status
from fast_numerical_integration.types import FloatArray, MethodOptions

METHODS = ("RK23", "RK45", "DOP853")


def unit_drift(t: float, y: FloatArray) -> FloatArray:
    """A right-hand side that is one."""
    return np.ones_like(y)


def _event(fun: Callable[[float, FloatArray], float], terminal: bool | int = False,
           direction: float = 0.0) -> Event[[]]:
    return Event(fun, terminal, direction)


def _pair(lo: float, hi: float, terminal: bool | int = False, direction: float = 0.0) -> Event[[]]:
    """Negative on (lo, hi), positive outside: a pair of crossings."""
    return _event(lambda t, y: (y[0] - lo) * (y[0] - hi), terminal, direction)


def _at(t_e: float, terminal: bool | int = False, direction: float = 0.0) -> Event[[]]:
    return _event(lambda t, y: y[0] - t_e, terminal, direction)


def _keep(e: float, t: float, y: FloatArray) -> FloatArray:
    return y


# --- splitting a step at located roots ------------------------------------------------------------

@pytest.mark.parametrize("method", METHODS)
def test_scipy_misses_both_roots_of_a_pair_in_one_step(method: MethodName) -> None:
    """The baseline: a pair inside one step, with no other event, is unseen."""
    res = solve_ivp(unit_drift, (0, 10), [0.0], method=method, events=_pair(4, 8), first_step=10.0)
    assert res.nfev < 30 and res.events[0].t.size == 0


@pytest.mark.parametrize("method", METHODS)
def test_a_root_splits_the_step_for_other_events(method: MethodName) -> None:
    """A non-terminal event at 6 splits the step: the pair (4, 8) around it,
    invisible at the step ends, is found on both pieces, in time order."""
    res = solve_ivp(unit_drift, (0, 10), [0.0], method=method,
                    events=[_at(6), _pair(4, 8)], first_step=10.0)
    np.testing.assert_allclose(res.events[0].t, [6.0], rtol=1e-14)
    np.testing.assert_allclose(res.events[1].t, [4.0, 8.0], rtol=1e-14)
    out = integrate(unit_drift, (0, 10), [0.0], method=method,
                    events=[_at(6), _pair(4, 8)], first_step=10.0)
    np.testing.assert_array_equal(out.events[1].t, res.events[1].t)


@pytest.mark.parametrize("method", METHODS)
def test_hidden_terminal_root_before_another_root_ends_the_step(method: MethodName) -> None:
    """The terminal event at 4 is hidden at the step ends but comes before the
    root at 6: the integration stops at 4, and the event at 6 never happens."""
    res = solve_ivp(unit_drift, (0, 10), [0.0], method=method,
                    events=[_at(6), _pair(4, 8, terminal=True)], first_step=10.0)
    assert scipy_status(res) == 1
    assert res.t[-1] == pytest.approx(4.0, rel=1e-14)
    assert res.events[0].t.size == 0
    np.testing.assert_allclose(res.events[1].t, [4.0], rtol=1e-14)


@pytest.mark.parametrize("method", METHODS)
def test_crossing_before_a_reset_is_not_lost(method: MethodName) -> None:
    """A guard at 6 cuts the step. The other event crossed at 4, inside the
    part that was integrated, and crosses back at 8, after the reset. Both
    crossings are found; before, the one at 4 was dropped at the reset."""
    for driver in (solve_hybrid, integrate_hybrid):
        res = driver(unit_drift, (0, 10), [0.0], [_at(6, terminal=True), _pair(4, 8)], _keep,
                     method=method, first_step=10.0)
        assert scipy_status(res) == 0
        np.testing.assert_allclose(res.resets.t, [6.0], rtol=1e-14)
        np.testing.assert_allclose(res.events[1].t, [4.0, 8.0], rtol=1e-14)


@pytest.mark.parametrize("method", METHODS)
def test_direction_applies_to_split_pieces(method: MethodName) -> None:
    """``direction`` holds where another event splits the step."""
    res = solve_ivp(unit_drift, (0, 10), [0.0], method=method,
                    events=[_at(6), _pair(4, 8, direction=1)], first_step=10.0)
    np.testing.assert_allclose(res.events[1].t, [8.0], rtol=1e-14)


@pytest.mark.parametrize("method", METHODS)
def test_simultaneous_roots_are_reported_in_index_order(method: MethodName) -> None:
    """Events at one time are reported in their order."""
    res = integrate(unit_drift, (0, 10), [0.0], method=method,
                    events=[_at(5), _at(5), _pair(3, 7)], first_step=10.0)
    np.testing.assert_allclose(res.events[0].t, [5.0])
    np.testing.assert_allclose(res.events[1].t, [5.0])
    np.testing.assert_allclose(res.events[2].t, [3.0, 7.0], rtol=1e-14)


# --- event_detection="interior" -------------------------------------------------------------------

@pytest.mark.parametrize("method", METHODS)
def test_interior_points_find_a_pair_in_one_step(method: MethodName) -> None:
    """Interior detection finds two crossings inside one step."""
    for driver in (solve_ivp, integrate):
        res = driver(unit_drift, (0, 10), [0.0], method=method, events=_pair(4, 8),
                     event_detection="interior", n_interior=1, first_step=10.0)
        np.testing.assert_allclose(res.events[0].t, [4.0, 8.0], rtol=1e-14)


@pytest.mark.parametrize("method", METHODS)
def test_interior_points_resolve_pairs_down_to_their_spacing(method: MethodName) -> None:
    """Test points at k * 10 / (n + 1): the pair (4.4, 4.6) is found once a
    point lands inside it, and missed while none does."""
    pair = _pair(4.4, 4.6)
    kw: MethodOptions = {"method": method, "first_step": 10.0}
    res = solve_ivp(unit_drift, (0, 10), [0.0], events=pair, event_detection="interior", n_interior=4, **kw)
    assert res.events[0].t.size == 0
    res = solve_ivp(unit_drift, (0, 10), [0.0], events=pair, event_detection="interior", n_interior=19,
                    **kw)   # a point at 4.5
    np.testing.assert_allclose(res.events[0].t, [4.4, 4.6], rtol=1e-14)


@pytest.mark.parametrize("method", METHODS)
def test_interior_backward_in_time(method: MethodName) -> None:
    """Interior detection works backwards."""
    res = solve_ivp(unit_drift, (10, 0), [10.0], method=method, events=_pair(4, 8),
                    event_detection="interior", first_step=10.0)
    np.testing.assert_allclose(res.events[0].t, [8.0, 4.0], rtol=1e-14)


@pytest.mark.parametrize("method", METHODS)
def test_interior_terminal_pair_stops_at_the_first_root(method: MethodName) -> None:
    """Of two crossings in a step, the first one stops."""
    res = solve_ivp(unit_drift, (0, 10), [0.0], method=method,
                    events=_pair(4, 8, terminal=True), event_detection="interior", first_step=10.0)
    assert scipy_status(res) == 1 and res.t[-1] == pytest.approx(4.0, rel=1e-14)


def test_interior_cost() -> None:
    """DOP853 builds its interpolant with 3 extra RHS evaluations per step;
    RK23 and RK45 build theirs from the stages they already have."""
    def osc(t: float, y: FloatArray) -> list[float]:
        return [y[1], -y[0]]

    ev = _event(lambda t, y: y[0] - 2.0)       # never crosses: no interpolant needed
    costs: tuple[tuple[MethodName, int], ...] = (("RK23", 0), ("RK45", 0), ("DOP853", 3))
    for method, extra in costs:
        a = solve_ivp(osc, (0, 20), [1.0, 0.0], method=method, events=ev, rtol=1e-8)
        b = solve_ivp(osc, (0, 20), [1.0, 0.0], method=method, events=ev, rtol=1e-8,
                      event_detection="interior")
        assert b.n_accepted == a.n_accepted
        assert b.nfev == a.nfev + extra * a.n_accepted
        np.testing.assert_array_equal(b.y, a.y)       # same steps


def test_interior_agrees_with_endpoints_on_the_bouncing_ball() -> None:
    """Guards with reset maps (and their post-reset probes) under interior detection."""
    ball = native.LinearSystem([[0.0, 1.0], [0.0, 0.0]], [0.0, -9.81])

    def run(event_detection: EventDetection, n_interior: int = 4) -> SolveResult:
        return solve_hybrid(ball, (0, 3.0), [1.0, 0.0],
                            ComponentCrossing(0, 0.0, terminal=True, direction=-1),
                            ScaleComponent(1, -0.8), method="DOP853", rtol=1e-10, atol=1e-12,
                            event_detection=event_detection, n_interior=n_interior)

    a, b = run("endpoints"), run("interior", n_interior=8)
    assert a.resets.t.size == b.resets.t.size > 5
    np.testing.assert_allclose(b.resets.t, a.resets.t, rtol=1e-12)


def test_validation() -> None:
    """Invalid options raise."""
    with pytest.raises(ValueError, match="event_detection"):
        solve_ivp(unit_drift, (0, 1), [0.0], event_detection=cast("EventDetection", "everywhere"))
    with pytest.raises(ValueError, match="n_interior"):
        solve_ivp(unit_drift, (0, 1), [0.0], event_detection="interior", n_interior=0)
    with pytest.raises(ValueError, match="event_detection"):
        integrate(unit_drift, (0, 1), [0.0], event_detection=cast("EventDetection", None))


@pytest.mark.parametrize("method", METHODS)
def test_roots_on_test_points_are_reported_once(method: MethodName) -> None:
    """n_interior=4 puts test points at 2, 4, 6, 8: the roots 4 and 8 sit
    exactly on them, where g is exactly zero."""
    for span, y0, expected in (((0, 10), 0.0, [4.0, 8.0]), ((10, 0), 10.0, [8.0, 4.0])):
        res = solve_ivp(unit_drift, span, [y0], method=method, events=_pair(4, 8),
                        event_detection="interior", n_interior=4, first_step=10.0)
        np.testing.assert_allclose(res.events[0].t, expected, rtol=1e-14)


@pytest.mark.parametrize("method", METHODS)
def test_interior_roots_are_true_roots_and_extend_endpoint_roots(method: MethodName) -> None:
    """y = cos t with loose tolerances (long steps): events y = c for c near 1
    cross in pairs close to each peak. Interior detection reports only roots
    of the computed trajectory, in order, and every root endpoint detection
    reports (both take the same steps). RK23 at this tolerance damps the
    amplitude, so its peaks never return close to 1 and it misses no pairs;
    the one-step tests above cover it."""
    def osc(t: float, y: FloatArray) -> list[float]:
        return [y[1], -y[0]]

    levels = (0.5, 0.9, 0.97, 0.995)
    evs = [_at(c) for c in levels]
    kw: MethodOptions = {"method": method, "rtol": 1e-3, "atol": 1e-6}
    a = solve_ivp(osc, (0, 40), [1.0, 0.0], events=evs, dense_output=True, **kw)
    b = expect_success(solve_ivp(osc, (0, 40), [1.0, 0.0], events=evs, dense_output=True, event_detection="interior",
                  n_interior=6, **kw))
    found_more = False
    for c, ta, tb in zip(levels, event_times(a), event_times(b), strict=True):
        assert np.all(np.diff(tb) > 0)
        np.testing.assert_allclose(b.sol(tb)[0], c, atol=1e-12)
        assert all(np.min(np.abs(tb - x)) < 1e-12 for x in ta)
        found_more |= tb.size > ta.size
    assert found_more or method == "RK23"
