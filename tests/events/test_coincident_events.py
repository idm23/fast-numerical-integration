"""Guards with a root at the same instant: each fires once, and integration goes on."""

from collections.abc import Callable

import numpy as np
import pytest

from fast_numerical_integration.events import Event
from fast_numerical_integration.integrators import MethodName, integrate_hybrid, solve_hybrid
from fast_numerical_integration.results import IntegrateResult, SolveResult
from fast_numerical_integration.testing import scipy_status
from fast_numerical_integration.types import FloatArray, Options

METHODS: tuple[MethodName, ...] = ("RK23", "RK45", "DOP853")
OPTIONS: Options = {"rtol": 1e-10, "atol": 1e-12}
MAX_RESETS = 200


def _guard(k: int, level: float = 0.3) -> Event[[]]:
    def guard(t: float, y: FloatArray) -> float:
        return y[k] - level
    return Event(guard, terminal=True)


def _keep(event: int, t: float, y: FloatArray) -> FloatArray:
    return y


@pytest.mark.parametrize("driver", [solve_hybrid, integrate_hybrid],
                         ids=["solve_hybrid", "integrate_hybrid"])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("flow", [lambda t: 1.0, np.cos], ids=["straight", "curved"])
@pytest.mark.parametrize("n", [2, 3, 6])
def test_each_guard_at_one_instant_fires_once(driver: Callable[..., SolveResult | IntegrateResult], method: MethodName,
                                              flow: Callable[[float], float], n: int) -> None:
    """Guards that cross together each fire once."""
    s = driver(lambda t, y: np.full(n, flow(t)), (0, 1), np.zeros(n),
               [_guard(k) for k in range(n)], _keep, method=method, max_resets=MAX_RESETS, **OPTIONS)
    assert scipy_status(s) == 0
    assert sorted(s.resets.events) == list(range(n))
    assert np.ptp(s.resets.t) < 1e-9


@pytest.mark.parametrize("method", METHODS)
def test_coincident_guards_fire_again_on_later_crossings(method: MethodName) -> None:
    """Guards that crossed together fire on their next crossing too."""
    # Up through the level near 0.3, and back down through it near 2.84.
    s = solve_hybrid(lambda t, y: np.full(2, np.cos(t)), (0, 3), np.zeros(2),
                     [_guard(0), _guard(1)], _keep, method=method, max_resets=MAX_RESETS, **OPTIONS)
    assert scipy_status(s) == 0
    assert sorted(s.resets.events) == [0, 0, 1, 1]
    expected = np.array([np.arcsin(0.3)] * 2 + [np.pi - np.arcsin(0.3)] * 2)
    assert np.sort(s.resets.t) == pytest.approx(expected, abs=1e-7)


def test_a_reset_acts_on_the_state_each_guard_saw() -> None:
    """Each coincident guard's reset is applied."""
    # Each fired guard adds to its own component, so a lost guard would show in the result.
    def kick(event: int, t: float, y: FloatArray) -> FloatArray:
        y = y.copy()
        y[2 + event] += 1.0
        return y

    s = solve_hybrid(lambda t, y: np.array([1.0, 1.0, 0.0, 0.0]), (0, 1), np.zeros(4),
                     [_guard(0), _guard(1)], kick, max_resets=MAX_RESETS, **OPTIONS)
    assert scipy_status(s) == 0
    assert s.y[2:, -1] == pytest.approx([1.0, 1.0])


def test_a_reset_that_clears_the_other_guard_does_not_fire_it() -> None:
    """A guard moved off its level by a reset does not fire."""
    # The first guard's reset moves both states back below the level.
    def back(event: int, t: float, y: FloatArray) -> FloatArray:
        return y - 0.1

    s = solve_hybrid(lambda t, y: np.ones(2), (0, 0.32), np.zeros(2),
                     [_guard(0), _guard(1)], back, max_resets=MAX_RESETS, **OPTIONS)
    assert scipy_status(s) == 0
    assert len(s.resets.t) == 1


def test_near_but_distinct_roots_stay_distinct() -> None:
    """Roots close together are not merged."""
    gap = 1e-6
    s = solve_hybrid(lambda t, y: np.ones(2), (0, 1), np.array([0.0, -gap]),
                     [_guard(0), _guard(1)], _keep, max_resets=MAX_RESETS, **OPTIONS)
    assert list(s.resets.events) == [0, 1]
    assert s.resets.t[1] - s.resets.t[0] == pytest.approx(gap, rel=1e-6)


def test_an_earlier_nonterminal_event_is_not_reported_twice() -> None:
    """An event before a guard in the same step is recorded once."""
    def seen(t: float, y: FloatArray) -> float:
        return y[0] - 0.1

    s = solve_hybrid(lambda t, y: np.ones(1), (0, 1), np.zeros(1), [seen, _guard(0)], _keep,
                     first_step=0.5, max_resets=MAX_RESETS, rtol=1e-10, atol=1e-12)
    assert scipy_status(s) == 0
    assert len(s.events[0].t) == 1 and s.events[0].t[0] == pytest.approx(0.1)
