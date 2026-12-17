"""The event tests of the SciPy port (see ``test_scipy_port.py``)."""

from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from numpy.testing import (
    assert_,
    assert_allclose,
    assert_equal,
)

from fast_numerical_integration.events import Event
from fast_numerical_integration.integrators import (
    MethodName,
    solve_ivp,
)
from fast_numerical_integration.testing import (
    event_times,
    expect_success,
    scipy_status,
)
from fast_numerical_integration.types import FloatArray

if TYPE_CHECKING:
    pass
from tests.parity.scipy_port import (
    METHODS,
    both,
    compute_error,
    fun_rational,
    get_harmonic_oscillator,
    rational_events,
    sol_rational,
)


@pytest.mark.parametrize("method", METHODS)
def test_events_forward(method: MethodName) -> None:
    """Events are located as SciPy locates them, integrating forwards."""
    event_rational_1, event_rational_2, event_rational_3 = rational_events()

    res, _ = both(fun_rational, [5, 8], [1 / 3, 2 / 9], method=method,
                  events=(event_rational_1, event_rational_2))
    assert_equal(scipy_status(res), 0)
    assert_equal(res.events[0].t.size, 1)
    assert_equal(res.events[1].t.size, 1)
    assert_(5.3 < res.events[0].t[0] < 5.7)
    assert_(7.3 < res.events[1].t[0] < 7.7)
    assert_equal(res.events[0].y.shape, (1, 2))
    assert_equal(res.events[1].y.shape, (1, 2))
    assert np.isclose(event_rational_1(res.events[0].t[0], res.events[0].y[0]), 0)
    assert np.isclose(event_rational_2(res.events[1].t[0], res.events[1].y[0]), 0)

    event_rational_1.direction = 1
    event_rational_2.direction = 1
    res, _ = both(fun_rational, [5, 8], [1 / 3, 2 / 9], method=method,
                  events=(event_rational_1, event_rational_2))
    assert_equal(scipy_status(res), 0)
    assert_equal(res.events[0].t.size, 1)
    assert_equal(res.events[1].t.size, 0)
    assert_(5.3 < res.events[0].t[0] < 5.7)
    assert_equal(res.events[0].y.shape, (1, 2))
    assert_equal(res.events[1].y.shape, (0,))
    assert np.isclose(event_rational_1(res.events[0].t[0], res.events[0].y[0]), 0)

    event_rational_1.direction = -1
    event_rational_2.direction = -1
    res, _ = both(fun_rational, [5, 8], [1 / 3, 2 / 9], method=method,
                  events=(event_rational_1, event_rational_2))
    assert_equal(scipy_status(res), 0)
    assert_equal(res.events[0].t.size, 0)
    assert_equal(res.events[1].t.size, 1)
    assert_(7.3 < res.events[1].t[0] < 7.7)
    assert_equal(res.events[0].y.shape, (0,))
    assert_equal(res.events[1].y.shape, (1, 2))
    assert np.isclose(event_rational_2(res.events[1].t[0], res.events[1].y[0]), 0)

    event_rational_1.direction = 0
    event_rational_2.direction = 0
    res, _ = both(fun_rational, [5, 8], [1 / 3, 2 / 9], method=method,
                  events=(event_rational_1, event_rational_2, event_rational_3),
                  dense_output=True)
    assert_equal(scipy_status(res), 1)
    assert_equal(res.events[0].t.size, 1)
    assert_equal(res.events[1].t.size, 0)
    assert_equal(res.events[2].t.size, 1)
    assert_(5.3 < res.events[0].t[0] < 5.7)
    assert_(7.3 < res.events[2].t[0] < 7.5)
    assert_equal(res.events[0].y.shape, (1, 2))
    assert_equal(res.events[1].y.shape, (0,))
    assert_equal(res.events[2].y.shape, (1, 2))
    assert np.isclose(event_rational_1(res.events[0].t[0], res.events[0].y[0]), 0)
    assert np.isclose(event_rational_3(res.events[2].t[0], res.events[2].y[0]), 0)

    res, _ = both(fun_rational, [5, 8], [1 / 3, 2 / 9], method=method,
                  events=event_rational_1, dense_output=True)
    assert_equal(scipy_status(res), 0)
    assert_equal(res.events[0].t.size, 1)
    assert_(5.3 < res.events[0].t[0] < 5.7)
    assert_equal(res.events[0].y.shape, (1, 2))
    assert np.isclose(event_rational_1(res.events[0].t[0], res.events[0].y[0]), 0)

    # Termination by event doesn't break interpolants.
    tc = np.linspace(res.t[0], res.t[-1])
    e = compute_error(expect_success(res).sol(tc), sol_rational(tc), 1e-3, 1e-6)
    assert_(np.all(e < 5))
    assert np.allclose(sol_rational(res.events[0].t[0]), res.events[0].y[0], rtol=1e-3, atol=1e-6)


@pytest.mark.parametrize("method", METHODS)
def test_events_backward(method: MethodName) -> None:
    """Events are located as SciPy locates them, integrating backwards."""
    event_rational_1, event_rational_2, event_rational_3 = rational_events()

    res, _ = both(fun_rational, [8, 5], [4 / 9, 20 / 81], method=method,
                  events=(event_rational_1, event_rational_2))
    assert_equal(scipy_status(res), 0)
    assert_equal(res.events[0].t.size, 1)
    assert_equal(res.events[1].t.size, 1)
    assert_(5.3 < res.events[0].t[0] < 5.7)
    assert_(7.3 < res.events[1].t[0] < 7.7)
    assert_equal(res.events[0].y.shape, (1, 2))
    assert_equal(res.events[1].y.shape, (1, 2))
    assert np.isclose(event_rational_1(res.events[0].t[0], res.events[0].y[0]), 0)
    assert np.isclose(event_rational_2(res.events[1].t[0], res.events[1].y[0]), 0)

    event_rational_1.direction = -1
    event_rational_2.direction = -1
    res, _ = both(fun_rational, [8, 5], [4 / 9, 20 / 81], method=method,
                  events=(event_rational_1, event_rational_2))
    assert_equal(scipy_status(res), 0)
    assert_equal(res.events[0].t.size, 1)
    assert_equal(res.events[1].t.size, 0)
    assert_(5.3 < res.events[0].t[0] < 5.7)
    assert_equal(res.events[0].y.shape, (1, 2))
    assert_equal(res.events[1].y.shape, (0,))
    assert np.isclose(event_rational_1(res.events[0].t[0], res.events[0].y[0]), 0)

    event_rational_1.direction = 1
    event_rational_2.direction = 1
    res, _ = both(fun_rational, [8, 5], [4 / 9, 20 / 81], method=method,
                  events=(event_rational_1, event_rational_2))
    assert_equal(scipy_status(res), 0)
    assert_equal(res.events[0].t.size, 0)
    assert_equal(res.events[1].t.size, 1)
    assert_(7.3 < res.events[1].t[0] < 7.7)
    assert_equal(res.events[0].y.shape, (0,))
    assert_equal(res.events[1].y.shape, (1, 2))
    assert np.isclose(event_rational_2(res.events[1].t[0], res.events[1].y[0]), 0)

    event_rational_1.direction = 0
    event_rational_2.direction = 0
    res, _ = both(fun_rational, [8, 5], [4 / 9, 20 / 81], method=method,
                  events=(event_rational_1, event_rational_2, event_rational_3),
                  dense_output=True)
    assert_equal(scipy_status(res), 1)
    assert_equal(res.events[0].t.size, 0)
    assert_equal(res.events[1].t.size, 1)
    assert_equal(res.events[2].t.size, 1)
    assert_(7.3 < res.events[1].t[0] < 7.7)
    assert_(7.3 < res.events[2].t[0] < 7.5)
    assert_equal(res.events[0].y.shape, (0,))
    assert_equal(res.events[1].y.shape, (1, 2))
    assert_equal(res.events[2].y.shape, (1, 2))
    assert np.isclose(event_rational_2(res.events[1].t[0], res.events[1].y[0]), 0)
    assert np.isclose(event_rational_3(res.events[2].t[0], res.events[2].y[0]), 0)

    tc = np.linspace(res.t[-1], res.t[0])
    e = compute_error(expect_success(res).sol(tc), sol_rational(tc), 1e-3, 1e-6)
    assert_(np.all(e < 5))
    assert np.allclose(sol_rational(res.events[1].t[0]), res.events[1].y[0], rtol=1e-3, atol=1e-6)
    assert np.allclose(sol_rational(res.events[2].t[0]), res.events[2].y[0], rtol=1e-3, atol=1e-6)


@pytest.mark.parametrize("n_events", [3, 4])
def test_event_terminal_integer(n_events: int) -> None:
    """An integer ``terminal`` stops at that occurrence."""
    f, event = get_harmonic_oscillator()
    event.terminal = n_events
    res, _ = both(f, (0, 100), [1, 0], events=event)
    assert len(res.events[0].t) == n_events
    assert len(res.events[0].y) == n_events
    assert_allclose(res.events[0].y[:, 0], 0, atol=1e-14)


def test_event_terminal_iv() -> None:
    """An invalid ``terminal`` is treated as SciPy treats it."""
    f, event = get_harmonic_oscillator()
    args = (f, (0, 100), [1, 0])

    event.terminal = cast("int", None)    # an invalid type, accepted as SciPy accepts it
    res, _ = both(*args, events=event)
    event.terminal = 0
    ref, _ = both(*args, events=event)
    assert_allclose(event_times(res), event_times(ref))

    message = "The `terminal` attribute..."
    event.terminal = -1
    with pytest.raises(ValueError, match=message):
        solve_ivp(*args, events=event)
    event.terminal = cast("int", 3.5)
    with pytest.raises(ValueError, match=message):
        solve_ivp(*args, events=event)


@pytest.mark.parametrize("method", METHODS)
def test_t_eval_early_event(method: MethodName) -> None:
    """No output point is needed before a terminal event."""
    def at_seven(t: float, y: FloatArray) -> float:
        return t - 7

    early_event = Event(at_seven, terminal=True)

    t_eval = np.linspace(7.5, 9, 16)
    res, ref = both(fun_rational, [5, 9], [1 / 3, 2 / 9], rtol=1e-3, atol=1e-6,
                    method=method, t_eval=t_eval, events=early_event)
    assert scipy_status(res) >= 0
    assert res.message == "A termination event occurred."
    assert scipy_status(res) == 1
    # Adapted: scipy returns empty *lists* here (`not res.t`); we return empty arrays.
    assert not ref.t and not ref.y
    assert res.t.size == 0 and res.y.size == 0
    assert len(event_times(res)) == 1
    assert res.events[0].t.size == 1
    assert res.events[0].t[0] == 7
