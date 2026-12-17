"""Tests for the solve_ivp features beyond plain stepping.

Covers t_eval, dense output (OdeSolution), events, vectorized, per-component
rtol, option validation and the stepper API, all checked against
:func:`scipy.integrate.solve_ivp`. The RHS evaluation counts must match
exactly. Interpolated values must agree to round-off, since both engines take
the same steps and use the same interpolants.

Exact comparisons (RHS evaluation counts, step sequences) are made against
SciPy run with our summation order (``testing.matched_solve_ivp``), which is
bit-identical to our engine on every platform. Stock SciPy's rounding varies
with the platform's SIMD kernels and C runtime, so its exact counts can move
in rounding-sensitive regimes (seen on Linux aarch64, macOS and Windows CI).
"""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Never, cast

import numpy as np
import pytest
import scipy.integrate as si

from fast_numerical_integration import integrators
from fast_numerical_integration.events import Event
from fast_numerical_integration.integrators import (
    ComponentCrossing,
    EventFunction,
    MethodName,
    OdeSolution,
    solve_ivp,
)
from fast_numerical_integration.protocols import EventGuard
from fast_numerical_integration.results import (
    DenseSolveSuccess,
    FailureReason,
    SolveFailure,
    SolveResult,
    SolveSuccess,
    Stop,
)
from fast_numerical_integration.testing import (
    ScipyResult,
    event_states,
    event_times,
    expect_success,
    matched_solve_ivp,
    scipy_status,
)
from fast_numerical_integration.three_body import ThreeBodySystem, figure_eight_system
from fast_numerical_integration.types import FloatArray, MethodOptions, Options

if TYPE_CHECKING:
    from fast_numerical_integration.results import SolveResult

METHODS: tuple[MethodName, ...] = ("RK23", "RK45", "DOP853")
TOL: Options = {"rtol": 1e-9, "atol": 1e-11}


@pytest.fixture(scope="module")
def system() -> ThreeBodySystem:
    """The figure-eight three-body system."""
    return figure_eight_system()


def _spans(system: ThreeBodySystem) -> list[tuple[float, float]]:
    return [(0.0, system.period), (system.period, 0.0)]


def _close(a: FloatArray | float, b: FloatArray | float, atol: float = 1e-10) -> None:
    np.testing.assert_allclose(a, b, rtol=0, atol=atol)


# --- t_eval -------------------------------------------------------------------

@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("backward", [False, True], ids=["fwd", "bwd"])
def test_t_eval_matches_scipy(system: ThreeBodySystem, method: MethodName, backward: bool) -> None:
    """Output times give SciPy's solution and counts."""
    span = _spans(system)[backward]
    t_eval = np.linspace(span[0], span[1], 57)
    ref = matched_solve_ivp(system.rhs, span, system.y0, method=method, t_eval=t_eval, **TOL)
    sol = expect_success(solve_ivp(system.native_rhs(), span, system.y0, method=method, t_eval=t_eval, **TOL))
    assert sol.nfev == ref.nfev
    np.testing.assert_array_equal(sol.t, ref.t)
    assert sol.y.shape == ref.y.shape == (12, 57)
    _close(sol.y, ref.y)
    assert not isinstance(sol, DenseSolveSuccess) and not sol.events


def test_t_eval_subset_of_interval(system: ThreeBodySystem) -> None:
    """Output times need not reach the ends of the interval."""
    t_eval = [1.0, 2.0, 2.5]
    ref = matched_solve_ivp(system.rhs, (0.0, system.period), system.y0, method="DOP853", t_eval=t_eval, **TOL)
    sol = solve_ivp(system.rhs, (0.0, system.period), system.y0, method="DOP853", t_eval=t_eval, **TOL)
    assert sol.nfev == ref.nfev
    _close(sol.y, ref.y)


def test_t_eval_validation() -> None:
    """Invalid output times raise."""
    def f(t: float, y: FloatArray) -> FloatArray:
        return -y

    with pytest.raises(ValueError, match="1-dimensional"):
        solve_ivp(f, (0, 1), [1.0], t_eval=[[0.5]])
    with pytest.raises(ValueError, match="within `t_span`"):
        solve_ivp(f, (0, 1), [1.0], t_eval=[0.5, 1.5])
    with pytest.raises(ValueError, match="properly sorted"):
        solve_ivp(f, (0, 1), [1.0], t_eval=[0.5, 0.2])
    with pytest.raises(ValueError, match="properly sorted"):
        solve_ivp(f, (1, 0), [1.0], t_eval=[0.2, 0.5])


# --- dense output ---------------------------------------------------------------

@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("backward", [False, True], ids=["fwd", "bwd"])
def test_dense_output_matches_scipy(system: ThreeBodySystem, method: MethodName, backward: bool) -> None:
    """The interpolant matches SciPy's, inside and outside the interval."""
    span = _spans(system)[backward]
    ref = matched_solve_ivp(system.rhs, span, system.y0, method=method, dense_output=True, **TOL)
    sol = expect_success(solve_ivp(system.native_rhs(), span, system.y0, method=method, dense_output=True, **TOL))
    assert sol.nfev == ref.nfev
    assert ref.sol is not None
    assert isinstance(sol.sol, OdeSolution)
    assert sol.sol.n_segments == ref.sol.n_segments
    np.testing.assert_allclose(sol.sol.ts, ref.sol.ts, rtol=1e-4, atol=1e-6)
    assert (sol.sol.t_min, sol.sol.t_max) == (ref.sol.t_min, ref.sol.t_max)

    # Random points, the breakpoints themselves, and slight extrapolation.
    rng = np.random.default_rng(1)
    tq = np.concatenate([rng.uniform(0, system.period, 300), ref.sol.ts[::7], [-0.01, system.period + 0.01]])
    _close(sol.sol(tq), ref.sol(tq), atol=1e-9)
    assert sol.sol(1.234).shape == (12,)
    _close(sol.sol(1.234), ref.sol(1.234), atol=1e-9)
    assert sol.sol(tq).shape == (12, tq.size)
    # The interpolant reproduces the stored step values.
    _close(sol.sol(sol.t), sol.y, atol=1e-12)


def test_dense_output_with_t_eval_uses_step_breakpoints(system: ThreeBodySystem) -> None:
    """The interpolant's breakpoints are the steps, not ``t_eval``."""
    t_eval = np.linspace(0, system.period, 11)
    kw: MethodOptions = {"method": "RK45", **TOL}
    ref = matched_solve_ivp(system.rhs, (0.0, system.period), system.y0, t_eval=t_eval, dense_output=True, **kw)
    sol = expect_success(solve_ivp(system.native_rhs(), (0.0, system.period), system.y0, t_eval=t_eval,
                                   dense_output=True, **kw))
    assert sol.nfev == ref.nfev
    assert ref.sol is not None
    assert sol.t.shape == (11,)
    assert sol.sol.n_segments == ref.sol.n_segments
    _close(sol.sol(np.linspace(0, system.period, 99)), ref.sol(np.linspace(0, system.period, 99)), atol=1e-9)


def test_dense_output_zero_length_interval() -> None:
    """An empty interval still gives an interpolant."""
    ref = matched_solve_ivp(lambda t, y: -y, (1.0, 1.0), [1.0, 2.0], dense_output=True)
    sol = expect_success(solve_ivp(lambda t, y: -y, (1.0, 1.0), [1.0, 2.0], dense_output=True))
    assert ref.sol is not None
    np.testing.assert_array_equal(sol.t, ref.t)
    np.testing.assert_array_equal(sol.sol(1.0), ref.sol(1.0))
    np.testing.assert_array_equal(sol.sol([1.0, 1.0]), ref.sol([1.0, 1.0]))


def test_ode_solution_validation() -> None:
    """Inconsistent breakpoints and segments raise."""
    with pytest.raises(ValueError, match="strictly"):
        OdeSolution([0.0, 1.0, 0.5], np.zeros((2, 2 + 1 + 4)), 0, 1, 4)
    with pytest.raises(ValueError, match="don't match"):
        OdeSolution([0.0, 1.0], np.zeros((2, 2 + 1 + 4)), 0, 1, 4)
    sol = expect_success(solve_ivp(lambda t, y: -y, (0, 1), [1.0], dense_output=True))
    with pytest.raises(ValueError, match="1-D"):
        sol.sol(np.zeros((2, 2)))


# --- events --------------------------------------------------------------------

def _crossing_events() -> list[Event[[]]]:
    def y1(t: float, y: FloatArray) -> float:
        return y[1]

    def x2(t: float, y: FloatArray) -> float:
        return y[2]

    def vx1(t: float, y: FloatArray) -> float:
        return y[6]

    return [Event(y1), Event(x2, direction=1), Event(vx1, direction=-1)]


def _native_crossing_events() -> list[ComponentCrossing]:
    return [ComponentCrossing(1), ComponentCrossing(2, direction=1), ComponentCrossing(6, direction=-1)]


def _assert_events_match(sol: "SolveResult", ref: ScipyResult) -> None:
    assert ref.t_events is not None and ref.y_events is not None
    assert len(event_times(sol)) == len(ref.t_events)
    for te, te_ref, ye, ye_ref in zip(event_times(sol), ref.t_events, event_states(sol), ref.y_events, strict=True):
        assert te.shape == te_ref.shape
        assert ye.shape == ye_ref.shape
        if te.size:
            _close(te, te_ref, atol=1e-11)
            _close(ye, ye_ref, atol=1e-10)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("backward", [False, True], ids=["fwd", "bwd"])
@pytest.mark.parametrize("native", [False, True], ids=["pyevent", "native"])
def test_events_match_scipy(system: ThreeBodySystem, method: MethodName, backward: bool, native: bool) -> None:
    """Events match SciPy's, native or in Python."""
    span = _spans(system)[backward]
    ref = matched_solve_ivp(system.rhs, span, system.y0, method=method, events=_crossing_events(), **TOL)
    events: Sequence[EventGuard | Event[[]]] = _native_crossing_events() if native else _crossing_events()
    sol = solve_ivp(system.native_rhs(), span, system.y0, method=method, events=events, **TOL)
    assert scipy_status(sol) == ref.status == 0
    assert sol.nfev == ref.nfev
    assert sum(te.size for te in event_times(sol)) > 0
    _assert_events_match(sol, ref)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("terminal", [True, 2, 3])
def test_terminal_events_match_scipy(system: ThreeBodySystem, method: MethodName, terminal: bool | int) -> None:
    """Terminal events stop where SciPy stops."""
    def y1(t: float, y: FloatArray) -> float:
        return y[1]

    def x1_half(t: float, y: FloatArray) -> float:
        return y[0] - 0.5

    t_eval = np.linspace(0, system.period, 200)
    kw: MethodOptions = {"method": method, **TOL}
    ref = matched_solve_ivp(system.rhs, (0.0, system.period), system.y0, events=[Event(y1, terminal), x1_half],
                            dense_output=True, t_eval=t_eval, **kw)
    native = [ComponentCrossing(1, terminal=terminal), ComponentCrossing(0, 0.5)]
    sol = expect_success(solve_ivp(system.native_rhs(), (0.0, system.period), system.y0, events=native,
                                   dense_output=True, t_eval=t_eval, **kw))
    assert ref.sol is not None

    assert scipy_status(sol) == ref.status == 1
    assert sol.message == ref.message == "A termination event occurred."
    assert sol.nfev == ref.nfev
    assert sol.events[0].t.size == terminal
    _assert_events_match(sol, ref)
    np.testing.assert_array_equal(sol.t, ref.t)
    _close(sol.y, ref.y)
    assert sol.sol.n_segments == ref.sol.n_segments


def test_terminal_event_final_point_without_t_eval(system: ThreeBodySystem) -> None:
    """The last point is the terminal event's."""
    def y1_fn(t: float, y: FloatArray) -> float:
        return y[1]

    y1 = Event(y1_fn, terminal=True)
    ref = matched_solve_ivp(system.rhs, (0.0, system.period), system.y0, method="DOP853", events=y1, **TOL)
    sol = solve_ivp(system.native_rhs(), (0.0, system.period), system.y0, method="DOP853", events=y1, **TOL)
    assert sol.t[-1] == pytest.approx(ref.t[-1], abs=1e-12)
    assert sol.t[-1] == sol.events[0].t[0]
    _close(sol.y[:, -1], ref.y[:, -1], atol=1e-11)
    assert abs(sol.y[1, -1]) < 1e-12


def test_falling_ball_hits_ground_analytically() -> None:
    """A falling ball lands at the exact time."""
    g, h0 = 9.81, 10.0

    def height(t: float, y: FloatArray) -> float:
        return y[0]

    ground = Event(height, terminal=True, direction=-1)
    sol = solve_ivp(lambda t, y: [y[1], -g], (0, 10), [h0, 0.0], method="DOP853",
                    events=ground, rtol=1e-12, atol=1e-12)
    assert scipy_status(sol) == 1
    assert sol.events[0].t[0] == pytest.approx(np.sqrt(2 * h0 / g), rel=1e-12)
    assert sol.events[0].y.shape == (1, 2)
    assert sol.events[0].y[0, 1] == pytest.approx(-np.sqrt(2 * g * h0), rel=1e-12)


def test_events_receive_args() -> None:
    """``args`` reach the events."""
    seen: list[float] = []

    def ev(t: float, y: FloatArray, k: float) -> float:
        seen.append(k)
        return y[0] - 0.5

    sol = solve_ivp(lambda t, y, k: -k * y, (0, 2), [1.0], events=ev, args=(1.3,))
    assert set(seen) == {1.3}
    assert sol.events[0].t[0] == pytest.approx(np.log(2) / 1.3, rel=1e-3)


def test_no_events_gives_empty_arrays_like_scipy() -> None:
    """An event that never fires gives empty arrays."""
    def never(t: float, y: FloatArray) -> float:
        return 1.0

    ref = matched_solve_ivp(lambda t, y: -y, (0, 1), [1.0], events=never)
    sol = solve_ivp(lambda t, y: -y, (0, 1), [1.0], events=never)
    assert ref.t_events is not None and ref.y_events is not None
    assert sol.events[0].t.shape == ref.t_events[0].shape == (0,)
    assert sol.events[0].y.shape == ref.y_events[0].shape


def test_invalid_terminal_rejected() -> None:
    """A fractional ``terminal`` raises."""
    def first(t: float, y: FloatArray) -> float:
        return y[0]

    ev = Event(first, terminal=cast("int", 1.5))
    with pytest.raises(ValueError, match="terminal"):
        solve_ivp(lambda t, y: -y, (0, 1), [1.0], events=ev)


def test_event_errors_propagate() -> None:
    """An exception in an event reaches the caller."""
    def ev(t: float, y: FloatArray) -> Never:
        raise KeyError("event failed")

    with pytest.raises(KeyError, match="event failed"):
        solve_ivp(lambda t, y: -y, (0, 1), [1.0], events=ev)


def test_base_event_is_abstract() -> None:
    """The base event class cannot be evaluated."""
    with pytest.raises(NotImplementedError):
        solve_ivp(lambda t, y: -y, (0, 1), [1.0], events=EventFunction())


def test_component_crossing_callable_and_bounds() -> None:
    """A native event is callable and checks its index."""
    ev = ComponentCrossing(1, 2.0)
    assert ev(0.0, np.array([0.0, 5.0])) == 3.0
    with pytest.raises(IndexError):
        solve_ivp(lambda t, y: -y, (0, 1), [1.0], events=ComponentCrossing(4))


# --- other solve_ivp options ----------------------------------------------------

def test_vectorized_python_rhs(system: ThreeBodySystem) -> None:
    """A vectorized right-hand side receives a column."""
    calls: list[tuple[int, ...]] = []

    def f(t: float, y: FloatArray) -> FloatArray:
        calls.append(y.shape)
        return -0.5 * y

    ref = matched_solve_ivp(f, (0, 2), [1.0, 2.0], vectorized=True)
    calls.clear()
    sol = solve_ivp(f, (0, 2), [1.0, 2.0], vectorized=True)
    assert set(calls) == {(2, 1)}
    assert sol.nfev == ref.nfev
    _close(sol.y, ref.y, atol=1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_per_component_rtol(system: ThreeBodySystem, method: MethodName) -> None:
    """``rtol`` may differ by component."""
    rtol = np.geomspace(1e-10, 1e-6, 12)
    ref = matched_solve_ivp(system.rhs, (0, system.period), system.y0, method=method, rtol=rtol, atol=1e-12)
    sol = solve_ivp(system.native_rhs(), (0, system.period), system.y0, method=method, rtol=rtol, atol=1e-12)
    assert sol.nfev == ref.nfev
    _close(sol.y[:, -1], ref.y[:, -1], atol=1e-8)


def test_default_method_is_rk45_like_scipy(system: ThreeBodySystem) -> None:
    """The default method is RK45."""
    ref = matched_solve_ivp(system.rhs, (0, system.period), system.y0)
    sol = solve_ivp(system.native_rhs(), (0, system.period), system.y0)
    assert sol.nfev == ref.nfev


def test_method_may_be_a_solver_class(system: ThreeBodySystem) -> None:
    """A method may be given by its constructor."""
    a = solve_ivp(system.native_rhs(), (0, 1), system.y0, method=integrators.DOP853)
    b = solve_ivp(system.native_rhs(), (0, 1), system.y0, method="DOP853")
    np.testing.assert_array_equal(a.y, b.y)


def test_warnings_like_scipy() -> None:
    """Too small an ``rtol`` and unknown options warn."""
    with pytest.warns(UserWarning, match="rtol"):
        solve_ivp(lambda t, y: -y, (0, 1), [1.0], rtol=1e-20)
    with pytest.warns(UserWarning, match="`jac`"):
        untyped_solve_ivp = cast("Callable[..., SolveResult]", solve_ivp)   # jac is not in its signature
        untyped_solve_ivp(lambda t, y: -y, (0, 1), [1.0], jac=None)


def test_y0_validation() -> None:
    """Invalid initial states raise."""
    def f(t: float, y: FloatArray) -> FloatArray:
        return -y

    with pytest.raises(ValueError, match="complex"):
        solve_ivp(f, (0, 1), [1.0 + 1j])
    with pytest.raises(ValueError, match="1-dimensional"):
        solve_ivp(f, (0, 1), [[1.0]])
    with pytest.raises(ValueError, match="finite"):
        solve_ivp(f, (0, 1), [np.nan])
    with pytest.raises(ValueError, match="rtol"):
        solve_ivp(f, (0, 1), [1.0, 2.0], rtol=[1e-3, 1e-3, 1e-3])
    with pytest.raises(TypeError, match="args"):
        solve_ivp(f, (0, 1), [1.0], args=cast("Sequence[float]", 1.0))


def test_result_is_a_success_or_a_failure(system: ThreeBodySystem) -> None:
    """A result's type says whether the solve succeeded."""
    sol = solve_ivp(system.native_rhs(), (0, 1), system.y0)
    assert isinstance(sol, SolveSuccess) and sol.stop is Stop.END
    assert sol.message == si.solve_ivp(system.rhs, (0, 1), system.y0).message
    fail = solve_ivp(lambda t, y: y**2, (0, 2), [1.0])     # blows up at t = 1
    assert isinstance(fail, SolveFailure) and fail.reason is FailureReason.STEP_TOO_SMALL
    assert fail.message == si.solve_ivp(lambda t, y: y**2, (0, 2), [1.0]).message


# --- stepper API ----------------------------------------------------------------

@pytest.mark.parametrize("method", METHODS)
def test_stepper_dense_output_matches_scipy(system: ThreeBodySystem, method: MethodName) -> None:
    """Each step's interpolant matches SciPy's."""
    ours = getattr(integrators, method)(system.native_rhs(), 0.0, system.y0, system.period, **TOL)
    theirs = getattr(si, method)(system.rhs, 0.0, system.y0, system.period, **TOL)
    assert ours.t_old is None and ours.step_size is None
    with pytest.raises(RuntimeError, match="Dense output"):
        ours.dense_output()
    for _ in range(5):
        ours.step()
        theirs.step()
    # Step sizes agree only to ~1e-6 relative: the embedded error estimate is
    # cancellation-heavy, so summation order (our loops vs. BLAS) shifts it.
    assert ours.t_old == pytest.approx(theirs.t_old, rel=1e-5)
    assert ours.step_size == pytest.approx(theirs.step_size, rel=1e-5)
    _close(ours.y, theirs.y, atol=1e-5)
    assert ours.nfev == theirs.nfev

    d_ours, d_theirs = ours.dense_output(), theirs.dense_output()
    # Matches scipy at the left end and our own step result at the right end.
    _close(d_ours(ours.t_old), d_theirs(theirs.t_old), atol=1e-5)
    _close(d_ours(ours.t), ours.y, atol=1e-12)
    # Same interpolant shape over the step, compared in step-relative coordinates.
    x = np.linspace(0, 1, 9)
    tq_ours = ours.t_old + x * (ours.t - ours.t_old)
    tq_theirs = theirs.t_old + x * (theirs.t - theirs.t_old)
    _close(d_ours(tq_ours), d_theirs(tq_theirs), atol=1e-5)
    if method == "DOP853":
        assert ours.nfev == theirs.nfev  # both spent 3 extra RHS calls on dense output
