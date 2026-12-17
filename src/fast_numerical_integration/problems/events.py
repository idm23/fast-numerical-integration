"""Event-location scenarios with exactly known event times.

Each scenario supplies both a Python and a native version of its events, so
tests can check that the two agree and benchmarks can time both paths.

- **Kepler apsides**: periapsis / apoapsis (``r . v = 0`` by direction) at
  exactly ``2 pi k`` and ``pi (2k + 1)`` for a unit semi-major axis.
- **Large-amplitude pendulum**: zero crossings at ``T/4 + k T/2`` and turning
  points at ``k T/2``, with ``T = 4 K(sin^2(theta0 / 2))``.
- **Bouncing ball**: repeated terminal events with a restart (restitution
  ``e``). Impact ``k`` happens at ``t1 (1 + 2 sum_{j=1..k-1} e^j)``.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, TypeAlias

import numpy as np
import numpy.typing as npt
from scipy.special import ellipk

from fast_numerical_integration.events import Event
from fast_numerical_integration.integrators import (
    ComponentCrossing,
    EventFunction,
    Events,
    MethodName,
    OdeSystem,
)
from fast_numerical_integration.problems import native, orbits
from fast_numerical_integration.protocols import RightHandSide
from fast_numerical_integration.results import SolveResult
from fast_numerical_integration.testing import (
    DenseOutput,
    ScipyResult,
    dense_output,
    event_states,
    event_times,
    scipy_status,
)
from fast_numerical_integration.types import FloatArray, Rhs


@dataclass(frozen=True)
class KeplerParams:
    """The Kepler scenario's orbit."""

    e: float


@dataclass(frozen=True)
class PendulumParams:
    """The pendulum scenario's swing."""

    period: float
    theta0: float


@dataclass(frozen=True)
class BallParams:
    """The bouncing ball scenario's drop."""

    h0: float
    e: float
    n_bounces: int


#: What a scenario is built from, beyond its system.
ScenarioParams: TypeAlias = KeplerParams | PendulumParams | BallParams


@dataclass
class EventScenario:
    name: str
    title: str
    rhs: Rhs
    native: Callable[[], OdeSystem]
    y0: FloatArray
    t_span: tuple[float, float]
    python_events: Callable[[], list[Event[[]]]]
    native_events: Callable[[], list[EventFunction]]
    expected_times: list[FloatArray]                     # one array per event
    params: ScenarioParams
    event_labels: tuple[str, ...] = ()
    plot_pairs: tuple[tuple[int, int], ...] = ((0, 1),)
    plot: str = "orbit"
    notes: str = ""


# --- Kepler apsides ------------------------------------------------------------------

def kepler_apsides(e: float = 0.6, n_orbits: int = 10) -> EventScenario:
    """Periapsis and apoapsis passages of a Kepler orbit.

    Parameters
    ----------
    e : float, default 0.6
        Eccentricity.
    n_orbits : int, default 10
        Number of orbits to integrate.

    Returns
    -------
    EventScenario
        The scenario, with the exact passage times.
    """
    def radial_rate(t: float, y: FloatArray) -> float:
        return y[0] * y[2] + y[1] * y[3]

    periapsis = Event(radial_rate, direction=1)
    apoapsis = Event(radial_rate, direction=-1)

    def native_events() -> list[EventFunction]:
        return [native.DotProductEvent([0, 1], [2, 3], direction=1),
                native.DotProductEvent([0, 1], [2, 3], direction=-1)]

    k = np.arange(n_orbits + 1, dtype=np.float64)
    # r . v = 0 *at* t0 with r . v increasing just after, so scipy's crossing
    # rule (g <= 0 <= g_new) reports a periapsis at t0 itself.
    peri = 2 * np.pi * k
    apo = np.pi * (2 * k[:-1] + 1)
    return EventScenario(
        "kepler_apsides", f"Kepler apsides, e = {e}, {n_orbits} orbits",
        # The span ends 1 time unit past the last periapsis, so no expected event
        # sits exactly on t_end (where detection would depend on rounding).
        orbits.kepler_rhs, native.Kepler2D, orbits.kepler_y0(e), (0.0, 2 * np.pi * n_orbits + 1.0),
        lambda: [periapsis, apoapsis], native_events, [peri, apo],
        event_labels=("periapsis", "apoapsis"), params=KeplerParams(e=e))


# --- pendulum ---------------------------------------------------------------------------

def pendulum_period(theta0: float) -> float:
    """Exact period of the undamped pendulum (unit frequency at small amplitude).

    Parameters
    ----------
    theta0 : float
        Amplitude in radians.

    Returns
    -------
    float
        The period.
    """
    return 4.0 * ellipk(np.sin(theta0 / 2.0) ** 2)


def pendulum(theta0: float = 2.5, n_periods: int = 6) -> EventScenario:
    """Zero crossings and turning points of a pendulum released from rest.

    Parameters
    ----------
    theta0 : float, default 2.5
        Amplitude in radians.
    n_periods : int, default 6
        Number of periods to integrate.

    Returns
    -------
    EventScenario
        The scenario, with the exact event times.
    """
    period = pendulum_period(theta0)

    def zero_crossing(t: float, y: FloatArray) -> float:
        return y[0]

    def turning_point(t: float, y: FloatArray) -> float:
        return y[1]

    k = np.arange(2 * n_periods)
    zeros = period / 4 + k * period / 2
    # Starts at rest (omega = 0 at t0). omega then goes negative, so the
    # crossing rule sees g >= 0 >= g_new and records a turning point at t0.
    turns = np.arange(2 * n_periods + 1) * period / 2
    return EventScenario(
        "pendulum", f"Pendulum, theta0 = {theta0} rad", lambda t, y: np.array([y[1], -np.sin(y[0])]),
        native.Pendulum, np.array([theta0, 0.0]), (0.0, n_periods * period + period / 8),
        lambda: [Event(zero_crossing), Event(turning_point)],
        lambda: [ComponentCrossing(0), ComponentCrossing(1)], [zeros, turns],
        event_labels=("theta = 0", "omega = 0"), plot="phase", params=PendulumParams(period=period, theta0=theta0))


# --- bouncing ball ------------------------------------------------------------------------

G_EARTH = 9.81


def ball_system(g: float = G_EARTH) -> tuple[Rhs, Callable[[], OdeSystem]]:
    """Equations of a ball in free fall.

    Parameters
    ----------
    g : float, default G_EARTH
        Gravitational acceleration.

    Returns
    -------
    tuple[Rhs, Callable[[], OdeSystem]]
        The NumPy right-hand side, and a factory for the native one; the state is (height, speed).
    """
    a = np.array([[0.0, 1.0], [0.0, 0.0]])
    b = np.array([0.0, -g])

    def rhs(t: float, y: FloatArray) -> FloatArray:
        return a @ y + b

    def make() -> OdeSystem:
        return native.LinearSystem(a, b)

    return rhs, make


def bouncing_ball_times(h0: float, e: float, n: int, g: float = G_EARTH) -> FloatArray:
    """Exact impact times of a bouncing ball.

    Parameters
    ----------
    h0 : float
        Height from which the ball is dropped.
    e : float
        Coefficient of restitution.
    n : int
        Number of impacts.
    g : float, default G_EARTH
        Gravitational acceleration.

    Returns
    -------
    FloatArray
        The times, shape (n,).
    """
    t1 = np.sqrt(2 * h0 / g)
    flights = [t1] + [2 * t1 * e ** k for k in range(1, n)]
    return np.cumsum(flights)


class Solve(Protocol):
    """A ``solve_ivp``: ours, or SciPy's."""

    def __call__(self, fun: RightHandSide | Rhs, t_span: tuple[float, float], y0: npt.ArrayLike, *,
                 method: MethodName, events: Events, dense_output: bool, rtol: float,
                 atol: float) -> SolveResult | ScipyResult:
        """Solve the problem, recording the events."""
        ...


@dataclass(frozen=True, eq=False)
class Bounces:
    """What :func:`bounce` returns."""

    #: The impact times.
    times: FloatArray
    #: The speeds at impact.
    speeds: FloatArray
    #: Right-hand-side evaluations over all flights.
    nfev: int
    #: The stitched trajectory.
    t: FloatArray
    y: FloatArray
    #: Each flight's interpolant (None where a solve did not give one).
    dense: list[DenseOutput | None]


def bounce(solve: Solve, h0: float = 10.0, e: float = 0.8, n_bounces: int = 10, g: float = G_EARTH,
           native_rhs: bool = True, native_event: bool = True, method: MethodName = "RK45",
           rtol: float = 1e-3, atol: float = 1e-6) -> Bounces:
    """Run the bouncing ball with terminal events and restarts.

    ``solve`` is a ``solve_ivp``-compatible function (ours or SciPy's). Returns
    impact times, impact speeds, total RHS evaluations, and the stitched
    trajectory (t, y).

    Parameters
    ----------
    solve : Solve
        A ``solve_ivp``-compatible function.
    h0 : float, default 10.0
        Height from which the ball is dropped.
    e : float, default 0.8
        Coefficient of restitution.
    n_bounces : int, default 10
        Number of impacts.
    g : float, default G_EARTH
        Gravitational acceleration.
    native_rhs : bool, default True
        Use the compiled right-hand side.
    native_event : bool, default True
        Use the compiled impact event.
    method : MethodName, default 'RK45'
        Integration method.
    rtol : float, default 0.001
        Relative tolerance.
    atol : float, default 1e-06
        Absolute tolerance.

    Returns
    -------
    Bounces
        Impact times, impact speeds, total RHS evaluations and the stitched trajectory.
    """
    rhs, nat = ball_system(g)
    fun = nat() if native_rhs else rhs

    def height(t: float, y: FloatArray) -> float:
        return y[0]

    events: Events = (ComponentCrossing(0, 0.0, terminal=True, direction=-1) if native_event
                      else Event(height, terminal=True, direction=-1))
    t0, y0 = 0.0, np.array([h0, 0.0])
    times: list[float] = []
    speeds: list[float] = []
    nfev = 0
    ts: list[FloatArray] = []
    ys: list[FloatArray] = []
    sols: list[DenseOutput | None] = []
    t_max = float(bouncing_ball_times(h0, e, n_bounces + 1, g)[-1])
    for _ in range(n_bounces):
        sol = solve(fun, (t0, t_max), y0, method=method, events=events, dense_output=True, rtol=rtol,
                    atol=atol)
        nfev += sol.nfev
        ts.append(sol.t)
        ys.append(sol.y)
        sols.append(dense_output(sol))
        if scipy_status(sol) != 1:
            break
        t_hit = float(event_times(sol)[0][0])
        v_hit = float(event_states(sol)[0][0, 1])
        times.append(t_hit)
        speeds.append(-v_hit)
        t0, y0 = t_hit, np.array([0.0, -e * v_hit])
    return Bounces(times=np.array(times), speeds=np.array(speeds), nfev=nfev, t=np.concatenate(ts),
                   y=np.concatenate(ys, axis=1), dense=sols)


def bouncing_ball(h0: float = 10.0, e: float = 0.8, n_bounces: int = 10) -> EventScenario:
    """Impacts of a bouncing ball.

    Parameters
    ----------
    h0 : float, default 10.0
        Height from which the ball is dropped.
    e : float, default 0.8
        Coefficient of restitution.
    n_bounces : int, default 10
        Number of impacts.

    Returns
    -------
    EventScenario
        The scenario, with the exact impact times.
    """
    rhs, nat = ball_system()
    return EventScenario(
        "bouncing_ball", f"Bouncing ball, h0 = {h0} m, e = {e}", rhs, nat, np.array([h0, 0.0]),
        (0.0, float(bouncing_ball_times(h0, e, n_bounces + 1)[-1])),
        lambda: [], lambda: [], [bouncing_ball_times(h0, e, n_bounces)],
        event_labels=("impact",), plot="timeseries",
        params=BallParams(h0=h0, e=e, n_bounces=n_bounces))


def all_scenarios() -> list[EventScenario]:
    """Every event scenario, with its default parameters.

    Returns
    -------
    list[EventScenario]
        The scenarios.
    """
    return [kepler_apsides(), pendulum(), bouncing_ball()]
