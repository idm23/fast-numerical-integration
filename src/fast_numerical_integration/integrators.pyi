"""Types of the compiled :mod:`fast_numerical_integration.integrators` (``integrators.pyx``)."""

from collections.abc import Callable, Sequence
from typing import Literal, TypeAlias, overload, type_check_only

import numpy as np
import numpy.typing as npt

from fast_numerical_integration.types import FloatArray as FloatArray

IntArray: TypeAlias = npt.NDArray[np.intp]
#: Extra arguments for Python callables, passed through unchanged.
Args: TypeAlias = Sequence[object]
#: A Python right-hand side ``fun(t, y, *args) -> dy/dt``.
RhsFunction: TypeAlias = Callable[..., npt.ArrayLike]
#: A Python event ``event(t, y, *args) -> float`` (with optional ``terminal`` and
#: ``direction`` attributes, as in SciPy).
EventCallable: TypeAlias = Callable[..., float]
Event: TypeAlias = EventFunction | EventCallable
Events: TypeAlias = Event | Sequence[Event]
#: A Python reset map ``reset(event, t, y, *args) -> y_after`` (None stops).
ResetCallable: TypeAlias = Callable[..., npt.ArrayLike | None]
MethodName: TypeAlias = Literal["RK23", "RK45", "DOP853"]
Method: TypeAlias = MethodName | type[RungeKutta]
EventDetection: TypeAlias = Literal["endpoints", "interior"]
Tolerance: TypeAlias = float | npt.ArrayLike
#: A value of a result's fields.
ResultValue: TypeAlias = (
    float | int | bool | str | FloatArray | IntArray | list[FloatArray] | OdeSolution | None
)

MESSAGES: dict[int, str]
MSG_TOO_SMALL_STEP: str
METHOD_IDS: dict[str, int]
METHODS: dict[str, type[RungeKutta]]

class OdeSystem:
    """Base class for native right-hand sides ``dy/dt = f(t, y; params)``."""

    @property
    def n_states(self) -> int: ...
    @property
    def n_params(self) -> int: ...
    @property
    def param_names(self) -> tuple[str, ...]: ...
    @property
    def params(self) -> FloatArray: ...
    @params.setter
    def params(self, value: npt.ArrayLike) -> None: ...
    @property
    def has_native_fn(self) -> bool: ...
    def __call__(self, t: float, y: npt.ArrayLike) -> FloatArray: ...

class PythonOdeSystem(OdeSystem):
    def __init__(self, fun: RhsFunction, args: Args = (), vectorized: bool = False) -> None: ...

class EventFunction:
    terminal: bool | int
    direction: float
    def __init__(self, terminal: bool | int = False, direction: float = 0.0) -> None: ...
    @property
    def n_params(self) -> int: ...
    @property
    def param_names(self) -> tuple[str, ...]: ...
    @property
    def params(self) -> FloatArray: ...
    @params.setter
    def params(self, value: npt.ArrayLike) -> None: ...
    @property
    def has_native_fn(self) -> bool: ...
    def __call__(self, t: float, y: npt.ArrayLike) -> float: ...

class PythonEvent(EventFunction):
    def __init__(self, fun: EventCallable, args: Args = ()) -> None: ...

class ComponentCrossing(EventFunction):
    def __init__(self, index: int, value: float = 0.0, terminal: bool | int = False,
                 direction: float = 0.0) -> None: ...
    @property
    def index(self) -> int: ...
    @property
    def value(self) -> float: ...

class ResetMap:
    @property
    def has_native_fn(self) -> bool: ...
    def __call__(self, event: int, t: float, y: npt.ArrayLike) -> FloatArray | None: ...

class PythonReset(ResetMap):
    def __init__(self, fun: ResetCallable, args: Args = ()) -> None: ...

class ScaleComponent(ResetMap):
    def __init__(self, index: int, factor: float) -> None: ...
    def __call__(self, event: int, t: float, y: npt.ArrayLike) -> FloatArray: ...
    @property
    def n_params(self) -> int: ...
    @property
    def index(self) -> int: ...
    @property
    def params(self) -> FloatArray: ...
    @params.setter
    def params(self, value: npt.ArrayLike) -> None: ...

class Jacobian:
    @property
    def has_native_fn(self) -> bool: ...

class PythonJacobian(Jacobian):
    def __init__(self, fun: Callable[..., npt.ArrayLike], args: Args = (),
                 pattern: npt.ArrayLike | None = None) -> None: ...

class TangentReset:
    @property
    def has_native_fn(self) -> bool: ...

class PythonTangentReset(TangentReset):
    def __init__(self, fun: Callable[..., npt.ArrayLike], args: Args = ()) -> None: ...

class OdeSolution:
    """Piecewise dense-output interpolant (the ``sol`` of SciPy's result)."""

    @property
    def ts(self) -> FloatArray: ...
    @property
    def t_min(self) -> float: ...
    @property
    def t_max(self) -> float: ...
    @property
    def n_segments(self) -> int: ...
    def __init__(self, ts: npt.ArrayLike, segments: npt.ArrayLike, kind: int, n: int, ncoef: int) -> None: ...
    def __call__(self, t: float | npt.ArrayLike) -> FloatArray: ...

class RungeKutta:
    """Base class for explicit embedded Runge-Kutta methods with adaptive steps."""

    @property
    def message(self) -> str | None: ...
    def __init__(self, fun: OdeSystem | RhsFunction, t0: float, y0: npt.ArrayLike, t_bound: float,
                 max_step: float = ..., rtol: Tolerance = 1e-3, atol: Tolerance = 1e-6,
                 vectorized: bool = False, first_step: float | None = None,
                 event_detection: EventDetection = "endpoints", n_interior: int = 4) -> None: ...
    @property
    def n(self) -> int: ...
    @property
    def t(self) -> float: ...
    @property
    def t_bound(self) -> float: ...
    @property
    def direction(self) -> float: ...
    @property
    def h_abs(self) -> float: ...
    @property
    def nfev(self) -> int: ...
    @property
    def n_accepted(self) -> int: ...
    @property
    def n_rejected(self) -> int: ...
    @property
    def n_stages(self) -> int: ...
    @property
    def order(self) -> int: ...
    @property
    def error_estimator_order(self) -> int: ...
    @property
    def status(self) -> str: ...
    @property
    def y(self) -> FloatArray: ...
    @property
    def t_old(self) -> float | None: ...
    @property
    def step_size(self) -> float | None: ...
    @property
    def njev(self) -> int: ...
    @property
    def nlu(self) -> int: ...
    def step(self) -> str | None: ...
    def dense_output(self) -> OdeSolution: ...

class RK23(RungeKutta): ...
class RK45(RungeKutta): ...
class DOP853(RungeKutta): ...

class OdeResult(dict[str, ResultValue]):
    """Integration result: SciPy's ``OdeResult`` fields, with attribute access."""

    status: int
    message: str
    success: bool
    nfev: int
    n_accepted: int
    n_rejected: int
    y: FloatArray
    # Hybrid integrations only (solve_hybrid, integrate_hybrid, integrate_tangent with a reset).
    t_resets: FloatArray
    reset_events: IntArray
    y_before_resets: FloatArray
    y_after_resets: FloatArray
    @property
    def t_events(self) -> list[FloatArray] | None:
        """The located events' times, one array per event; None without events."""
    @property
    def y_events(self) -> list[FloatArray] | None:
        """The states at the located events, one array per event; None without events."""

class SolveResult(OdeResult):
    """The trajectory, from :func:`solve_ivp` and :func:`solve_hybrid`."""

    t: FloatArray
    njev: int
    nlu: int
    @property
    def sol(self) -> OdeSolution | None:
        """The dense output (``dense_output=True``), else None."""

class IntegrateResult(OdeResult):
    """The end point, from :func:`integrate`, :func:`integrate_hybrid` and :func:`integrate_tangent`."""

    t: float
    n_event_records: int
    gil_released: bool
    n_resets: int
    # integrate_tangent only.
    X: FloatArray
    n_jac: int
    n_tangent_pieces: int

# What the overloads below return: the classes above at run time, with the fields an
# argument guarantees (events given: their lists; dense_output=True: the interpolant).
# For annotations only: import them under ``typing.TYPE_CHECKING``.
@type_check_only
class _WithEvents(OdeResult):
    @property
    def t_events(self) -> list[FloatArray]: ...
    @property
    def y_events(self) -> list[FloatArray]: ...

@type_check_only
class SolveResultWithEvents(SolveResult, _WithEvents): ...

@type_check_only
class DenseSolveResult(SolveResult):
    @property
    def sol(self) -> OdeSolution: ...

@type_check_only
class DenseSolveResultWithEvents(SolveResultWithEvents, DenseSolveResult): ...

@type_check_only
class IntegrateResultWithEvents(IntegrateResult, _WithEvents): ...

@overload
def solve_ivp(fun: OdeSystem | RhsFunction, t_span: Sequence[float], y0: npt.ArrayLike,
              method: Method = "RK45", t_eval: npt.ArrayLike | None = None, *, dense_output: Literal[True],
              events: Events, vectorized: bool = False, args: Args | None = None,
              first_step: float | None = None, max_step: float = ..., rtol: Tolerance = 1e-3,
              atol: Tolerance = 1e-6, event_detection: EventDetection = "endpoints",
              n_interior: int = 4) -> DenseSolveResultWithEvents: ...
@overload
def solve_ivp(fun: OdeSystem | RhsFunction, t_span: Sequence[float], y0: npt.ArrayLike,
              method: Method = "RK45", t_eval: npt.ArrayLike | None = None, *, dense_output: Literal[True],
              events: None = None, vectorized: bool = False, args: Args | None = None,
              first_step: float | None = None, max_step: float = ..., rtol: Tolerance = 1e-3,
              atol: Tolerance = 1e-6, event_detection: EventDetection = "endpoints",
              n_interior: int = 4) -> DenseSolveResult: ...
@overload
def solve_ivp(fun: OdeSystem | RhsFunction, t_span: Sequence[float], y0: npt.ArrayLike,
              method: Method = "RK45", t_eval: npt.ArrayLike | None = None, dense_output: bool = False, *,
              events: Events, vectorized: bool = False, args: Args | None = None,
              first_step: float | None = None, max_step: float = ..., rtol: Tolerance = 1e-3,
              atol: Tolerance = 1e-6, event_detection: EventDetection = "endpoints",
              n_interior: int = 4) -> SolveResultWithEvents: ...
@overload
def solve_ivp(fun: OdeSystem | RhsFunction, t_span: Sequence[float], y0: npt.ArrayLike,
              method: Method = "RK45", t_eval: npt.ArrayLike | None = None, dense_output: bool = False,
              events: Events | None = None, vectorized: bool = False, args: Args | None = None, *,
              first_step: float | None = None, max_step: float = ..., rtol: Tolerance = 1e-3,
              atol: Tolerance = 1e-6, event_detection: EventDetection = "endpoints",
              n_interior: int = 4) -> SolveResult: ...
@overload
def solve_hybrid(fun: OdeSystem | RhsFunction, t_span: Sequence[float], y0: npt.ArrayLike,
                 events: Events, reset: ResetMap | ResetCallable | None, method: Method = "RK45",
                 t_eval: npt.ArrayLike | None = None, *, dense_output: Literal[True], vectorized: bool = False,
                 args: Args | None = None, max_resets: int | None = 10000, min_dwell: float = 0.0,
                 reselect_step: bool = False, first_step: float | None = None, max_step: float = ...,
                 rtol: Tolerance = 1e-3, atol: Tolerance = 1e-6, event_detection: EventDetection = "endpoints",
                 n_interior: int = 4) -> DenseSolveResultWithEvents: ...
@overload
def solve_hybrid(fun: OdeSystem | RhsFunction, t_span: Sequence[float], y0: npt.ArrayLike,
                 events: Events, reset: ResetMap | ResetCallable | None, method: Method = "RK45",
                 t_eval: npt.ArrayLike | None = None, dense_output: bool = False, vectorized: bool = False,
                 args: Args | None = None, max_resets: int | None = 10000, min_dwell: float = 0.0,
                 reselect_step: bool = False, *, first_step: float | None = None, max_step: float = ...,
                 rtol: Tolerance = 1e-3, atol: Tolerance = 1e-6, event_detection: EventDetection = "endpoints",
                 n_interior: int = 4) -> SolveResultWithEvents: ...
@overload
def integrate(fun: OdeSystem | RhsFunction, t_span: Sequence[float], y0: npt.ArrayLike,
              method: MethodName = "RK45", *, events: Events, rtol: Tolerance = 1e-3, atol: Tolerance = 1e-6,
              first_step: float | None = None, max_step: float = ..., args: Args | None = None,
              max_records: int = 1024, release_gil: bool | None = None,
              event_detection: EventDetection = "endpoints", n_interior: int = 4) -> IntegrateResultWithEvents: ...
@overload
def integrate(fun: OdeSystem | RhsFunction, t_span: Sequence[float], y0: npt.ArrayLike,
              method: MethodName = "RK45", *, rtol: Tolerance = 1e-3, atol: Tolerance = 1e-6,
              first_step: float | None = None, max_step: float = ..., events: Events | None = None,
              args: Args | None = None, max_records: int = 1024, release_gil: bool | None = None,
              event_detection: EventDetection = "endpoints", n_interior: int = 4) -> IntegrateResult: ...
def integrate_hybrid(fun: OdeSystem | RhsFunction, t_span: Sequence[float], y0: npt.ArrayLike,
                     events: Events, reset: ResetMap | ResetCallable | None, method: MethodName = "RK45", *,
                     rtol: Tolerance = 1e-3, atol: Tolerance = 1e-6, first_step: float | None = None,
                     max_step: float = ..., args: Args | None = None, max_resets: int | None = 10000,
                     min_dwell: float = 0.0, reselect_step: bool = False, max_records: int = 1024,
                     release_gil: bool | None = None, event_detection: EventDetection = "endpoints",
                     n_interior: int = 4, step_to_event: bool = False) -> IntegrateResultWithEvents: ...
@overload
def integrate_tangent(fun: OdeSystem | RhsFunction, t_span: Sequence[float], y0: npt.ArrayLike,
                      jac: Jacobian | Callable[..., npt.ArrayLike], x0: npt.ArrayLike | None = None,
                      method: MethodName = "DOP853", *, events: Events, rtol: Tolerance = 1e-3,
                      atol: Tolerance = 1e-6, tangent_rtol: float = 1e-8, tangent_atol: float = 1e-10,
                      max_depth: int = 4, tangent_order: Literal[4, 6] = 4, sparsity: npt.ArrayLike | None = None,
                      reset: ResetMap | ResetCallable | None = None,
                      tangent_reset: TangentReset | Callable[..., npt.ArrayLike] | None = None,
                      first_step: float | None = None, max_step: float = ..., args: Args | None = None,
                      max_resets: int | None = 10000, min_dwell: float = 0.0, reselect_step: bool = False,
                      max_records: int = 1024, release_gil: bool | None = None,
                      event_detection: EventDetection = "endpoints", n_interior: int = 4,
                      step_to_event: bool = False) -> IntegrateResultWithEvents: ...
@overload
def integrate_tangent(fun: OdeSystem | RhsFunction, t_span: Sequence[float], y0: npt.ArrayLike,
                      jac: Jacobian | Callable[..., npt.ArrayLike], x0: npt.ArrayLike | None = None,
                      method: MethodName = "DOP853", *, rtol: Tolerance = 1e-3, atol: Tolerance = 1e-6,
                      tangent_rtol: float = 1e-8, tangent_atol: float = 1e-10, max_depth: int = 4,
                      tangent_order: Literal[4, 6] = 4, sparsity: npt.ArrayLike | None = None,
                      events: Events | None = None, reset: ResetMap | ResetCallable | None = None,
                      tangent_reset: TangentReset | Callable[..., npt.ArrayLike] | None = None,
                      first_step: float | None = None, max_step: float = ..., args: Args | None = None,
                      max_resets: int | None = 10000, min_dwell: float = 0.0, reselect_step: bool = False,
                      max_records: int = 1024, release_gil: bool | None = None,
                      event_detection: EventDetection = "endpoints", n_interior: int = 4,
                      step_to_event: bool = False) -> IntegrateResult: ...
