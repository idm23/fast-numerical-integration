"""What the integrators return: a success or a failure, each with exactly its own fields.

Each entry point's result is a union named for it. Narrow it with ``isinstance`` or
``match`` before reading the fields only one side has:

* :func:`~fast_numerical_integration.integrators.solve_ivp` and
  :func:`~fast_numerical_integration.integrators.solve_hybrid` return a
  :data:`SolveResult`. With ``dense_output=True`` the success is a
  :class:`DenseSolveSuccess`, which adds the interpolant ``sol``.
* :func:`~fast_numerical_integration.integrators.integrate` and
  :func:`~fast_numerical_integration.integrators.integrate_hybrid` return an
  :data:`IntegrateResult`.
* :func:`~fast_numerical_integration.integrators.integrate_tangent` returns a
  :data:`TangentResult`: its success also carries the tangent ``X``.

A failure keeps what was computed before it stopped: the trajectory or state so far,
the events located and the resets applied.
"""

from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, TypeAlias

import numpy as np
import numpy.typing as npt

from fast_numerical_integration.types import FloatArray

if TYPE_CHECKING:
    from fast_numerical_integration.integrators import OdeSolution

IntArray: TypeAlias = npt.NDArray[np.intp]


class Stop(IntEnum):
    """How a successful integration ended. The values are SciPy's ``status``."""

    #: It reached the end of the interval.
    END = 0
    #: A terminal event stopped it.
    EVENT = 1

    @property
    def message(self) -> str:
        """SciPy's message for this ending."""
        return _STOP_MESSAGES[self]


class FailureReason(IntEnum):
    """Why an integration failed. The values are the C core's ``FNI_STATUS_*``."""

    #: The step size fell below the spacing between floating-point numbers.
    STEP_TOO_SMALL = -1
    #: A hybrid integration needed more than ``max_resets`` resets.
    RESET_LIMIT = -2
    #: Zeno behaviour: two resets closer together than ``min_dwell``.
    ZENO = -3

    @property
    def message(self) -> str:
        """A sentence saying what went wrong."""
        return _FAILURE_MESSAGES[self]


_STOP_MESSAGES = {
    Stop.END: "The solver successfully reached the end of the integration interval.",
    Stop.EVENT: "A termination event occurred.",
}
_FAILURE_MESSAGES = {
    FailureReason.STEP_TOO_SMALL: "Required step size is less than spacing between numbers.",
    FailureReason.RESET_LIMIT: "Reset limit reached: more than `max_resets` resets.",
    FailureReason.ZENO: "Zeno behaviour: two resets closer together than `min_dwell`.",
}


@dataclass(frozen=True, eq=False)
class EventLog:
    """The occurrences of one event, in the order they were located."""

    #: Their times.
    t: FloatArray
    #: The states there, one row each (shape ``(len(t), n)``).
    y: FloatArray


@dataclass(frozen=True, eq=False)
class Resets:
    """The resets a hybrid integration applied; empty for a smooth one."""

    #: When each recorded reset happened.
    t: FloatArray
    #: Which event triggered it.
    events: IntArray
    #: The state just before it, one row each.
    y_before: FloatArray
    #: The state just after it, one row each.
    y_after: FloatArray
    #: How many resets happened. :func:`integrate_hybrid` records at most
    #: ``max_records`` events, so this can exceed ``len(t)``.
    count: int

    @classmethod
    def none(cls, n: int) -> "Resets":
        """No resets, for a system of ``n`` states.

        Parameters
        ----------
        n : int
            Number of states.

        Returns
        -------
        Resets
            Empty records.
        """
        return cls(t=np.empty(0), events=np.empty(0, dtype=np.intp), y_before=np.empty((0, n)),
                   y_after=np.empty((0, n)), count=0)


@dataclass(frozen=True, eq=False)
class SolveSuccess:
    """A trajectory that reached the end of the interval or a terminal event."""

    #: The output times.
    t: FloatArray
    #: The states there, one column each (shape ``(n, len(t))``, as in SciPy).
    y: FloatArray
    stop: Stop
    #: One log per event function given; empty without events.
    events: tuple[EventLog, ...]
    resets: Resets
    nfev: int
    n_accepted: int
    n_rejected: int

    @property
    def message(self) -> str:
        """How the integration ended."""
        return self.stop.message


@dataclass(frozen=True, eq=False)
class DenseSolveSuccess:
    """A successful trajectory with its interpolant (``dense_output=True``).

    It has :class:`SolveSuccess`'s fields and ``sol``; the two are separate classes, not a
    class and its subclass.
    """

    t: FloatArray
    y: FloatArray
    stop: Stop
    events: tuple[EventLog, ...]
    resets: Resets
    nfev: int
    n_accepted: int
    n_rejected: int
    #: The interpolant over the whole interval.
    sol: "OdeSolution"

    @property
    def message(self) -> str:
        """How the integration ended."""
        return self.stop.message


@dataclass(frozen=True, eq=False)
class SolveFailure:
    """A trajectory that stopped early, with what it computed before stopping."""

    reason: FailureReason
    t: FloatArray
    y: FloatArray
    events: tuple[EventLog, ...]
    resets: Resets
    nfev: int
    n_accepted: int
    n_rejected: int

    @property
    def message(self) -> str:
        """Why the integration failed."""
        return self.reason.message


@dataclass(frozen=True, eq=False)
class IntegrateSuccess:
    """The end point of an integration that reached the end or a terminal event."""

    #: The final time.
    t: float
    #: The final state.
    y: FloatArray
    stop: Stop
    #: One log per event function given; empty without events.
    events: tuple[EventLog, ...]
    resets: Resets
    nfev: int
    n_accepted: int
    n_rejected: int
    #: How many event occurrences were found; at most ``max_records`` are in ``events``.
    n_event_records: int
    gil_released: bool

    @property
    def message(self) -> str:
        """How the integration ended."""
        return self.stop.message


@dataclass(frozen=True, eq=False)
class TangentSuccess:
    """A successful :func:`integrate_tangent`: the end point and the tangent there.

    It has :class:`IntegrateSuccess`'s fields and the tangent's; the two are separate classes,
    not a class and its subclass.
    """

    t: float
    y: FloatArray
    stop: Stop
    events: tuple[EventLog, ...]
    resets: Resets
    nfev: int
    n_accepted: int
    n_rejected: int
    n_event_records: int
    gil_released: bool
    #: The tangent (sensitivity) at the end, shape ``(n, k)``.
    X: FloatArray
    n_jac: int
    n_tangent_pieces: int

    @property
    def message(self) -> str:
        """How the integration ended."""
        return self.stop.message


@dataclass(frozen=True, eq=False)
class IntegrateFailure:
    """An integration that stopped early, with the state it reached."""

    reason: FailureReason
    t: float
    y: FloatArray
    events: tuple[EventLog, ...]
    resets: Resets
    nfev: int
    n_accepted: int
    n_rejected: int
    n_event_records: int
    gil_released: bool

    @property
    def message(self) -> str:
        """Why the integration failed."""
        return self.reason.message


@dataclass(frozen=True, eq=False)
class BatchResult:
    """The end points of :func:`~fast_numerical_integration.batch.integrate_batch`, one row each.

    Each row succeeds or fails on its own, so the outcome is per row: ``status`` holds
    ``Stop.END`` (0) or ``FailureReason.STEP_TOO_SMALL`` (-1) for each.
    """

    #: The final states, shape ``(m, n)``.
    y: FloatArray
    #: The final times, shape ``(m,)``.
    t: FloatArray
    #: Each row's outcome, shape ``(m,)``.
    status: npt.NDArray[np.intc]
    #: Each row's right-hand-side evaluations, shape ``(m,)``.
    nfev: IntArray

    @property
    def succeeded(self) -> npt.NDArray[np.bool_]:
        """Which rows reached their end time."""
        return self.status >= 0


#: Any solve's result, with dense output or without. The unions, not subclassing, say
#: which results stand in for which.
SolveResult: TypeAlias = SolveSuccess | DenseSolveSuccess | SolveFailure
#: A solve's result with ``dense_output=True``.
DenseSolveResult: TypeAlias = DenseSolveSuccess | SolveFailure
#: Any integration's end point, with a tangent or without.
IntegrateResult: TypeAlias = IntegrateSuccess | TangentSuccess | IntegrateFailure
#: :func:`integrate_tangent`'s result.
TangentResult: TypeAlias = TangentSuccess | IntegrateFailure
#: Any one integration's result (not a batch's).
Outcome: TypeAlias = SolveResult | IntegrateResult
