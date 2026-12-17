"""SciPy-style Python events with typed attributes.

SciPy (and :func:`~fast_numerical_integration.integrators.solve_ivp`) reads an event's
``terminal`` and ``direction`` from attributes of the callable. :class:`Event` carries
them as fields instead of attributes set on a function, so a type checker sees them::

    def ground(t, y):
        return y[0]

    hit = Event(ground, terminal=True, direction=-1)
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Concatenate, Generic, ParamSpec

from fast_numerical_integration.types import FloatArray

P = ParamSpec("P")


@dataclass
class Event(Generic[P]):
    """``fun(t, y, *args) -> float`` with SciPy's ``terminal`` and ``direction``."""

    fun: Callable[Concatenate[float, FloatArray, P], float]
    terminal: bool | int = False
    direction: float = 0.0

    def __call__(self, t: float, y: FloatArray, *args: P.args, **kwargs: P.kwargs) -> float:
        """Evaluate ``fun``.

        Parameters
        ----------
        t : float
            Time.
        y : FloatArray
            State, shape (n,).
        *args : P.args
            Extra arguments, passed through.
        **kwargs : P.kwargs
            Extra keyword arguments, passed through.

        Returns
        -------
        float
            The event function's value.
        """
        return self.fun(t, y, *args, **kwargs)
