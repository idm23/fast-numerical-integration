"""Structural types for what Python code uses of FNI's native objects.

:class:`~fast_numerical_integration.integrators.OdeSystem`,
:class:`~fast_numerical_integration.integrators.EventFunction` and
:class:`~fast_numerical_integration.integrators.ResetMap` are Cython ``cdef`` classes. The
integrator calls a native right-hand side, event or reset through its C method table, which
is what lets a step run without the GIL, so a native one must subclass its base. That is
the only inheritance FNI asks for.

Python code that only reads or calls such an object should ask for one of these Protocols
instead: any object of the same shape satisfies it, native or not. Each is also a callable
of the shape :func:`~fast_numerical_integration.integrators.solve_ivp` takes for a Python
right-hand side or event, so a value of one of these types can be passed straight to it.
"""

from typing import Protocol

import numpy.typing as npt

from fast_numerical_integration.types import FloatArray


class Parametrized(Protocol):
    """Runtime parameters, read and set by name order."""

    @property
    def n_params(self) -> int: ...
    @property
    def param_names(self) -> tuple[str, ...]: ...
    @property
    def params(self) -> FloatArray: ...
    @params.setter
    def params(self, value: npt.ArrayLike) -> None: ...


class RightHandSide(Parametrized, Protocol):
    """``dy/dt = f(t, y; params)``: what an :class:`OdeSystem` offers Python."""

    @property
    def n_states(self) -> int: ...
    @property
    def has_native_fn(self) -> bool: ...
    def __call__(self, t: float, y: npt.ArrayLike) -> FloatArray: ...


class EventGuard(Parametrized, Protocol):
    """``g(t, y; params)``, located where it crosses zero: what an :class:`EventFunction` offers."""

    terminal: bool | int
    direction: float

    @property
    def has_native_fn(self) -> bool: ...
    def __call__(self, t: float, y: npt.ArrayLike) -> float: ...


class StateReset(Protocol):
    """``y_after = r(event, t, y)`` at an event, or None to stop: what a :class:`ResetMap` offers."""

    @property
    def has_native_fn(self) -> bool: ...
    def __call__(self, event: int, t: float, y: npt.ArrayLike) -> FloatArray | None: ...
