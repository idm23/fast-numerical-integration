"""Type aliases shared by the package's modules (and its stubs)."""

from collections.abc import Callable
from typing import Literal, TypeAlias, TypedDict

import numpy as np
import numpy.typing as npt

#: An array of float64.
FloatArray: TypeAlias = npt.NDArray[np.float64]
#: A NumPy right-hand side ``f(t, y) -> dy/dt``.
Rhs: TypeAlias = Callable[[float, FloatArray], FloatArray]
#: A function of states, ``g(y)`` with ``y`` of shape (n, m), one value per column.
StateFunction: TypeAlias = Callable[[FloatArray], FloatArray]
#: A function of times, ``x(t)`` of shape (n, m) for ``t`` of shape (m,).
TimeFunction: TypeAlias = Callable[[FloatArray], FloatArray]


class Options(TypedDict, total=False):
    """Tolerances and step limits every integrator takes, for ``**options`` built ahead of calls.

    A call cannot also name one of these keys: a type checker counts a key as present
    whether or not the dict has it.
    """

    rtol: float
    atol: float
    first_step: float
    max_step: float


class MethodOptions(Options, total=False):
    """:class:`Options` with the method."""

    method: Literal["RK23", "RK45", "DOP853"]
