"""What an initial-value test problem is, and the solution of a linear one."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TypeAlias

import numpy as np
import numpy.typing as npt
from scipy.linalg import expm

from fast_numerical_integration.integrators import OdeSystem
from fast_numerical_integration.types import FloatArray, Rhs, StateFunction, TimeFunction

#: A value of :attr:`Problem.plot_opts`: a flag, a number, per-component scales, or
#: ``(x, y, label)`` bodies to mark.
PlotOption: TypeAlias = bool | float | tuple[float, ...] | list[tuple[float, float, str]]


@dataclass(frozen=True, eq=False)
class Problem:
    """An initial-value problem with everything needed to test and benchmark it.

    Attributes
    ----------
    rhs : callable
        NumPy ``f(t, y)``.
    native : callable
        Zero-argument factory returning the equivalent native ``OdeSystem``.
    exact : callable, optional
        ``exact(t) -> (n, m)`` for 1-D ``t``; the solution in closed form.
    y_end_ref : ndarray, optional
        Published reference value at ``t_span[1]``.
    invariants : mapping
        ``name -> g(y)`` with ``y`` of shape (n, m); quantities that the exact
        flow conserves.
    plot, plot_pairs, labels, plot_opts
        How :mod:`fast_numerical_integration.suite` draws the solution.
    expect_failure : bool
        The solution blows up inside ``t_span``; integrators should stop with
        status -1.
    """

    name: str
    title: str
    group: str
    rhs: Rhs
    native: Callable[[], OdeSystem]
    y0: FloatArray
    t_span: tuple[float, float]
    exact: TimeFunction | None = None
    y_end_ref: FloatArray | None = None
    ref_source: str = ""
    invariants: Mapping[str, StateFunction] = field(default_factory=dict)
    plot: str = "timeseries"
    plot_pairs: tuple[tuple[int, int], ...] = ()
    labels: tuple[str, ...] = ()
    plot_opts: Mapping[str, PlotOption] = field(default_factory=dict)
    stiff: bool = False
    expect_failure: bool = False
    notes: str = ""

    @property
    def n(self) -> int:
        """Number of states."""
        return self.y0.size

    def with_span(self, t_end: float, name: str | None = None) -> "Problem":
        """Copy of this problem integrated to ``t_end`` (published end value dropped).

        Parameters
        ----------
        t_end : float
            The new end of ``t_span``.
        name : str | None, default None
            Name of the copy (default: unchanged).

        Returns
        -------
        Problem
            The copy.
        """
        from dataclasses import replace

        return replace(self, name=name or self.name, t_span=(self.t_span[0], t_end), y_end_ref=None)


def linear_exact(a: npt.ArrayLike, y0: npt.ArrayLike, t0: float = 0.0) -> TimeFunction:
    """Exact solution of the linear system ``y' = a y``.

    Parameters
    ----------
    a : npt.ArrayLike
        System matrix, shape (n, n).
    y0 : npt.ArrayLike
        State at ``t0``, shape (n,).
    t0 : float, default 0.0
        Initial time.

    Returns
    -------
    TimeFunction
        ``exact(t)``, of shape (n, m) for m times.
    """
    matrix = np.asarray(a, dtype=float)
    start = np.asarray(y0, dtype=float)

    def exact(t: FloatArray) -> FloatArray:
        ts = np.atleast_1d(np.asarray(t, dtype=float))
        return np.column_stack([expm(matrix * (ti - t0)) @ start for ti in ts]).astype(np.float64)

    return exact
