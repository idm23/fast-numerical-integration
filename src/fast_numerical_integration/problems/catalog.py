"""Canonical initial-value test problems with references, invariants and plot specs.

Every problem has a NumPy right-hand side (used by SciPy and as an independent
check of the native code), a factory for the equivalent native
:class:`~fast_numerical_integration.integrators.OdeSystem`, and where possible
an exact solution or a published reference value.

Sources
-------
DETEST (A1-E5)
    T. E. Hull, W. H. Enright, B. M. Fellen and A. E. Sedgwick, "Comparing
    numerical methods for ordinary differential equations", SIAM J. Numer.
    Anal. 9 (1972). Definitions and the reference end values ``y_end_ref``
    follow the Enright & Pryce (1987) version, as implemented in J. Burkardt's
    TEST_ODE (``test_ode.f90``, MIT licence).
Hairer-Norsett-Wanner
    E. Hairer, S. P. Norsett, G. Wanner, "Solving Ordinary Differential
    Equations I", 2nd ed. (Arenstorf orbit, Pleiades, Brusselator, Lorenz,
    Van der Pol) and vol. II (Robertson).
Geometric / long-time
    E. Hairer, C. Lubich, G. Wanner, "Geometric Numerical Integration": Kepler
    problem over many periods and the outer solar system (here DETEST C5's
    data integrated for 2e5 days).
"""

from collections.abc import Sequence
from functools import cache

import numpy as np
import numpy.typing as npt

from fast_numerical_integration.integrators import solve_ivp
from fast_numerical_integration.problems.classics import hairer, long_time, stability
from fast_numerical_integration.problems.detest import detest_a, detest_b, detest_c, detest_d, detest_e
from fast_numerical_integration.problems.problem import Problem
from fast_numerical_integration.results import DenseSolveSuccess
from fast_numerical_integration.types import FloatArray

GROUPS = ("detest", "hairer", "long_time", "stability")


@cache
def all_problems() -> tuple[Problem, ...]:
    """Every problem of the catalog, group by group.

    Returns
    -------
    tuple[Problem, ...]
        The problems.
    """
    return tuple(detest_a() + detest_b() + detest_c() + detest_d() + detest_e()
                 + hairer() + long_time() + stability())


def get(name: str) -> Problem:
    """Problem of a given name.

    Parameters
    ----------
    name : str
        The problem's ``name``.

    Returns
    -------
    Problem
        The problem.

    Raises
    ------
    KeyError
        If no problem has that name.
    """
    for p in all_problems():
        if p.name == name:
            return p
    raise KeyError(name)


def by_group(group: str) -> tuple[Problem, ...]:
    """Problems of one group.

    Parameters
    ----------
    group : str
        One of :data:`GROUPS`.

    Returns
    -------
    tuple[Problem, ...]
        The problems, in the catalog's order.
    """
    return tuple(p for p in all_problems() if p.group == group)


def detest() -> tuple[Problem, ...]:
    """Problems of the DETEST set (A1 to E5).

    Returns
    -------
    tuple[Problem, ...]
        The problems, in the catalog's order.
    """
    return by_group("detest")


# =============================================================================
# References
# =============================================================================

REFERENCE_RTOL = 1e-13
REFERENCE_ATOL = 1e-15


@cache
def _tight_solution(name: str) -> DenseSolveSuccess:
    p = get(name)
    sol = solve_ivp(p.native(), p.t_span, p.y0, method="DOP853", dense_output=True,
                    rtol=REFERENCE_RTOL, atol=REFERENCE_ATOL)
    if not isinstance(sol, DenseSolveSuccess):
        raise RuntimeError(f"reference integration of {name} failed: {sol.message}")
    return sol


def reference(p: Problem, t: float | Sequence[float] | FloatArray) -> FloatArray:
    """Reference solution at times ``t`` (shape (n, m)).

    The exact solution if known, otherwise a DOP853 solution at rtol=1e-13.
    The tight solution is cross-checked against SciPy's (independent) Radau in
    ``tests/accuracy``.

    Parameters
    ----------
    p : Problem
        The problem.
    t : float | Sequence[float] | FloatArray
        Times at which to evaluate it.

    Returns
    -------
    FloatArray
        The states, one column per time.
    """
    ts = np.atleast_1d(np.asarray(t, dtype=float))
    if p.exact is not None:
        return p.exact(ts)
    return _tight_solution(p.name).sol(ts)


def reference_end(p: Problem) -> FloatArray:
    """Best available value at ``t_span[1]``: exact, then published, then computed.

    Parameters
    ----------
    p : Problem
        The problem.

    Returns
    -------
    FloatArray
        The state, shape (n,).
    """
    if p.exact is not None:
        return p.exact(np.array([p.t_span[1]]))[:, 0]
    if p.y_end_ref is not None:
        return np.asarray(p.y_end_ref, dtype=float)
    return _tight_solution(p.name).y[:, -1]


def solution_scale(p: Problem) -> float:
    """Magnitude used to make errors relative: ``max(|y0|, |y_end|)`` (max-norm).

    Using the end value alone would make decaying problems (A1 ends at 2e-9)
    report the absolute-tolerance floor as a huge relative error.

    Parameters
    ----------
    p : Problem
        The problem.

    Returns
    -------
    float
        The scale.
    """
    return float(max(np.max(np.abs(p.y0)), np.max(np.abs(reference_end(p))), 1e-300))


def end_error(p: Problem, y_end: npt.ArrayLike) -> float:
    """Max-norm error at ``t_span[1]`` divided by :func:`solution_scale`.

    Parameters
    ----------
    p : Problem
        The problem.
    y_end : npt.ArrayLike
        A computed state at ``t_span[1]``.

    Returns
    -------
    float
        The relative error.
    """
    ref = reference_end(p)
    return float(np.max(np.abs(np.asarray(y_end) - ref)) / solution_scale(p))
