"""Testing utilities: run SciPy with the Cython engine's floating-point summation order.

:func:`scipy_with_our_summation_order` temporarily patches SciPy's explicit
Runge-Kutta internals (``rk_step``, the embedded error norms and the RMS norm
used by the initial-step heuristic) so they add terms in exactly the order the
Cython loops do. Everything else, including step-size control, acceptance and
bookkeeping, remains SciPy's own code.

With the patch applied, SciPy and :func:`fast_numerical_integration.integrators.solve_ivp`
produce bit-identical trajectories (given the same RHS object). This separates
genuine algorithmic differences, of which there are none, from rounding
differences. Rounding differences are otherwise amplified on problems where the
step controller is driven by round-off: DOP853 near the noise floor, stiff
problems on the stability boundary, chaotic systems.

Assumes the extension is compiled without fused multiply-add contraction (the
default x86-64 build flags).
"""

import contextlib
from collections.abc import Callable, Iterator, Sequence
from typing import Protocol, TypeAlias, TypedDict, Unpack, overload
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
import scipy.integrate._ivp.common as scipy_common
import scipy.integrate._ivp.rk as scipy_rk
from scipy.integrate import solve_ivp as scipy_solve_ivp

from fast_numerical_integration.results import (
    DenseSolveResult,
    DenseSolveSuccess,
    IntegrateFailure,
    IntegrateResult,
    IntegrateSuccess,
    SolveFailure,
    SolveResult,
    SolveSuccess,
    TangentResult,
    TangentSuccess,
)
from fast_numerical_integration.types import FloatArray, Rhs


def _rk_step_our_order(fun: Rhs, t: float, y: FloatArray, f: FloatArray, h: float, a: FloatArray,
                       b: FloatArray, c: FloatArray, k: FloatArray) -> tuple[FloatArray, FloatArray]:
    k[0] = f
    n_stages = len(b)
    for s in range(1, n_stages):
        acc = np.zeros_like(y)
        for j in range(s):
            if a[s, j] != 0.0:
                acc = acc + a[s, j] * k[j]
        k[s] = fun(t + c[s] * h, y + h * acc)
    acc = np.zeros_like(y)
    for j in range(n_stages):
        if b[j] != 0.0:
            acc = acc + b[j] * k[j]
    y_new = y + h * acc
    f_new = fun(t + h, y_new)
    k[-1] = f_new
    return y_new, f_new


def _sequential_sum_of_squares(x: FloatArray) -> float:
    acc = 0.0
    for v in np.ravel(x):
        acc += float(v * v)
    return acc


def _rk_error_norm_our_order(self: scipy_rk.RungeKutta, k: FloatArray, h: float, scale: FloatArray) -> float:
    e = np.zeros(k.shape[1])
    for j in range(k.shape[0]):
        e = e + k[j] * self.E[j]
    return float(np.sqrt(_sequential_sum_of_squares(h * e / scale) / scale.size))


def _dop853_error_norm_our_order(self: scipy_rk.DOP853, k: FloatArray, h: float, scale: FloatArray) -> float:
    e5 = np.zeros(k.shape[1])
    e3 = np.zeros(k.shape[1])
    for j in range(k.shape[0]):
        e5 = e5 + k[j] * self.E5[j]
        e3 = e3 + k[j] * self.E3[j]
    inv = 1.0 / scale
    a = _sequential_sum_of_squares(e5 * inv)
    b = _sequential_sum_of_squares(e3 * inv)
    if a == 0 and b == 0:
        return 0.0
    return float(abs(h) * a / np.sqrt((a + 0.01 * b) * len(scale)))


def _rms_norm_our_order(x: FloatArray) -> float:
    return float(np.sqrt(_sequential_sum_of_squares(x) / x.size))


@contextlib.contextmanager
def scipy_with_our_summation_order() -> Iterator[None]:
    with (patch.object(scipy_rk, "rk_step", _rk_step_our_order),
          patch.object(scipy_rk.RungeKutta, "_estimate_error_norm", _rk_error_norm_our_order),
          patch.object(scipy_rk.DOP853, "_estimate_error_norm", _dop853_error_norm_our_order),
          patch.object(scipy_common, "norm", _rms_norm_our_order)):
        yield


class DenseOutput(Protocol):
    """A dense-output interpolant, SciPy's or ours: what the parity tests compare."""

    @property
    def n_segments(self) -> int: ...
    @property
    def ts(self) -> FloatArray: ...
    @property
    def t_min(self) -> float: ...
    @property
    def t_max(self) -> float: ...

    def __call__(self, t: npt.ArrayLike) -> FloatArray: ...


class ScipyResult(Protocol):
    """The fields of SciPy's ``OdeResult`` the parity tests compare."""

    status: int
    message: str
    success: bool
    nfev: int
    t: FloatArray
    y: FloatArray
    t_events: list[FloatArray] | None
    y_events: list[FloatArray] | None
    sol: DenseOutput | None


#: A result of either library: ours (typed), or SciPy's ``OdeResult`` (a dict).
AnyResult: TypeAlias = SolveResult | IntegrateResult | ScipyResult


@overload
def expect_success(result: DenseSolveResult) -> DenseSolveSuccess: ...
@overload
def expect_success(result: SolveResult) -> SolveSuccess: ...
@overload
def expect_success(result: TangentResult) -> TangentSuccess: ...
@overload
def expect_success(result: IntegrateResult) -> IntegrateSuccess: ...
def expect_success(result: SolveResult | IntegrateResult) -> SolveSuccess | IntegrateSuccess:
    """``result``'s success; an ``AssertionError`` with the failure's message if it failed."""
    if isinstance(result, SolveFailure | IntegrateFailure):
        raise AssertionError(f"the integration failed: {result.message}")
    return result


def scipy_status(result: AnyResult) -> int:
    """SciPy's ``status`` code of ``result``: 0 at the end, 1 at a terminal event, negative on failure."""
    if isinstance(result, SolveSuccess | IntegrateSuccess):
        return int(result.stop)
    if isinstance(result, SolveFailure | IntegrateFailure):
        return int(result.reason)
    return result.status


def event_times(result: AnyResult) -> list[FloatArray]:
    """The located events' times, one array per event function (none without events)."""
    if isinstance(result, SolveSuccess | SolveFailure | IntegrateSuccess | IntegrateFailure):
        return [log.t for log in result.events]
    return [] if result.t_events is None else list(result.t_events)


def event_states(result: AnyResult) -> list[FloatArray]:
    """The states at the located events, one array per event function (none without events)."""
    if isinstance(result, SolveSuccess | SolveFailure | IntegrateSuccess | IntegrateFailure):
        return [log.y for log in result.events]
    return [] if result.y_events is None else list(result.y_events)


def dense_output(result: SolveResult | ScipyResult) -> DenseOutput | None:
    """The interpolant of ``result``, if it was asked for and the solve succeeded."""
    if isinstance(result, DenseSolveSuccess):
        return result.sol
    if isinstance(result, SolveSuccess | SolveFailure):
        return None
    return result.sol


class ScipyOptions(TypedDict, total=False):
    """Keyword options of :func:`scipy.integrate.solve_ivp` the parity tests pass."""

    method: str
    t_eval: npt.ArrayLike | None
    dense_output: bool
    events: Callable[..., float] | Sequence[Callable[..., float]] | None
    vectorized: bool
    args: Sequence[object] | None
    first_step: float | None
    max_step: float
    rtol: npt.ArrayLike
    atol: npt.ArrayLike


def matched_solve_ivp(fun: Callable[..., npt.ArrayLike], t_span: Sequence[float], y0: npt.ArrayLike,
                      **options: Unpack[ScipyOptions]) -> ScipyResult:
    """:func:`scipy.integrate.solve_ivp` run under :func:`scipy_with_our_summation_order`.

    Use this, not stock SciPy, wherever a test requires *exact* agreement
    (RHS evaluation counts, step sequences). Stock SciPy's rounding depends on
    the platform (NumPy's SIMD kernels and the C runtime's ``pow``), and in
    rounding-sensitive regimes (error estimates at the noise floor, stiff
    problems on the stability boundary) its step counts then vary between
    machines. The matched run uses deterministic elementwise arithmetic in our
    order, so it is bit-identical to our engine on every platform.

    Dense output is not patched: event roots can still differ by an ulp.
    """
    with scipy_with_our_summation_order():
        return scipy_solve_ivp(fun, t_span, y0, **options)
