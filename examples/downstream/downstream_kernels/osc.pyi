"""Types of the compiled :mod:`downstream_kernels.osc` (``osc.pyx``)."""

from fast_numerical_integration.integrators import OdeSystem

class Oscillator(OdeSystem):
    """``x'' = -w2 x`` as a native system with one parameter, ``w2``."""

    def __init__(self, w2: float) -> None: ...

def endpoint(w2: float, t1: float) -> tuple[float, float, int]:
    """``(x, v, nfev)`` at ``t1`` from ``(1, 0)``, through the C API."""

def endpoint_tangent(
    w2: float, t1: float
) -> tuple[tuple[float, float], tuple[tuple[float, float], tuple[float, float]], int]:
    """``((x, v), X, n_jac)`` at ``t1``: the state and the flow's Jacobian, through the C API."""
