"""Types of the compiled :mod:`fast_numerical_integration.batch` (``batch.pyx``)."""

from typing import Literal

import numpy.typing as npt

from fast_numerical_integration.integrators import OdeSystem
from fast_numerical_integration.results import BatchResult

def integrate_batch(system: OdeSystem, t0: float | npt.ArrayLike, t1: float | npt.ArrayLike, y0: npt.ArrayLike,
                    method: Literal["RK23", "RK45", "DOP853"] = "DOP853", *, rtol: float = 1e-3,
                    atol: float = 1e-6, max_step: float = ..., n_threads: int = 1) -> BatchResult: ...
