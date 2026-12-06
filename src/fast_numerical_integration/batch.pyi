"""Types of the compiled :mod:`fast_numerical_integration.batch` (``batch.pyx``)."""

from typing import Literal, TypedDict, type_check_only

import numpy as np
import numpy.typing as npt

from fast_numerical_integration.integrators import OdeSystem
from fast_numerical_integration.types import FloatArray

@type_check_only
class _BatchResult(TypedDict):
    """What :func:`integrate_batch` returns (a plain dict at run time)."""

    y: FloatArray
    t: FloatArray
    status: npt.NDArray[np.intc]
    nfev: npt.NDArray[np.intp]

def integrate_batch(system: OdeSystem, t0: float | npt.ArrayLike, t1: float | npt.ArrayLike, y0: npt.ArrayLike,
                    method: Literal["RK23", "RK45", "DOP853"] = "DOP853", *, rtol: float = 1e-3,
                    atol: float = 1e-6, max_step: float = ..., n_threads: int = 1) -> _BatchResult: ...
