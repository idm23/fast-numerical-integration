"""Types of the compiled :mod:`fast_numerical_integration.nbody` (``nbody.pyx``)."""

import numpy.typing as npt

from fast_numerical_integration.integrators import OdeSystem
from fast_numerical_integration.types import FloatArray

class NBodyGravity(OdeSystem):
    """Newtonian gravity for ``N`` point masses in ``n_dims`` dimensions."""

    def __init__(self, masses: npt.ArrayLike, g: float = 1.0, n_dims: int = 2, softening2: float = 0.0) -> None: ...
    @property
    def n_bodies(self) -> int: ...
    @property
    def n_dims(self) -> int: ...
    @property
    def softening2(self) -> float: ...
    @property
    def g(self) -> float: ...
    @property
    def masses_array(self) -> FloatArray: ...
