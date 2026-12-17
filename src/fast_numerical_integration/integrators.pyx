# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""Cython explicit Runge-Kutta integrators: RK23, RK45 and DOP853.

A step-for-step reimplementation of :func:`scipy.integrate.solve_ivp` with the
``RK23``, ``RK45`` and ``DOP853`` methods. It uses the same tableaus, the same
initial-step heuristic, the same error norms and the same step-size controller
(safety 0.9, factors in [0.2, 10]), so it takes the same steps and makes the
same number of RHS evaluations as SciPy. Differences are limited to
floating-point summation order.

Architecture
------------
All numerics live in a plain-C, GIL-free core (the ``fni_*`` functions
declared in ``integrators.pxd``): a solver struct, single-step and
dense-output routines, event detection with Brent root finding, and
``fni_integrate``, which runs a whole integration. Right-hand sides and events
are C function pointers plus a context pointer. Other Cython modules can
``cimport`` the core and call it inside ``with nogil`` (multiple shooting,
threads, tight loops).

The Python layer (:func:`solve_ivp`, the stepper classes, :func:`integrate`)
is a thin wrapper over that single core, so both paths take bit-identical
steps. :class:`OdeSystem` / :class:`EventFunction` subclasses that provide a
``nogil`` C function (``c_fn``) are called directly. Python callables and
Cython ``eval`` overrides are reached through a trampoline that holds the GIL.

Supported ``solve_ivp`` features: ``t_eval``, ``dense_output`` (returns an
:class:`OdeSolution`), ``events`` (terminal as a bool or count, plus direction;
roots found by Brent's method on the dense interpolant; see the event scan
below for detection within a step), ``vectorized``,
``args``, ``first_step``, ``max_step``, and scalar or per-component
``rtol``/``atol``. Native systems and events also carry a runtime ``params``
vector for continuation without recompiling.

Not supported: complex-valued ``y0``.
"""

cimport numpy as cnp
from cpython.exc cimport PyErr_Occurred
from libc.math cimport fabs, sqrt, pow, nextafter, INFINITY, NAN
from libc.stdlib cimport malloc, free
from libc.string cimport memcpy

import operator
import warnings
from dataclasses import dataclass
from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt

from fast_numerical_integration import tableaus
from fast_numerical_integration.results import (
    DenseSolveSuccess,
    EventLog,
    FailureReason,
    IntegrateFailure,
    IntegrateSuccess,
    Resets,
    SolveFailure,
    SolveSuccess,
    Stop,
    TangentSuccess,
)
from fast_numerical_integration.types import FloatArray

cnp.import_array()

# Step-size controller constants (identical to scipy.integrate._ivp.rk).
cdef double SAFETY = 0.9
cdef double MIN_FACTOR = 0.2
cdef double MAX_FACTOR = 10.0

cdef double EPS = 2.220446049250313e-16   # np.finfo(float).eps
cdef int BRENTQ_MAXITER = 100

_STATUS_NAMES = {FNI_RUNNING: "running", FNI_FINISHED: "finished", FNI_FAILED: "failed"}

MSG_TOO_SMALL_STEP = FailureReason.STEP_TOO_SMALL.message

METHOD_IDS = {"RK23": FNI_RK23, "RK45": FNI_RK45, "DOP853": FNI_DOP853}


cdef inline cnp.ndarray _empty1d(Py_ssize_t n):
    cdef cnp.npy_intp dims[1]
    dims[0] = n
    return cnp.PyArray_EMPTY(1, dims, cnp.NPY_FLOAT64, 0)


cdef inline cnp.ndarray _empty2d(Py_ssize_t rows, Py_ssize_t cols):
    cdef cnp.npy_intp dims[2]
    dims[0] = rows
    dims[1] = cols
    return cnp.PyArray_EMPTY(2, dims, cnp.NPY_FLOAT64, 0)


cdef inline cnp.ndarray _array_from(const double* src, Py_ssize_t n):
    """Fresh 1-D ndarray holding a copy of ``n`` doubles."""
    out = _empty1d(n)
    if n > 0:
        memcpy(cnp.PyArray_DATA(out), src, n * sizeof(double))
    return out


# The engine, in the order it builds on itself: the plain-C core first, then the Python
# layer. One translation unit, so the core's inline functions stay inline across files.
include "engine/tableaus.pxi"
include "engine/stepper.pxi"
include "engine/event_scan.pxi"
include "engine/hybrid.pxi"
include "engine/tangent.pxi"
include "engine/integrate.pxi"
include "engine/systems.pxi"
include "engine/callbacks.pxi"
include "engine/solution.pxi"
include "engine/runge_kutta.pxi"
include "engine/drivers.pxi"
include "engine/endpoint.pxi"
