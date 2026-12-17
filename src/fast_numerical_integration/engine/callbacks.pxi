# Event functions, reset maps, Jacobians and tangent resets.
# Included by integrators.pyx, which compiles the whole engine as one module.

# =============================================================================
# Event functions
# =============================================================================

cdef class EventFunction:
    """Base class for native event functions ``g(t, y; params)``.

    Subclass in Cython and set ``c_fn``/``c_ctx`` (GIL-free) or override
    ``eval``. Runtime ``params`` work as for :class:`OdeSystem`.
    ``terminal`` and ``direction`` behave like the attributes of scipy event
    callables.
    """

    def __cinit__(self, *args, **kwargs):
        self.n_params = 0
        self.param_names = ()
        self._params = np.zeros(1)
        self.c_fn = NULL
        self.c_ctx = NULL

    def __init__(self, terminal=False, double direction=0.0):
        self.terminal = terminal
        self.direction = direction

    cdef int _init_params(self, values, names=None) except -1:
        buf, k, nm = _init_param_buffer(type(self).__name__, values, names)
        self._params = buf
        self.n_params = k
        self.param_names = nm
        return 0

    cdef double* _params_ptr(self) noexcept:
        return &self._params[0]

    @property
    def params(self):
        """Runtime parameters (copy). Assign to change them in place."""
        return np.asarray(self._params)[:self.n_params].copy()

    @params.setter
    def params(self, value):
        _set_params(self._params, self.n_params, value, type(self).__name__)

    @property
    def has_native_fn(self):
        """True if a GIL-free C function is available."""
        return self.c_fn != NULL

    cdef int check_size(self, Py_ssize_t n) except -1:
        return 0

    cdef double eval(self, double t, const double* y, Py_ssize_t n) except? -1:
        cdef double g
        if self.c_fn == NULL:
            raise NotImplementedError(f"{type(self).__name__} must implement eval() or set c_fn")
        if self.c_fn(t, y, n, self.c_ctx, &g) != 0:
            raise RuntimeError(f"{type(self).__name__}: native event function returned an error code")
        return g

    def __call__(self, double t, y):
        cdef const double[::1] y_view = np.ascontiguousarray(y, dtype=np.float64)
        cdef Py_ssize_t n = y_view.shape[0]
        self.check_size(n)
        return self.eval(t, &y_view[0] if n > 0 else NULL, n)


cdef class PythonEvent(EventFunction):
    """Adapter for a scipy-style event callable ``event(t, y, *args) -> float``.

    Reads ``terminal`` and ``direction`` from the callable's attributes.
    """

    cdef object fun
    cdef tuple args

    def __init__(self, fun, args=()):
        if not callable(fun):
            raise TypeError("event must be callable")
        self.fun = fun
        self.args = tuple(args)
        self.terminal = getattr(fun, "terminal", None)
        self.direction = getattr(fun, "direction", 0)

    cdef double eval(self, double t, const double* y, Py_ssize_t n) except? -1:
        return float(self.fun(t, _array_from(y, n), *self.args))



cdef struct _crossing_ctx:
    Py_ssize_t index
    const double* value     # -> params[0]


cdef int _component_crossing_fn(double t, const double* y, Py_ssize_t n, void* ctx,
                                double* g) noexcept nogil:
    cdef _crossing_ctx* c = <_crossing_ctx*> ctx
    g[0] = y[c.index] - c.value[0]
    return 0


cdef class ComponentCrossing(EventFunction):
    """Native event ``g = y[index] - value``: a state component crosses a level.

    ``value`` is runtime parameter 0 (``ev.params = [new_level]``). Example:
    ``ComponentCrossing(2, 0.0, direction=-1)`` fires when ``z`` passes
    downward through zero.
    """

    cdef _crossing_ctx data

    def __init__(self, Py_ssize_t index, double value=0.0, terminal=False,
                 double direction=0.0):
        super().__init__(terminal, direction)
        if index < 0:
            raise ValueError("index must be non-negative")
        self._init_params([value], ("value",))
        self.data.index = index
        self.data.value = self._params_ptr()
        self.c_fn = _component_crossing_fn
        self.c_ctx = &self.data

    @property
    def index(self):
        """Index of the state component that is watched."""
        return self.data.index

    @property
    def value(self):
        """Level that the component crosses."""
        return self._params[0]

    cdef int check_size(self, Py_ssize_t n) except -1:
        if self.data.index >= n:
            raise IndexError(f"event index {self.data.index} out of range for state of size {n}")
        return 0


# =============================================================================
# Reset maps (hybrid integration)
# =============================================================================

cdef class ResetMap:
    """Base class for native reset maps of :func:`solve_hybrid` / :func:`integrate_hybrid`.

    When a terminal event (a *guard*) fires, the reset map receives the event
    index, the time and the state just before it, and overwrites the state
    with the one just after. Subclass in Cython and either set ``c_fn`` (a
    ``nogil`` :c:type:`fni_reset_fn`) and ``c_ctx``, which also works with
    the GIL-free C API, or override the ``cdef`` method ``eval``. A discrete
    mode, such as which arc or contact state is active, belongs in a context
    that the reset map shares with the system's right-hand side.
    """

    def __cinit__(self, *args, **kwargs):
        self.c_fn = NULL
        self.c_ctx = NULL

    @property
    def has_native_fn(self):
        """True if a GIL-free C function is available."""
        return self.c_fn != NULL

    cdef int check_size(self, Py_ssize_t n) except -1:
        return 0

    cdef int eval(self, Py_ssize_t event, double t, double* y, Py_ssize_t n) except -1:
        cdef int rc
        if self.c_fn == NULL:
            raise NotImplementedError(f"{type(self).__name__} must implement eval() or set c_fn")
        rc = self.c_fn(event, t, y, n, self.c_ctx)
        if rc < 0:
            raise RuntimeError(f"{type(self).__name__}: native reset map returned an error code")
        return rc

    def __call__(self, Py_ssize_t event, double t, y):
        """``reset(event, t, y)``: the post-event state, or None to stop."""
        out = np.array(y, dtype=np.float64, copy=True).reshape(-1)
        cdef double[::1] view = out if out.shape[0] > 0 else np.zeros(1)
        rc = self.eval(event, t, &view[0], out.shape[0])
        return None if rc == FNI_RESET_STOP else out


cdef class PythonReset(ResetMap):
    """Adapter for a callable ``reset(event, t, y, *args)``.

    It returns the post-event state (array-like of length n) to continue, or
    ``None`` to stop the integration at the event.
    """

    cdef object fun
    cdef tuple args

    def __init__(self, fun, args=()):
        if not callable(fun):
            raise TypeError("reset must be callable")
        self.fun = fun
        self.args = tuple(args)

    cdef int eval(self, Py_ssize_t event, double t, double* y, Py_ssize_t n) except -1:
        cdef Py_ssize_t i
        out = self.fun(event, t, _array_from(y, n), *self.args)
        if out is None:
            return FNI_RESET_STOP
        arr = np.asarray(out, dtype=np.float64).reshape(-1)
        if arr.shape[0] != n:
            raise ValueError(f"reset returned {arr.shape[0]} values for a state of size {n}")
        cdef const double[::1] v = np.ascontiguousarray(arr)
        for i in range(n):
            y[i] = v[i]
        return FNI_RESET_CONTINUE


cdef struct _scale_ctx:
    Py_ssize_t index
    const double* factor     # -> params[0]


cdef int _scale_component_fn(Py_ssize_t event, double t, double* y, Py_ssize_t n,
                             void* ctx) noexcept nogil:
    cdef _scale_ctx* c = <_scale_ctx*> ctx
    y[c.index] *= c.factor[0]
    return FNI_RESET_CONTINUE


cdef class ScaleComponent(ResetMap):
    """Native reset ``y[index] *= factor``, for every guard.

    ``factor`` is runtime parameter 0. With ``factor = -e`` on a velocity it
    is an impact with coefficient of restitution ``e`` (a bouncing ball).
    """

    cdef _scale_ctx data
    cdef readonly Py_ssize_t n_params
    cdef double[::1] _params

    def __init__(self, Py_ssize_t index, double factor):
        if index < 0:
            raise ValueError("index must be non-negative")
        self._params = np.array([factor])
        self.n_params = 1
        self.data.index = index
        self.data.factor = &self._params[0]
        self.c_fn = _scale_component_fn
        self.c_ctx = &self.data

    @property
    def index(self):
        """Index of the state component that is scaled."""
        return self.data.index

    cdef int check_size(self, Py_ssize_t n) except -1:
        if self.data.index >= n:
            raise IndexError(f"reset index {self.data.index} out of range for state of size {n}")
        return 0

    @property
    def params(self):
        """Runtime parameters, the factor alone (copy). Assign to change them in place."""
        return np.asarray(self._params).copy()

    @params.setter
    def params(self, value):
        _set_params(self._params, 1, value, "ScaleComponent")


# =============================================================================
# Jacobians and tangent resets (decoupled tangent propagator)
# =============================================================================


cdef class Jacobian:
    """Base class for the Jacobian ``J = df/dy`` of :func:`integrate_tangent`.

    Subclass in Cython and either set ``c_fn`` (a ``nogil`` :c:type:`fni_jacobian_fn`)
    and ``c_ctx``, which also works with the GIL-free C API, or override the ``cdef``
    method ``eval``. ``J`` is dense row-major ``n x n``, or, with a sparsity pattern,
    the pattern's nonzero values in CSR order.
    """

    def __cinit__(self, *args, **kwargs):
        self.c_fn = NULL
        self.c_ctx = NULL

    @property
    def has_native_fn(self):
        """True if a GIL-free C function is available."""
        return self.c_fn != NULL

    cdef int eval(self, double t, const double* y, Py_ssize_t n, double* J) except -1:
        if self.c_fn == NULL:
            raise NotImplementedError(f"{type(self).__name__} must implement eval() or set c_fn")
        if self.c_fn(t, y, n, self.c_ctx, J) != 0:
            raise RuntimeError(f"{type(self).__name__}: native Jacobian returned an error code")
        return 0


cdef class PythonJacobian(Jacobian):
    """Adapter for a callable ``jac(t, y, *args)`` returning the dense ``n x n`` matrix
    (on a sparsity pattern, only its pattern's entries are used)."""

    cdef object fun
    cdef tuple args
    cdef object rows
    cdef object cols

    def __init__(self, fun, args=(), pattern=None):
        if not callable(fun):
            raise TypeError("jac must be callable")
        self.fun = fun
        self.args = tuple(args)
        self.rows = self.cols = None
        if pattern is not None:
            self.rows, self.cols = pattern

    cdef int eval(self, double t, const double* y, Py_ssize_t n, double* J) except -1:
        cdef Py_ssize_t i, k
        arr = np.asarray(self.fun(t, _array_from(y, n), *self.args), dtype=np.float64)
        if arr.shape != (n, n):
            raise ValueError(f"jac returned shape {arr.shape} for a state of size {n}")
        if self.rows is not None:
            arr = arr[self.rows, self.cols]
        cdef const double[::1] v = np.ascontiguousarray(arr).reshape(-1)
        k = v.shape[0]
        for i in range(k):
            J[i] = v[i]
        return 0


cdef class TangentReset:
    """Base class for the map of a tangent across a reset (:func:`integrate_tangent`).

    Receives the event index, the time, the states just before and just after the
    reset, and the tangent ``X`` (``n x m``, row-major), which it overwrites in place.
    Set ``c_fn`` (a ``nogil`` :c:type:`fni_tangent_reset_fn`) and ``c_ctx``, or
    override the ``cdef`` method ``eval``.
    """

    def __cinit__(self, *args, **kwargs):
        self.c_fn = NULL
        self.c_ctx = NULL

    @property
    def has_native_fn(self):
        """True if a GIL-free C function is available."""
        return self.c_fn != NULL

    cdef int eval(self, Py_ssize_t event, double t, const double* y_before,
                  const double* y_after, double* X, Py_ssize_t n, Py_ssize_t m) except -1:
        if self.c_fn == NULL:
            raise NotImplementedError(f"{type(self).__name__} must implement eval() or set c_fn")
        if self.c_fn(event, t, y_before, y_after, X, n, m, self.c_ctx) != 0:
            raise RuntimeError(f"{type(self).__name__}: native tangent reset returned an error code")
        return 0


cdef class PythonTangentReset(TangentReset):
    """Adapter for a callable ``tangent_reset(event, t, y_before, y_after, X, *args)``
    returning the tangent after the reset (``n x m``)."""

    cdef object fun
    cdef tuple args

    def __init__(self, fun, args=()):
        if not callable(fun):
            raise TypeError("tangent_reset must be callable")
        self.fun = fun
        self.args = tuple(args)

    cdef int eval(self, Py_ssize_t event, double t, const double* y_before,
                  const double* y_after, double* X, Py_ssize_t n, Py_ssize_t m) except -1:
        cdef Py_ssize_t i
        Xa = np.array(<double[:n * m]> X if n * m > 0 else np.zeros(0), copy=True).reshape(n, m)
        out = np.asarray(self.fun(event, t, _array_from(y_before, n), _array_from(y_after, n),
                                  Xa, *self.args), dtype=np.float64)
        if out.shape != (n, m):
            raise ValueError(f"tangent_reset returned shape {out.shape}, expected {(n, m)}")
        cdef const double[::1] v = np.ascontiguousarray(out).reshape(-1)
        for i in range(n * m):
            X[i] = v[i]
        return 0


cdef int _jacobian_trampoline(double t, const double* y, Py_ssize_t n, void* ctx,
                              double* J) except -1:
    return (<Jacobian> ctx).eval(t, y, n, J)


cdef int _tangent_reset_trampoline(Py_ssize_t event, double t, const double* y_before,
                                   const double* y_after, double* X, Py_ssize_t n,
                                   Py_ssize_t m, void* ctx) except -1:
    return (<TangentReset> ctx).eval(event, t, y_before, y_after, X, n, m)
