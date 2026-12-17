# Python <-> core glue, and right-hand sides.
# Included by integrators.pyx, which compiles the whole engine as one module.

# =============================================================================
# Python <-> core glue
# =============================================================================

cdef int _check(int rc) except -1:
    """Turn a core return code into a Python exception (or propagate one)."""
    if rc == FNI_OK:
        return 0
    if PyErr_Occurred():
        return -1          # an eval()/callable raised: propagate that exception
    if rc == FNI_ERR_CALLBACK:
        raise RuntimeError("a native right-hand side or event function returned an error code")
    if rc == FNI_ERR_ALLOC:
        raise MemoryError()
    if rc == FNI_ERR_ROOT_SIGN:
        raise ValueError("f(a) and f(b) must have different signs")
    if rc == FNI_ERR_ROOT_CONV:
        raise RuntimeError(f"Failed to converge after {BRENTQ_MAXITER} iterations.")
    raise ValueError("invalid argument passed to the integration core")


# Trampolines: let the GIL-free core call eval() overrides / Python callables.
# They need the GIL, so they are only used when the caller holds it (the Python
# path never releases it while one is installed). An exception raised inside
# eval() stays set, the core unwinds with FNI_ERR_CALLBACK, and _check
# re-raises it.

cdef int _system_trampoline(double t, const double* y, double* dydt, Py_ssize_t n,
                            void* ctx) except -1:
    return (<OdeSystem> ctx).eval(t, y, dydt, n)


cdef int _event_trampoline(double t, const double* y, Py_ssize_t n, void* ctx,
                           double* g) except -1:
    g[0] = (<EventFunction> ctx).eval(t, y, n)
    return 0


cdef inline fni_rhs_fn _rhs_of(OdeSystem system, void** ctx) noexcept:
    if system.c_fn != NULL:
        ctx[0] = system.c_ctx
        return system.c_fn
    ctx[0] = <void*> system
    return <fni_rhs_fn> _system_trampoline


cdef inline void _event_of(EventFunction ev, double max_events, fni_event* out) noexcept:
    if ev.c_fn != NULL:
        out.fn = ev.c_fn
        out.ctx = ev.c_ctx
    else:
        out.fn = <fni_event_fn> _event_trampoline
        out.ctx = <void*> ev
    out.direction = ev.direction
    out.max_events = max_events


cdef int _reset_trampoline(Py_ssize_t event, double t, double* y, Py_ssize_t n,
                           void* ctx) except -1:
    return (<ResetMap> ctx).eval(event, t, y, n)


cdef inline fni_reset_fn _reset_of(ResetMap reset, void** ctx) noexcept:
    if reset.c_fn != NULL:
        ctx[0] = reset.c_ctx
        return reset.c_fn
    ctx[0] = <void*> reset
    return <fni_reset_fn> _reset_trampoline


cdef inline Py_ssize_t _searchsorted(const double[::1] a, double v, bint left) noexcept:
    """``np.searchsorted(a, v, side='left'|'right')`` for ascending ``a``."""
    cdef Py_ssize_t lo = 0, hi = a.shape[0], mid
    while lo < hi:
        mid = (lo + hi) >> 1
        if (a[mid] < v) if left else (a[mid] <= v):
            lo = mid + 1
        else:
            hi = mid
    return lo


cdef _init_param_buffer(obj_name, values, names):
    arr = np.array([] if values is None else values, dtype=np.float64).reshape(-1)
    k = arr.size
    if names is None:
        names = tuple(f"p{i}" for i in range(k))
    else:
        names = tuple(str(nm) for nm in names)
        if len(names) != k:
            raise ValueError(f"{obj_name}: {len(names)} parameter names for {k} parameters")
    buf = np.zeros(max(k, 1))
    buf[:k] = arr
    return buf, k, names


cdef _set_params(double[::1] buf, Py_ssize_t k, value, obj_name):
    cdef Py_ssize_t i
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size != k:
        raise ValueError(f"{obj_name} has {k} parameters, got {arr.size} values")
    for i in range(k):
        buf[i] = arr[i]      # in place: c_ctx pointers into the buffer stay valid


# =============================================================================
# Right-hand sides
# =============================================================================

cdef class OdeSystem:
    """Base class for native right-hand sides ``dy/dt = f(t, y; params)``.

    Subclass in Cython. Either:

    - set ``c_fn`` (a ``nogil`` C function, see ``fni_rhs_fn``) and ``c_ctx``
      in ``__init__``. The engine then calls it directly, and the system also
      works with the GIL-free C API; or
    - override the ``cdef`` method ``eval`` (works everywhere except GIL-free
      integration).

    Runtime parameters: call ``self._init_params(values, names)`` in
    ``__init__`` and read ``self._params[i]``, or point ``c_ctx`` at
    ``self._params_ptr()``. Users change them between solves with
    ``system.params = [...]`` without recompiling. Instances are also callable
    from Python as ``system(t, y) -> ndarray``, so the same object works with
    :func:`scipy.integrate.solve_ivp`.
    """

    def __cinit__(self, *args, **kwargs):
        self.n_states = -1
        self.n_params = 0
        self.param_names = ()
        self._params = np.zeros(1)
        self.c_fn = NULL
        self.c_ctx = NULL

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
        """True if a GIL-free C function is available (usable by :func:`integrate` without the GIL)."""
        return self.c_fn != NULL

    cdef int check_size(self, Py_ssize_t n) except -1:
        if self.n_states >= 0 and n != self.n_states:
            raise ValueError(f"system expects {self.n_states} states, y0 has {n}")
        return 0

    cdef int eval(self, double t, const double* y, double* dydt, Py_ssize_t n) except -1:
        if self.c_fn == NULL:
            raise NotImplementedError(f"{type(self).__name__} must implement eval() or set c_fn")
        if self.c_fn(t, y, dydt, n, self.c_ctx) != 0:
            raise RuntimeError(f"{type(self).__name__}: native RHS returned an error code")
        return 0

    def __call__(self, double t, y):
        cdef const double[::1] y_view = np.ascontiguousarray(y, dtype=np.float64)
        cdef Py_ssize_t n = y_view.shape[0]
        if self.n_states >= 0 and n != self.n_states:
            raise ValueError(f"expected state of size {self.n_states}, got {n}")
        out = _empty1d(n)
        cdef double[::1] out_view = out
        if n > 0:
            self.eval(t, &y_view[0], &out_view[0], n)
        return out


cdef class PythonOdeSystem(OdeSystem):
    """Adapter that wraps a Python callable ``fun(t, y, *args) -> array_like``.

    This path calls back into Python on every RHS evaluation. It is useful for
    correctness checks and for measuring integrator overhead separately from
    RHS cost. For speed, write a native :class:`OdeSystem` instead.

    With ``vectorized=True`` the callable receives ``y`` of shape (n, 1) and may
    return shape (n, 1), as with scipy's ``vectorized`` option.
    """

    cdef object fun
    cdef tuple args
    cdef bint vectorized

    def __init__(self, fun, args=(), vectorized=False):
        if not callable(fun):
            raise TypeError("fun must be callable")
        self.fun = fun
        self.args = tuple(args)
        self.vectorized = vectorized

    cdef int eval(self, double t, const double* y, double* dydt, Py_ssize_t n) except -1:
        # Give the callable a fresh array each call (as scipy does) so it may
        # safely keep a reference to its input.
        y_arr = _array_from(y, n)
        if self.vectorized:
            result = self.fun(t, y_arr[:, None], *self.args)
        else:
            result = self.fun(t, y_arr, *self.args)
        cdef const double[::1] r_view = np.ascontiguousarray(result, dtype=np.float64).reshape(-1)
        if r_view.shape[0] != n:
            raise ValueError(
                f"fun returned {r_view.shape[0]} values, expected {n}")
        if n > 0:
            memcpy(dydt, &r_view[0], n * sizeof(double))
        return 0
