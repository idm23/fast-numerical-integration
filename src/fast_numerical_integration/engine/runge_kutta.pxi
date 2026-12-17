# The stepper classes ``RK23``, ``RK45`` and ``DOP853``.
# Included by integrators.pyx, which compiles the whole engine as one module.

# =============================================================================
# Integrators
# =============================================================================

def _warn_extraneous(extraneous):
    if extraneous:
        warnings.warn(
            "The following arguments have no effect for a chosen solver: "
            + ", ".join(f"`{x}`" for x in extraneous) + ".",
            stacklevel=3,
        )



cdef class RungeKutta:
    """Base class for explicit embedded Runge-Kutta methods with adaptive steps.

    Mirrors :class:`scipy.integrate.OdeSolver`: construct it with a problem,
    then call :meth:`step` until ``status != 'running'``. ``method`` picks the
    tableau: ``"RK23"``, ``"RK45"`` (the default) or ``"DOP853"``; :func:`RK23`,
    :func:`RK45` and :func:`DOP853` are the same with the method fixed. ``fun`` may be a
    native :class:`OdeSystem` or a Python callable ``fun(t, y)``. All stepping
    happens in the GIL-free core (``fni_solver``).
    """

    def __cinit__(self, *args, **kwargs):
        self.s.mem = NULL
        self.method = -1

    def __dealloc__(self):
        fni_solver_free(&self.s)

    def __init__(self, fun, double t0, y0, double t_bound, double max_step=INFINITY,
                 rtol=1e-3, atol=1e-6, vectorized=False, first_step=None,
                 event_detection="endpoints", n_interior=4, *, method="RK45", **extraneous):
        cdef fni_options opt
        cdef double[::1] y0_view, rtol_view, atol_view
        cdef void* ctx
        cdef fni_rhs_fn fn
        cdef Py_ssize_t n

        _warn_extraneous(extraneous)
        if method not in METHOD_IDS:
            raise ValueError(f"`method` must be one of {list(METHOD_IDS)}.")
        self.method = METHOD_IDS[method]
        detection, n_int = _event_detection(event_detection, n_interior)

        if isinstance(fun, OdeSystem):
            system = <OdeSystem> fun
        else:
            system = PythonOdeSystem(fun, (), vectorized)

        y0_arr = np.asarray(y0)
        if np.issubdtype(y0_arr.dtype, np.complexfloating):
            raise ValueError("`y0` is complex, but the Cython integrators do not "
                             "support integration in a complex domain.")
        y0_arr = np.array(y0_arr, dtype=np.float64, copy=True)
        if y0_arr.ndim != 1:
            raise ValueError("`y0` must be 1-dimensional.")
        if not np.isfinite(y0_arr).all():
            raise ValueError("All components of the initial state `y0` must be finite.")
        n = y0_arr.shape[0]
        system.check_size(n)

        if max_step <= 0:
            raise ValueError("`max_step` must be positive.")
        rtol_arr = np.asarray(rtol, dtype=np.float64)
        if rtol_arr.ndim > 0 and rtol_arr.shape != (n,):
            raise ValueError("`rtol` has wrong shape.")
        if np.any(rtol_arr < 100 * EPS):
            warnings.warn(
                "At least one element of `rtol` is too small. "
                f"Setting `rtol = np.maximum(rtol, {100 * EPS})`.",
                stacklevel=2,
            )
            rtol_arr = np.maximum(rtol_arr, 100 * EPS)
        atol_arr = np.asarray(atol, dtype=np.float64)
        if atol_arr.ndim > 0 and atol_arr.shape != (n,):
            raise ValueError("`atol` has wrong shape.")
        if np.any(atol_arr < 0):
            raise ValueError("`atol` must be positive.")
        if first_step is not None:
            first = float(first_step)
            if first <= 0:
                raise ValueError("`first_step` must be positive.")
            if first > fabs(t_bound - t0):
                raise ValueError("`first_step` exceeds bounds.")
        else:
            first = -1.0

        rtol_b = np.array(np.broadcast_to(rtol_arr, (max(n, 1),)), dtype=np.float64)
        atol_b = np.array(np.broadcast_to(atol_arr, (max(n, 1),)), dtype=np.float64)
        y0_b = y0_arr if n > 0 else np.zeros(1)
        y0_view = y0_b
        rtol_view = rtol_b
        atol_view = atol_b
        fni_options_init(&opt)
        opt.rtol_vec = &rtol_view[0]
        opt.atol_vec = &atol_view[0]
        opt.first_step = first
        opt.max_step = max_step
        opt.event_detection = detection
        opt.n_interior = n_int

        self.system = system
        self.message = None
        fn = _rhs_of(system, &ctx)
        fni_solver_free(&self.s)
        _check(fni_solver_init(&self.s, self.method, fn, ctx, n, t0, &y0_view[0], t_bound, &opt))

    # --- public Python API (mirrors scipy.integrate.OdeSolver) ----------------

    @property
    def n(self):
        """Number of state components."""
        return self.s.n

    @property
    def t(self):
        """Current time."""
        return self.s.t

    @property
    def t_bound(self):
        """Time at which the integration ends."""
        return self.s.t_bound

    @property
    def direction(self):
        """+1.0 when integrating forwards in time, -1.0 backwards."""
        return self.s.direction

    @property
    def h_abs(self):
        """Size of the next step to try."""
        return self.s.h_abs

    @property
    def nfev(self):
        """Right-hand side evaluations so far."""
        return self.s.nfev

    @property
    def n_accepted(self):
        """Accepted steps so far."""
        return self.s.n_accepted

    @property
    def n_rejected(self):
        """Rejected trial steps so far."""
        return self.s.n_rejected

    @property
    def n_stages(self):
        """Stages per step, without the FSAL evaluation."""
        return self.s.tab.n_stages

    @property
    def order(self):
        """Order of the solution that is propagated."""
        return self.s.tab.order

    @property
    def error_estimator_order(self):
        """Order of the embedded error estimate."""
        return self.s.tab.error_estimator_order

    @property
    def status(self):
        """``'running'``, ``'finished'`` or ``'failed'``."""
        return _STATUS_NAMES[self.s.status]

    @property
    def y(self):
        """Copy of the current state."""
        return _array_from(self.s.y, self.s.n)

    @property
    def t_old(self):
        """Time at the start of the last step, or None before the first step."""
        return self.s.t_old if self.s.has_t_old else None

    @property
    def step_size(self):
        """Size of the last successful step, or None before the first step."""
        return fabs(self.s.t - self.s.t_old) if self.s.has_t_old else None

    @property
    def njev(self):
        """Jacobian evaluations: always 0 for an explicit method (as in SciPy)."""
        return 0

    @property
    def nlu(self):
        """LU decompositions: always 0 for an explicit method (as in SciPy)."""
        return 0

    def step(self):
        """Advance one accepted step.

        Returns
        -------
        str or None
            The failure message if the required step got too small, otherwise None.

        Raises
        ------
        RuntimeError
            If the solver has already finished or failed.
        """
        if self.s.status != FNI_RUNNING:
            raise RuntimeError("Attempt to step on a failed or finished solver.")
        self._step()
        return self.message

    def dense_output(self):
        """Interpolant over the last successful step.

        Returns
        -------
        OdeSolution
            A solution of one segment, from ``t_old`` to ``t``.

        Raises
        ------
        RuntimeError
            Before the first successful step.
        """
        if not self.s.has_t_old:
            raise RuntimeError("Dense output is available after a successful "
                               "step was made.")
        self._ensure_dense()
        cdef Py_ssize_t n = self.s.n, ncoef = self.s.tab.n_dense_coef
        row = np.concatenate((
            [self.s.t_old, self.s.t - self.s.t_old],
            _array_from(self.s.y_old, n),
            _array_from(self.s.dense, ncoef * n),
        ))
        return OdeSolution([self.s.t_old, self.s.t], row[None, :], self.s.tab.dense_kind,
                           n, ncoef)

    cdef int _step(self) except -1:
        _check(fni_solver_step(&self.s))
        if self.s.status == FNI_FAILED:
            self.message = MSG_TOO_SMALL_STEP
        return 0

    cdef int _ensure_dense(self) except -1:
        return _check(fni_solver_ensure_dense(&self.s))


def RK23(*args, **options):
    """Bogacki-Shampine 3(2) pair (``scipy.integrate.RK23``).

    Parameters
    ----------
    *args, **options
        The arguments of :class:`RungeKutta` other than ``method``.

    Returns
    -------
    RungeKutta
        A solver at ``t0``, ready to step.
    """
    return RungeKutta(*args, method="RK23", **options)


def RK45(*args, **options):
    """Dormand-Prince 5(4) pair (``scipy.integrate.RK45``).

    Parameters
    ----------
    *args, **options
        The arguments of :class:`RungeKutta` other than ``method``.

    Returns
    -------
    RungeKutta
        A solver at ``t0``, ready to step.
    """
    return RungeKutta(*args, method="RK45", **options)


def DOP853(*args, **options):
    """Hairer-Wanner 8(5,3) method (``scipy.integrate.DOP853``).

    Uses the blended 5th/3rd-order error estimate. Dense output evaluates the
    three extra stages of the 7th-order continuous extension on demand.

    Parameters
    ----------
    *args, **options
        The arguments of :class:`RungeKutta` other than ``method``.

    Returns
    -------
    RungeKutta
        A solver at ``t0``, ready to step.
    """
    return RungeKutta(*args, method="DOP853", **options)


METHODS = {"RK23": RK23, "RK45": RK45, "DOP853": DOP853}
