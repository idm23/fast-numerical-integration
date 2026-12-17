# ``solve_ivp`` and ``solve_hybrid``.
# Included by integrators.pyx, which compiles the whole engine as one module.

# =============================================================================
# Event preparation
# =============================================================================

def _prepare_events(events, args):
    """Normalise ``events`` to EventFunction objects (scipy's prepare_events)."""
    if events is None:
        return [], np.empty(0), np.empty(0)
    if callable(events) or isinstance(events, EventFunction):
        events = (events,)
    out = []
    max_events = np.empty(len(events))
    direction = np.empty(len(events))
    message = ("The `terminal` attribute of each event "
               "must be a boolean or positive integer.")
    for i, event in enumerate(events):
        if isinstance(event, EventFunction):
            ev = event
        else:
            ev = PythonEvent(event, () if args is None else args)
        terminal = ev.terminal
        direction[i] = ev.direction
        if terminal is None or terminal == 0:
            max_events[i] = np.inf
        elif int(terminal) == terminal and terminal > 0:
            max_events[i] = terminal
        else:
            raise ValueError(message)
        out.append(ev)
    return out, max_events, direction



cdef class _EventArray:
    """Owns a C array of fni_event built from EventFunction objects (kept alive)."""

    cdef fni_event* ev
    cdef Py_ssize_t n
    cdef list objs
    cdef bint all_native

    def __cinit__(self, list events, max_events, Py_ssize_t n_states):
        cdef Py_ssize_t e
        cdef EventFunction obj
        self.n = len(events)
        self.objs = events
        self.all_native = True
        self.ev = <fni_event*> malloc((self.n if self.n > 0 else 1) * sizeof(fni_event))
        if self.ev == NULL:
            raise MemoryError()
        for e in range(self.n):
            obj = <EventFunction> events[e]
            obj.check_size(n_states)
            _event_of(obj, max_events[e], &self.ev[e])
            if obj.c_fn == NULL:
                self.all_native = False

    def __dealloc__(self):
        if self.ev != NULL:
            free(self.ev)


# =============================================================================
# Driver
# =============================================================================

cdef object _drive(RungeKutta solver, double t0, object t_eval_obj,
                   Py_ssize_t t_eval_i, bint dense_output, _EventArray events,
                   ResetMap reset=None, object hybrid=None):
    """The solve_ivp main loop (same control flow as scipy's), on the C core.

    With ``hybrid`` (a :class:`_HybridOptions`), terminal events are
    guards handled by ``reset`` through ``fni_hybrid_reset``, exactly as in
    ``fni_integrate_hybrid``.
    """
    cdef fni_solver* s = &solver.s
    cdef Py_ssize_t n = s.n
    cdef Py_ssize_t ncoef = s.tab.n_dense_coef
    cdef Py_ssize_t n_events = events.n
    cdef bint has_t_eval = t_eval_obj is not None
    cdef bint is_hybrid = hybrid is not None
    cdef const double[::1] t_eval
    cdef Py_ssize_t t_eval_i_new, j, k, e, idx, e_found
    cdef int status = 2   # 2 = still running
    cdef int hstatus
    cdef double t_old, t, root
    cdef const double* y_ptr
    cdef double* seg_row
    cdef bint terminate, reset_done, reset_called
    cdef fni_hybrid_options hopt
    cdef fni_hybrid_state hst
    cdef fni_event_scan scan
    cdef fni_reset_fn reset_fn = NULL
    cdef void* reset_ctx = NULL

    if has_t_eval:
        t_eval = t_eval_obj

    traj = _RowBuffer(n)
    cdef _RowBuffer segs = _RowBuffer(2 + n + ncoef * n) if dense_output else None
    # Hybrid dense output always keeps its own breakpoints: the trajectory
    # repeats each reset time (before and after), which ts may not.
    cdef _RowBuffer bounds = (_RowBuffer(0) if (dense_output and (has_t_eval or is_hybrid))
                              else None)
    cdef double[::1] buf = _empty1d(max(n, 1))       # interpolation scratch
    cdef double[::1] y_term = _empty1d(max(n, 1))    # state at a terminal event
    cdef double[::1] y_minus = _empty1d(max(n, 1))   # hybrid: state before a reset

    if not has_t_eval:
        traj.push_row(t0, s.y)
    if bounds is not None:
        bounds.push(t0)

    # Event bookkeeping.
    cdef double[::1] g = _empty1d(max(n_events, 1))
    cdef double[::1] g_new = _empty1d(max(n_events, 1))
    cdef double[::1] counts = np.zeros(max(n_events, 1))
    t_events = [[] for _ in range(n_events)]
    y_events = [[] for _ in range(n_events)]
    reset_t, reset_e, reset_before, reset_after = [], [], [], []
    if n_events > 0:
        _check(fni_events_eval(events.ev, n_events, t0, s.y, n, &g[0]))

    hst.masked = NULL
    hst.t_probe = NULL
    hst.t_fired = NULL
    hst.g_pending = NULL
    scan.mem = NULL
    _check(fni_event_scan_init(&scan, n_events, n))
    if is_hybrid:
        hopt.max_resets = hybrid.max_resets
        hopt.min_dwell = hybrid.min_dwell
        hopt.reselect_step = hybrid.reselect_step
        if reset is not None:
            reset_fn = _reset_of(reset, &reset_ctx)
        _check(fni_hybrid_init(&hst, n_events))

    try:
        while status == 2:
            solver._step()
            if s.status == FNI_FINISHED:
                status = 0
            elif s.status == FNI_FAILED:
                status = -1
                break

            t_old = s.t_old
            t = s.t
            y_ptr = s.y
            reset_done = False
            reset_called = False

            if dense_output:
                solver._ensure_dense()
                idx = segs.push(t_old)
                seg_row = &segs.r[idx, 0]
                seg_row[0] = t_old
                seg_row[1] = t - t_old
                if n > 0:
                    memcpy(seg_row + 2, s.y_old, n * sizeof(double))
                    memcpy(seg_row + 2 + n, s.dense, ncoef * n * sizeof(double))

            if n_events > 0:
                _check(fni_events_begin(s, events.ev, n_events, &g[0], &g_new[0],
                                        &hst if is_hybrid else NULL, &scan))
                terminate = False
                while not terminate:
                    _check(fni_events_next(s, events.ev, n_events, &counts[0],
                                           &hst if is_hybrid else NULL, &scan, &e_found,
                                           &root, &terminate))
                    if e_found < 0:
                        break
                    t_events[e_found].append(root)
                    fni_solver_dense_eval(s, root, &buf[0])
                    y_events[e_found].append(_array_from(&buf[0], n))
                if terminate:
                    status = 1
                    t = root
                    fni_solver_dense_eval(s, t, &y_term[0])
                    y_ptr = &y_term[0]
                    if is_hybrid:
                        if n > 0:
                            memcpy(&y_minus[0], &y_term[0], n * sizeof(double))
                        # Take the t_eval points up to the event from this step's
                        # interpolant before a restart discards it.
                        if has_t_eval:
                            _take_t_eval(s, t_eval, &t_eval_i, t, traj, n)
                        _check(fni_hybrid_reset(s, &hst, &hopt, events.ev, n_events,
                                                &counts[0], e_found, t,
                                                &y_term[0], reset_fn, reset_ctx, &g[0],
                                                &hstatus))
                        reset_called = reset_fn != NULL and (hstatus == 2
                                                             or hstatus == FNI_STATUS_EVENT)
                        if reset_called:
                            reset_t.append(t)
                            reset_e.append(e_found)
                            reset_before.append(_array_from(&y_minus[0], n))
                            reset_after.append(_array_from(&y_term[0], n))
                        status = 2 if hstatus == 2 else hstatus
                        reset_done = True
                if not reset_done:
                    if is_hybrid:
                        fni_hybrid_unmask(&hst, n_events, &g_new[0])
                    g, g_new = g_new, g

            if is_hybrid:
                if not has_t_eval:
                    if reset_done:
                        # Both sides of the event: the state before, then after.
                        traj.push_row(t, &y_minus[0])
                        if reset_called:
                            traj.push_row(t, &y_term[0])
                    elif not (t == t_old and traj.t[traj.count - 1] == t):
                        traj.push_row(t, y_ptr)
                elif not reset_done:
                    _take_t_eval(s, t_eval, &t_eval_i, t, traj, n)
                if bounds is not None:
                    if bounds.t[bounds.count - 1] == t:
                        segs.count -= 1     # zero-length piece (event at the step start)
                    else:
                        bounds.push(t)
                continue

            if not has_t_eval:
                if dense_output and traj.count > 1 and traj.t[traj.count - 1] == t:
                    segs.count -= 1    # scipy's donot_append: drop the duplicate segment
                else:
                    traj.push_row(t, y_ptr)
            else:
                _take_t_eval(s, t_eval, &t_eval_i, t, traj, n)
                if bounds is not None:
                    bounds.push(t)
    finally:
        fni_hybrid_free(&hst)
        fni_event_scan_free(&scan)

    event_logs = tuple(EventLog(t=np.asarray(te), y=np.asarray(ye))
                       for te, ye in zip(t_events, y_events))
    if is_hybrid:
        resets = Resets(t=np.asarray(reset_t, dtype=np.float64),
                        events=np.asarray(reset_e, dtype=np.intp),
                        y_before=np.asarray(reset_before).reshape(-1, n),
                        y_after=np.asarray(reset_after).reshape(-1, n), count=len(reset_t))
    else:
        resets = Resets.none(n)

    ts = traj.times()
    ys = traj.rows().T

    if status < 0:
        return SolveFailure(reason=FailureReason(status), t=ts, y=ys, events=event_logs,
                            resets=resets, nfev=s.nfev, n_accepted=s.n_accepted,
                            n_rejected=s.n_rejected)
    if dense_output:
        sol = OdeSolution(ts if bounds is None else bounds.times(),
                          segs.rows(), s.tab.dense_kind, n, ncoef)
        return DenseSolveSuccess(t=ts, y=ys, stop=Stop(status), events=event_logs,
                                 resets=resets, nfev=s.nfev, n_accepted=s.n_accepted,
                                 n_rejected=s.n_rejected, sol=sol)
    return SolveSuccess(t=ts, y=ys, stop=Stop(status), events=event_logs, resets=resets,
                        nfev=s.nfev, n_accepted=s.n_accepted, n_rejected=s.n_rejected)


cdef int _take_t_eval(fni_solver* s, const double[::1] t_eval, Py_ssize_t* t_eval_i,
                      double t, _RowBuffer traj, Py_ssize_t n) except -1:
    """Interpolate the t_eval points reached by time ``t`` in the last step."""
    cdef Py_ssize_t j, idx, t_eval_i_new
    # The value in t_eval equal to t is included.
    if s.direction > 0:
        t_eval_i_new = _searchsorted(t_eval, t, False)
        if t_eval_i_new > t_eval_i[0]:
            _check(fni_solver_ensure_dense(s))
            for j in range(t_eval_i[0], t_eval_i_new):
                idx = traj.push(t_eval[j])
                if n > 0:
                    fni_solver_dense_eval(s, t_eval[j], &traj.r[idx, 0])
            t_eval_i[0] = t_eval_i_new
    else:
        t_eval_i_new = _searchsorted(t_eval, t, True)
        if t_eval_i[0] > t_eval_i_new:
            _check(fni_solver_ensure_dense(s))
            for j in range(t_eval_i[0] - 1, t_eval_i_new - 1, -1):
                idx = traj.push(t_eval[j])
                if n > 0:
                    fni_solver_dense_eval(s, t_eval[j], &traj.r[idx, 0])
            t_eval_i[0] = t_eval_i_new
    return 0


_EVENT_DETECTION = {"endpoints": FNI_EVENTS_ENDPOINTS, "interior": FNI_EVENTS_INTERIOR}


def _event_detection(event_detection, n_interior):
    """Validate the event detection options; return (mode id, n_interior)."""
    if event_detection not in _EVENT_DETECTION:
        raise ValueError(f"`event_detection` must be one of {list(_EVENT_DETECTION)}.")
    n_interior = operator.index(n_interior)
    if n_interior < 1:
        raise ValueError("`n_interior` must be at least 1.")
    return _EVENT_DETECTION[event_detection], n_interior


def _resolve_method(method):
    """The method's name, from its name or its constructor (:func:`RK45`, ...)."""
    for name, constructor in METHODS.items():
        if method == name or method is constructor:
            return name
    raise ValueError(f"`method` must be one of {list(METHODS)} or one of their constructors.")


def _normalize_args(args):
    if args is None:
        return None
    try:
        return tuple(args)
    except TypeError as exp:
        raise TypeError(
            "Supplied 'args' cannot be unpacked. Please supply `args`"
            f" as a tuple (e.g. `args=({args},)`)"
        ) from exp


def _as_system(fun, args, vectorized):
    if isinstance(fun, OdeSystem):
        if args is not None:
            raise TypeError("`args` cannot be used with a native OdeSystem; set "
                            "runtime parameters with `system.params = ...` instead.")
        return fun
    return PythonOdeSystem(fun, () if args is None else args, vectorized)


def solve_ivp(fun, t_span, y0, method="RK45", t_eval=None, dense_output=False,
              events=None, vectorized=False, args=None, **options):
    """Solve an initial value problem; drop-in for :func:`scipy.integrate.solve_ivp`.

    Parameters
    ----------
    fun : OdeSystem or callable
        Right-hand side. Pass a native :class:`OdeSystem` for full speed. A
        Python callable ``fun(t, y, *args)`` also works, but every evaluation
        goes back through Python.
    t_span : (float, float)
        Interval of integration ``(t0, tf)``; ``tf < t0`` integrates backwards.
    y0 : array_like, shape (n,)
        Initial state (real-valued).
    method : {'RK23', 'RK45', 'DOP853'}, or RK23, RK45 or DOP853
        Default 'RK45', as in scipy.
    t_eval : array_like, optional
        Times at which to store the solution (interpolated with dense output).
    dense_output : bool
        If True, ``result.sol`` is an :class:`OdeSolution`.
    events : callable, EventFunction, or list of them
        Python events follow scipy's conventions (``terminal`` / ``direction``
        attributes). Native :class:`EventFunction` objects avoid the Python
        call overhead.
    vectorized : bool
        For Python callables: call ``fun`` with ``y`` of shape (n, 1).
    args : tuple, optional
        Extra arguments for Python callables ``fun`` and ``events``. Native
        systems take runtime parameters through ``system.params`` instead.
    **options
        ``first_step``, ``max_step``, ``rtol``, ``atol`` (scalar or per
        component). Unknown options trigger a warning, as in scipy. Two
        options go beyond scipy:

        ``event_detection`` : {'endpoints', 'interior'}
            How a crossing is detected within a step. ``'endpoints'`` (the
            default) does as scipy does: it compares each event's sign at the
            two ends of the step, so a pair of crossings inside one step
            (in and back out) goes unseen. ``'interior'`` also compares the
            signs at ``n_interior`` evenly spaced points inside every step,
            evaluated on the step's interpolant. It catches pairs of
            crossings at least ``h / (n_interior + 1)`` apart, at the cost of
            building the interpolant on every step (3 extra RHS evaluations
            per step for DOP853, none for RK23 and RK45) and ``n_interior``
            event evaluations.
        ``n_interior`` : int
            Interior test points per step for ``'interior'`` (default 4).

        In both modes, every root located in a step splits it for the other
        events: an event that crosses and crosses back around another
        event's root is found too, and roots are reported in time order.

    Returns
    -------
    SolveResult
        A :class:`~fast_numerical_integration.results.SolveSuccess` (with
        ``dense_output``, a :class:`~fast_numerical_integration.results.DenseSolveSuccess`,
        which adds ``sol``) or a :class:`~fast_numerical_integration.results.SolveFailure`.
        Both have ``t``, ``y``, ``events`` (one ``EventLog`` per event function),
        ``resets`` (empty here), ``nfev``, ``n_accepted`` and ``n_rejected``; a success
        says how it stopped (``stop``), a failure why (``reason``).
    """
    return _solve(fun, t_span, y0, method, t_eval, dense_output, events, vectorized, args,
                  options, None, None)


cdef object _solve(fun, t_span, y0, method, t_eval, dense_output, events, vectorized, args,
                   dict options, object reset, object hybrid):
    cdef Py_ssize_t t_eval_i = 0
    cdef ResetMap reset_map = None

    method_name = _resolve_method(method)
    t0, tf = map(float, t_span)
    args = _normalize_args(args)
    system = _as_system(fun, args, vectorized)

    if t_eval is not None:
        t_eval = np.asarray(t_eval, dtype=np.float64)
        if t_eval.ndim != 1:
            raise ValueError("`t_eval` must be 1-dimensional.")
        if np.any(t_eval < min(t0, tf)) or np.any(t_eval > max(t0, tf)):
            raise ValueError("Values in `t_eval` are not within `t_span`.")
        d = np.diff(t_eval)
        if tf > t0 and np.any(d <= 0) or tf < t0 and np.any(d >= 0):
            raise ValueError("Values in `t_eval` are not properly sorted.")
        if tf > t0:
            t_eval_i = 0
        else:
            # Make t_eval increasing so it can be binary-searched.
            t_eval = t_eval[::-1]
            t_eval_i = t_eval.shape[0]
        t_eval = np.ascontiguousarray(t_eval)

    solver = RungeKutta(system, t0, y0, tf, method=method_name, **options)

    event_list, max_events, _ = _prepare_events(events, args)
    ev_array = _EventArray(event_list, max_events, solver.n)
    if hybrid is not None:
        reset_map = _as_reset(reset, args, solver.n)

    return _drive(solver, t0, t_eval, t_eval_i, dense_output, ev_array, reset_map, hybrid)


def _as_reset(reset, args, Py_ssize_t n):
    if reset is None:
        return None
    if not isinstance(reset, ResetMap):
        reset = PythonReset(reset, () if args is None else args)
    (<ResetMap> reset).check_size(n)
    return reset


@dataclass(frozen=True)
class _HybridOptions:
    """The fields of fni_hybrid_options, validated."""

    max_resets: int
    min_dwell: float
    reselect_step: bool


def _hybrid_options(max_resets, min_dwell, reselect_step):
    max_resets = -1 if max_resets is None else int(max_resets)
    min_dwell = float(min_dwell)
    if not min_dwell >= 0:
        raise ValueError("`min_dwell` must be non-negative.")
    return _HybridOptions(max_resets=max_resets, min_dwell=min_dwell,
                          reselect_step=bool(reselect_step))


def solve_hybrid(fun, t_span, y0, events, reset, method="RK45", t_eval=None,
                 dense_output=False, vectorized=False, args=None, max_resets=10000,
                 min_dwell=0.0, reselect_step=False, **options):
    """Solve a hybrid system: a flow with guards and reset maps.

    Like :func:`solve_ivp`, except that every **terminal** event is a guard.
    When one fires, ``reset`` maps the state across it and integration
    continues from the event, in the same solver and with the step size
    carried over. Non-terminal events are only recorded, as in ``solve_ivp``.
    The flow may depend on a discrete mode (a switched controller, a contact state)
    that ``reset`` updates. Keep the mode in an object the system and the
    reset map share.

    Parameters
    ----------
    fun, t_span, y0, method, t_eval, dense_output, vectorized, args, **options
        As in :func:`solve_ivp`.
    events : callable, EventFunction, or list of them
        Guards are the terminal ones (``terminal=True``, or a count *k*: the
        guard fires on every *k*-th crossing).
    reset : ResetMap or callable
        ``reset(event, t, y, *args)``: ``event`` is the index of the guard in
        ``events`` and ``y`` the state just before it. Return the state just
        after (length n) to continue, or ``None`` to stop as a terminal event would. A
        native :class:`ResetMap` avoids the Python call overhead.
    max_resets : int or None
        Fail with ``FailureReason.RESET_LIMIT`` when one more reset would exceed this many
        (``None``: no limit).
    min_dwell : float
        Fail with ``FailureReason.ZENO`` if a reset follows the previous
        one by less than this. ``0`` disables the check.
    reselect_step : bool
        Rerun the initial-step heuristic after each reset instead of keeping
        the controller's current step size.

    Returns
    -------
    SolveResult
        As :func:`solve_ivp`, with the resets applied in ``resets``. Without
        ``t_eval``, ``t`` and ``y`` contain each reset time twice: the state before
        it, then after. ``sol`` is piecewise across resets and returns the state
        before a reset at its exact time. ``events`` records every event with the
        state before it.

    Notes
    -----
    Right after a reset, the guard that fired sits on zero, and round-off
    decides its sign. FNI therefore probes it slightly later along the new
    flow (as SUNDIALS' root finder does). That probe sets which side it
    starts on, so the zero it sits on cannot fire it again, while a real
    crossing later in the same step still does. A guard that stays exactly
    zero is masked until it moves away. Events are re-evaluated after the
    reset, and a jump of the state is never counted as a crossing.
    """
    return _solve(fun, t_span, y0, method, t_eval, dense_output, events, vectorized, args,
                  options, reset, _hybrid_options(max_resets, min_dwell, reselect_step))
