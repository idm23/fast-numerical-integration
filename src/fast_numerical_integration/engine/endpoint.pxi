# Endpoint-only integration: ``integrate``, ``integrate_hybrid`` and ``integrate_tangent``.
# Included by integrators.pyx, which compiles the whole engine as one module.

# =============================================================================
# Endpoint integration on the C API
# =============================================================================

def integrate(fun, t_span, y0, method="RK45", *, rtol=1e-3, atol=1e-6, first_step=None,
              max_step=np.inf, events=None, args=None, max_records=1024, release_gil=None,
              event_detection="endpoints", n_interior=4):
    """Integrate to the end of ``t_span`` (or a terminal event) via ``fni_integrate``.

    The lean counterpart to :func:`solve_ivp` for when only the endpoint (and
    the event locations) matter, as in shooting methods. No trajectory is
    stored. It takes exactly the same steps as :func:`solve_ivp`.

    If ``fun`` and every event provide a native C function (``has_native_fn``),
    the whole integration runs without the GIL, so Python threads calling
    ``integrate`` run in parallel.

    Parameters
    ----------
    fun, t_span, y0, method, events, args
        As in :func:`solve_ivp`.
    rtol, atol : float or array_like
        Relative and absolute tolerances (scalar or per component).
    first_step : float, optional
        Size of the first step (default: chosen by SciPy's heuristic).
    max_step : float
        Largest step allowed.
    max_records : int
        Events to keep; further ones are only counted.
    release_gil : bool, optional
        True demands a run without the GIL (raising if impossible), False keeps the
        GIL, and None decides automatically.
    event_detection, n_interior
        As in :func:`solve_ivp`.

    Returns
    -------
    IntegrateResult
        An :class:`~fast_numerical_integration.results.IntegrateSuccess` or an
        :class:`~fast_numerical_integration.results.IntegrateFailure`, with ``t``
        (final time), ``y`` (final state, shape (n,)), ``nfev``, ``n_accepted``,
        ``n_rejected``, ``events`` (as in solve_ivp, over the recorded events),
        ``n_event_records`` (all located events, which may exceed ``max_records``),
        ``resets`` (empty here) and ``gil_released``.
    """
    return _integrate(fun, t_span, y0, method, rtol, atol, first_step, max_step, events, args,
                      max_records, release_gil, None, None, event_detection, n_interior)


def integrate_hybrid(fun, t_span, y0, events, reset, method="RK45", *, rtol=1e-3, atol=1e-6,
                     first_step=None, max_step=np.inf, args=None, max_resets=10000,
                     min_dwell=0.0, reselect_step=False, max_records=1024,
                     release_gil=None, event_detection="endpoints", n_interior=4,
                     step_to_event=False):
    """Integrate a hybrid system to the end of ``t_span`` via ``fni_integrate_hybrid``.

    The endpoint counterpart of :func:`solve_hybrid` (guards, reset maps and
    limits as documented there), as :func:`integrate` is of
    :func:`solve_ivp`: same steps, same events and resets, no trajectory. It
    runs without the GIL when the system, every event and the reset map are
    native.

    With ``step_to_event``, the state at a terminal event comes from integrating
    again from the start of the step that crossed it to the event exactly, not
    from the step's interpolant. That costs a few steps per event, and keeps the
    integration's order where the rates are continuous but not smooth at the
    guard's zero (an interpolant across such a kink is off by the step's error
    from past it, whatever the tolerance).

    Parameters
    ----------
    fun, t_span, y0, events, reset, method, args, max_resets, min_dwell, reselect_step
        As in :func:`solve_hybrid`.
    rtol, atol, first_step, max_step, max_records, release_gil, event_detection, n_interior
        As in :func:`integrate`.
    step_to_event : bool
        Reach each terminal event by stepping to it, as described above.

    Returns
    -------
    IntegrateResult
        As :func:`integrate`, with the resets in ``resets``: ``count`` of them in
        all, and the times and states of those among the recorded events.
    """
    return _integrate(fun, t_span, y0, method, rtol, atol, first_step, max_step, events, args,
                      max_records, release_gil, reset,
                      _hybrid_options(max_resets, min_dwell, reselect_step), event_detection,
                      n_interior, None, step_to_event)


def integrate_tangent(fun, t_span, y0, jac, x0=None, method="DOP853", *, rtol=1e-3,
                      atol=1e-6, tangent_rtol=1e-8, tangent_atol=1e-10, max_depth=4,
                      tangent_order=4, sparsity=None, events=None, reset=None,
                      tangent_reset=None,
                      first_step=None, max_step=np.inf, args=None, max_resets=10000,
                      min_dwell=0.0, reselect_step=False, max_records=1024,
                      release_gil=None, event_detection="endpoints", n_interior=4,
                      step_to_event=False):
    """Integrate ``y`` to the end of ``t_span`` with a decoupled tangent ``X``.

    ``y`` follows :func:`integrate_hybrid` (with ``events`` and ``reset``) or
    :func:`integrate` exactly: the same steps, events and resets. Alongside it, the
    *decoupled tangent propagator* advances ``X' = J(t, y(t)) X`` from ``X0`` (default
    the identity, so that ``X`` is the state transition matrix). After each accepted
    step of ``y``, or the part of one before a reset, ``X`` is advanced over it by
    the classical fourth-order Runge-Kutta scheme. ``J`` is evaluated at the step's
    ends and middle, with ``y`` there from the step's dense output, and the step's
    end value is reused at the next step's start: two Jacobian evaluations per step.
    An embedded third-order solution estimates the error of ``X``. Where it exceeds
    ``(tangent_rtol, tangent_atol)``, the step is split for ``X`` only, into up to
    ``2**max_depth`` pieces. ``y`` is unaffected by ``X``. With ``tangent_order=6``,
    Butcher's 7-stage sixth-order method replaces RK4: ``J`` at 0, 1/3, 1/2, 2/3 and 1
    of a piece (four new evaluations), with RK4 from the same Jacobians as the error
    estimate. The estimate is the lower-order solution's, so it is pessimistic.

    ``X`` approximates the solution of the variational equation, not the derivative
    of the numerical flow of ``y``. It is not part of ``y``'s error control, and it
    costs no stages of ``y``'s method.

    Parameters
    ----------
    fun, t_span, y0, method, events, reset, args, step_to_event
        As in :func:`integrate_hybrid`.
    jac : callable or Jacobian
        ``jac(t, y, *args)`` returning ``df/dy`` (``n x n``), or a native
        :class:`Jacobian`.
    x0 : array_like, shape (n, m), optional
        The tangent at ``t0`` (default: the identity).
    tangent_rtol, tangent_atol : float
        Tolerances on the estimated error of ``X`` over one piece.
    max_depth : int
        Split a step for ``X`` into at most ``2**max_depth`` pieces.
    tangent_order : {4, 6}
        Order of the scheme that advances ``X``.
    sparsity : array_like of bool, shape (n, n), optional
        The pattern of ``J``. A native :class:`Jacobian` then writes only the pattern's
        values, in row-major (CSR) order, and the products cost one term per nonzero.
    tangent_reset : callable or TangentReset, optional
        ``tangent_reset(event, t, y_before, y_after, X, *args)`` returning the tangent
        after a reset (``n x m``); without it ``X`` is continuous across resets.
    rtol, atol, first_step, max_step, max_records, release_gil, event_detection, n_interior
        As in :func:`integrate`; the tolerances are those of ``y``.
    max_resets, min_dwell, reselect_step
        As in :func:`solve_hybrid`.

    Returns
    -------
    TangentResult
        A :class:`~fast_numerical_integration.results.TangentSuccess`, which is
        :func:`integrate_hybrid`'s success (or :func:`integrate`'s without a reset)
        plus ``X`` (at ``t``), ``n_jac`` (Jacobian evaluations) and
        ``n_tangent_pieces`` (RK4 pieces for ``X``); or an
        :class:`~fast_numerical_integration.results.IntegrateFailure`.
    """
    hybrid = (_hybrid_options(max_resets, min_dwell, reselect_step)
              if reset is not None else None)
    return _integrate(fun, t_span, y0, method, rtol, atol, first_step, max_step, events, args,
                      max_records, release_gil, reset, hybrid, event_detection, n_interior,
                      {"jac": jac, "X0": x0, "sparsity": sparsity, "reset": tangent_reset,
                       "rtol": tangent_rtol, "atol": tangent_atol, "max_depth": max_depth,
                       "order": tangent_order}, step_to_event)


cdef object _integrate(fun, t_span, y0, method, rtol, atol, first_step, max_step, events,
                       args, max_records, release_gil, reset, hybrid, event_detection,
                       n_interior, tangent=None, step_to_event=False):
    cdef fni_options opt
    cdef fni_hybrid_options hopt
    cdef fni_reset_fn reset_fn = NULL
    cdef void* reset_ctx = NULL
    cdef ResetMap reset_map = None
    cdef double[::1] rec_y_after
    cdef int[::1] rec_reset
    cdef Py_ssize_t n_resets = 0
    cdef fni_stats stats
    cdef void* ctx
    cdef fni_rhs_fn fn
    cdef double[::1] y0_view, y_out, rtol_view, atol_view, rec_t, rec_y_flat
    cdef Py_ssize_t[::1] rec_e
    cdef Py_ssize_t n, cap
    cdef int m, rc
    cdef double t0, t1
    cdef bint nogil_ok
    cdef _EventArray ev_array
    cdef fni_tangent tg
    cdef fni_tangent* tgp = NULL
    cdef Jacobian jac_obj = None
    cdef TangentReset treset_obj = None
    cdef double[::1] X_view
    cdef Py_ssize_t[::1] row_ptr_view, col_idx_view

    m = METHOD_IDS[_resolve_method(method)]
    t0, t1 = map(float, t_span)
    args = _normalize_args(args)
    system = _as_system(fun, args, False)

    y0_arr = np.array(y0, dtype=np.float64, copy=True).reshape(-1)
    if not np.isfinite(y0_arr).all():
        raise ValueError("All components of the initial state `y0` must be finite.")
    n = y0_arr.shape[0]
    (<OdeSystem> system).check_size(n)
    if not max_step > 0:
        raise ValueError("`max_step` must be positive.")
    if first_step is not None and not (0 < first_step <= abs(t1 - t0)):
        raise ValueError("`first_step` must be positive and within bounds.")
    rtol_arr = np.maximum(np.asarray(rtol, dtype=np.float64), 100 * EPS)
    atol_arr = np.asarray(atol, dtype=np.float64)
    for name, arr in (("rtol", rtol_arr), ("atol", atol_arr)):
        if arr.ndim > 0 and arr.shape != (n,):
            raise ValueError(f"`{name}` has wrong shape.")
    if np.any(atol_arr < 0):
        raise ValueError("`atol` must be positive.")

    rtol_view = np.array(np.broadcast_to(rtol_arr, (max(n, 1),)), dtype=np.float64)
    atol_view = np.array(np.broadcast_to(atol_arr, (max(n, 1),)), dtype=np.float64)
    y0_view = y0_arr if n > 0 else np.zeros(1)
    y_out = np.zeros(max(n, 1))
    fni_options_init(&opt)
    opt.rtol_vec = &rtol_view[0]
    opt.atol_vec = &atol_view[0]
    opt.first_step = -1.0 if first_step is None else float(first_step)
    opt.max_step = max_step
    opt.event_detection, opt.n_interior = _event_detection(event_detection, n_interior)
    opt.step_to_event = bool(step_to_event)

    event_list, max_events, _ = _prepare_events(events, args)
    ev_array = _EventArray(event_list, max_events, n)
    cap = max(int(max_records), 0) if ev_array.n > 0 else 0
    rec_e = np.zeros(max(cap, 1), dtype=np.intp)
    rec_t = np.zeros(max(cap, 1))
    rec_y_flat = np.zeros(max(cap * n, 1))
    rec_y_after = np.zeros(max(cap * n, 1))
    rec_reset = np.zeros(max(cap, 1), dtype=np.intc)

    fn = _rhs_of(<OdeSystem> system, &ctx)
    nogil_ok = (<OdeSystem> system).c_fn != NULL and ev_array.all_native
    if hybrid is not None:
        hopt.max_resets = hybrid.max_resets
        hopt.min_dwell = hybrid.min_dwell
        hopt.reselect_step = hybrid.reselect_step
        reset_map = _as_reset(reset, args, n)
        if reset_map is not None:
            reset_fn = _reset_of(reset_map, &reset_ctx)
            nogil_ok = nogil_ok and reset_map.c_fn != NULL
    else:
        hopt.max_resets = -1
        hopt.min_dwell = 0.0
        hopt.reselect_step = False
    if tangent is not None:
        fni_tangent_init(&tg)
        X0 = tangent["X0"]
        X_arr = (np.eye(n) if X0 is None else np.array(X0, dtype=np.float64, copy=True))
        if X_arr.ndim != 2 or X_arr.shape[0] != n:
            raise ValueError(f"`X0` must have shape (n, m) with n = {n}")
        tm = X_arr.shape[1]
        X_arr = np.ascontiguousarray(X_arr)
        X_view = X_arr.reshape(-1) if n * tm > 0 else np.zeros(1)
        pattern = tangent["sparsity"]
        rows_cols = None
        if pattern is not None:
            pat = np.asarray(pattern, dtype=bool)
            if pat.shape != (n, n):
                raise ValueError(f"`sparsity` must have shape {(n, n)}")
            rows, cols = np.nonzero(pat)          # row-major order: CSR order
            rows_cols = (rows, cols)
            row_ptr_view = np.concatenate([[0], np.cumsum(pat.sum(axis=1))]).astype(np.intp)
            col_idx_view = cols.astype(np.intp) if cols.size else np.zeros(1, dtype=np.intp)
            tg.row_ptr = &row_ptr_view[0]
            tg.col_idx = &col_idx_view[0]
        jac = tangent["jac"]
        jac_obj = jac if isinstance(jac, Jacobian) else PythonJacobian(
            jac, () if args is None else args, rows_cols)
        if jac_obj.c_fn != NULL:
            tg.jac = jac_obj.c_fn
            tg.ctx = jac_obj.c_ctx
        else:
            tg.jac = <fni_jacobian_fn> _jacobian_trampoline
            tg.ctx = <void*> jac_obj
        nogil_ok = nogil_ok and jac_obj.c_fn != NULL
        tr = tangent["reset"]
        if tr is not None:
            treset_obj = tr if isinstance(tr, TangentReset) else PythonTangentReset(
                tr, () if args is None else args)
            if treset_obj.c_fn != NULL:
                tg.reset = treset_obj.c_fn
                tg.reset_ctx = treset_obj.c_ctx
            else:
                tg.reset = <fni_tangent_reset_fn> _tangent_reset_trampoline
                tg.reset_ctx = <void*> treset_obj
            nogil_ok = nogil_ok and treset_obj.c_fn != NULL
        tg.m = tm
        tg.X = &X_view[0]
        tg.rtol = float(tangent["rtol"])
        tg.atol = float(tangent["atol"])
        tg.max_depth = int(tangent["max_depth"])
        tg.order = int(tangent["order"])
        if tg.order not in (4, 6):
            raise ValueError("`tangent_order` must be 4 or 6")
        tgp = &tg
    if release_gil is None:
        release_gil = nogil_ok
    elif release_gil and not nogil_ok:
        raise TypeError("release_gil=True needs a native c_fn on the system, every event, "
                        "the reset map and the tangent's callbacks")

    if release_gil:
        with nogil:
            rc = fni_integrate_hybrid_tangent(m, fn, ctx, n, t0, &y0_view[0], t1, &opt,
                                              ev_array.ev, ev_array.n, reset_fn, reset_ctx,
                                              &hopt, &y_out[0], &rec_e[0], &rec_t[0],
                                              &rec_y_flat[0], &rec_y_after[0],
                                              <bint*> &rec_reset[0], cap, &stats, &n_resets,
                                              tgp)
    else:
        rc = fni_integrate_hybrid_tangent(m, fn, ctx, n, t0, &y0_view[0], t1, &opt,
                                          ev_array.ev, ev_array.n, reset_fn, reset_ctx, &hopt,
                                          &y_out[0], &rec_e[0], &rec_t[0], &rec_y_flat[0],
                                          &rec_y_after[0], <bint*> &rec_reset[0], cap, &stats,
                                          &n_resets, tgp)
    _check(rc)

    k_rec = min(stats.n_records, cap)
    if ev_array.n > 0:
        e_arr = np.asarray(rec_e)[:k_rec]
        t_arr = np.asarray(rec_t)[:k_rec]
        y_arr = np.asarray(rec_y_flat)[:k_rec * n].reshape(k_rec, n)
        event_logs = tuple(
            EventLog(t=t_arr[e_arr == e].copy(),
                     y=y_arr[e_arr == e].copy() if np.any(e_arr == e) else np.asarray([]))
            for e in range(ev_array.n))
    else:
        event_logs = ()
    if hybrid is not None:
        is_reset = np.asarray(rec_reset)[:k_rec].astype(bool)
        resets = Resets(
            t=np.asarray(rec_t)[:k_rec][is_reset].copy(),
            events=np.asarray(rec_e)[:k_rec][is_reset].copy(),
            y_before=np.asarray(rec_y_flat)[:k_rec * n].reshape(k_rec, n)[is_reset].copy(),
            y_after=np.asarray(rec_y_after)[:k_rec * n].reshape(k_rec, n)[is_reset].copy(),
            count=n_resets)
    else:
        resets = Resets.none(n)

    status = stats.status
    t_final = stats.t_final
    y_final = np.asarray(y_out)[:n].copy()
    if status < 0:
        return IntegrateFailure(reason=FailureReason(status), t=t_final, y=y_final,
                                events=event_logs, resets=resets, nfev=stats.nfev,
                                n_accepted=stats.n_accepted, n_rejected=stats.n_rejected,
                                n_event_records=stats.n_records,
                                gil_released=bool(release_gil))
    if tgp != NULL:
        return TangentSuccess(t=t_final, y=y_final, stop=Stop(status), events=event_logs,
                              resets=resets, nfev=stats.nfev, n_accepted=stats.n_accepted,
                              n_rejected=stats.n_rejected, n_event_records=stats.n_records,
                              gil_released=bool(release_gil), X=X_arr, n_jac=tg.n_jac,
                              n_tangent_pieces=tg.n_pieces)
    return IntegrateSuccess(t=t_final, y=y_final, stop=Stop(status), events=event_logs,
                            resets=resets, nfev=stats.nfev, n_accepted=stats.n_accepted,
                            n_rejected=stats.n_rejected, n_event_records=stats.n_records,
                            gil_released=bool(release_gil))


# --- type aliases (described in integrators.pyi) --------------------------------------
# Module attributes so annotations can import them at run time, not only in stubs.

IntArray = npt.NDArray[np.intp]
Args = Sequence[object]
RhsFunction = Callable[..., npt.ArrayLike]
EventCallable = Callable[..., float]
Event = EventFunction | EventCallable
Events = Event | Sequence[Event]
ResetCallable = Callable[..., npt.ArrayLike | None]
MethodName = Literal["RK23", "RK45", "DOP853"]
Method = MethodName | Callable[..., RungeKutta]
EventDetection = Literal["endpoints", "interior"]
Tolerance = float | npt.ArrayLike
ResultValue = float | int | bool | str | FloatArray | IntArray | list[FloatArray] | OdeSolution | None
