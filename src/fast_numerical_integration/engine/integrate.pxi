# Whole integrations without the GIL (``fni_integrate*``).
# Included by integrators.pyx, which compiles the whole engine as one module.

cdef int _step_between(fni_solver* s, double ta, const double* ya, double tb,
                       fni_tangent* tangent, _tangent_work* tw) noexcept nogil:
    """Restart ``s`` at ``(ta, ya)`` and step to ``tb`` exactly (adaptively), advancing
    the tangent, if any, over the steps. Leaves the solver at ``tb`` (bound ``tb``,
    status FNI_FINISHED), or FNI_FAILED."""
    cdef int rc
    s.t_bound = ta if s.direction * (tb - ta) < 0 else tb
    rc = fni_solver_restart(s, ta, ya, False)
    if rc != FNI_OK:
        return rc
    s.t_bound = tb
    if ta == tb:
        s.status = FNI_FINISHED
        return FNI_OK
    while s.status == FNI_RUNNING:
        rc = fni_solver_step(s)
        if rc != FNI_OK:
            return rc
        if s.status == FNI_FAILED:
            return FNI_OK
        if tangent != NULL:
            rc = fni_solver_ensure_dense(s)
            if rc == FNI_OK:
                rc = _tangent_advance(s, tangent, tw, s.t)
            if rc != FNI_OK:
                return rc
    return FNI_OK


cdef int _root_along_flow(const fni_solver* s, const fni_event* ev, double* d,
                          bint* found, double* buf) noexcept nogil:
    """``d`` with the guard zero at ``(s.t + d, s.y + d s.f)``, by secant steps from
    ``d = 0`` (``found`` False if the flow does not move the guard). Equal values
    once the secant has moved are the guard's resolution: its root to that."""
    cdef double g0, g1, d0 = 0.0, d1, d2
    cdef Py_ssize_t i, k
    found[0] = False
    d[0] = 0.0
    if ev.fn(s.t, s.y, s.n, ev.ctx, &g0) != 0:
        return FNI_ERR_CALLBACK
    if g0 == 0.0:
        found[0] = True
        return FNI_OK
    d1 = 1e-6 * (fabs(s.t) + s.h_abs + 1e-300) * s.direction
    for k in range(10):
        for i in range(s.n):
            buf[i] = s.y[i] + d1 * s.f[i]
        if ev.fn(s.t + d1, buf, s.n, ev.ctx, &g1) != 0:
            return FNI_ERR_CALLBACK
        if g1 == 0.0:
            break
        if g1 == g0:
            if k == 0:
                return FNI_OK
            break
        d2 = d1 - g1 * (d1 - d0) / (g1 - g0)
        d0, g0, d1 = d1, g1, d2
        if fabs(d1 - d0) <= 4 * EPS * (fabs(s.t) + fabs(d1)):
            break
    d[0] = d1
    found[0] = True
    return FNI_OK


cdef int _reach_event(fni_solver* s, const fni_event* ev, double* t_event, double* y_event,
                      double* buf, double* y0, fni_tangent* tangent,
                      _tangent_work* tw) noexcept nogil:
    """The state just past terminal event ``ev``, located at ``t_event`` inside the
    last step, reached by stepping to it rather than on the step's interpolant.

    Where the rates are continuous but not smooth at the guard's zero (a kink in a
    table, a shadow's edge), the interpolant of a step across it carries the step's
    error from past the kink, which no tolerance removes. So the step is taken
    again from its start, to just before the guard's zero, so that every stage,
    and the tangent, if any, sees only the rates before it: first to the
    interpolant's root, then, while the steps end on the far side, to the zero
    along the flow there (secant steps) less a thousand ulps of the time scale
    (a step ending on the zero, as the guard rounds, counts as the near side).
    From the near side the state crosses along the flow to as far past the zero
    (further, eightfold at a time, while the guard's rounding hides its sign), so
    that a restart takes the rates, and their Jacobian, from the side the flow
    enters, and the crossing is not found again. If no near-side point is found
    the state is the one stepped to.

    Leaves ``s.status`` FNI_FAILED if a step fails; otherwise the solver stands at
    the returned ``t_event``, running towards its original bound. ``buf`` and
    ``y0`` are scratch of length n.
    """
    cdef double t_bound = s.t_bound
    cdef double t0 = s.t_old, target = t_event[0], g0, gs, gpost, d, root, past
    cdef bint found, near = False
    cdef Py_ssize_t i, k
    cdef int rc = FNI_OK
    if not s.has_t_old:
        memcpy(y_event, s.y, s.n * sizeof(double))
        return FNI_OK
    memcpy(y0, s.y_old, s.n * sizeof(double))
    if ev.fn(t0, y0, s.n, ev.ctx, &g0) != 0:
        return FNI_ERR_CALLBACK
    for k in range(6):
        rc = _step_between(s, t0, y0, target, NULL, NULL)
        if rc != FNI_OK or s.status == FNI_FAILED:
            break
        if ev.fn(s.t, s.y, s.n, ev.ctx, &gs) != 0:
            rc = FNI_ERR_CALLBACK
            break
        near = g0 != 0.0 and (gs == 0.0 or (gs > 0) == (g0 > 0))      # on the zero: cross from it
        if near:
            break
        rc = _root_along_flow(s, ev, &d, &found, buf)
        if rc != FNI_OK or not found:
            break
        target = s.t + d - _time_scale_ulps(s, s.t)
        if s.direction * (target - t0) <= 0:
            break
    if rc == FNI_OK and s.status != FNI_FAILED and tangent != NULL:
        rc = _step_between(s, t0, y0, s.t, tangent, tw)
    if rc != FNI_OK or s.status == FNI_FAILED:
        s.t_bound = t_bound
        return rc
    t_event[0] = s.t
    memcpy(y_event, s.y, s.n * sizeof(double))
    if near:
        rc = _root_along_flow(s, ev, &d, &found, buf)
        if rc != FNI_OK:
            s.t_bound = t_bound
            return rc
        if found:
            past = _time_scale_ulps(s, s.t)
            root = s.t + d
            for k in range(6):
                for i in range(s.n):
                    buf[i] = s.y[i] + (root + past - s.t) * s.f[i]
                if ev.fn(root + past, buf, s.n, ev.ctx, &gpost) != 0:
                    s.t_bound = t_bound
                    return FNI_ERR_CALLBACK
                if gpost != 0.0 and (gpost > 0) != (g0 > 0):
                    t_event[0] = root + past
                    memcpy(y_event, buf, s.n * sizeof(double))
                    break
                past *= 8
    if tangent != NULL:
        tw.t_tan = t_event[0]
        tw.have_ja = False
    s.t_bound = t_bound
    s.status = FNI_RUNNING
    return FNI_OK


cdef int fni_integrate_hybrid(int method, fni_rhs_fn fun, void* ctx, Py_ssize_t n,
                              double t0, const double* y0, double t1, const fni_options* opt,
                              const fni_event* events, Py_ssize_t n_events,
                              fni_reset_fn reset, void* reset_ctx,
                              const fni_hybrid_options* hopt,
                              double* y_out, Py_ssize_t* record_event, double* record_t,
                              double* record_y, double* record_y_after, bint* record_reset,
                              Py_ssize_t max_records,
                              fni_stats* stats, Py_ssize_t* n_resets) noexcept nogil:
    """:func:`fni_integrate_hybrid_tangent` without a tangent."""
    return fni_integrate_hybrid_tangent(method, fun, ctx, n, t0, y0, t1, opt, events,
                                        n_events, reset, reset_ctx, hopt, y_out, record_event,
                                        record_t, record_y, record_y_after, record_reset,
                                        max_records, stats, n_resets, NULL)


cdef int fni_integrate_hybrid_tangent(int method, fni_rhs_fn fun, void* ctx, Py_ssize_t n,
                                      double t0, const double* y0, double t1,
                                      const fni_options* opt,
                                      const fni_event* events, Py_ssize_t n_events,
                                      fni_reset_fn reset, void* reset_ctx,
                                      const fni_hybrid_options* hopt,
                                      double* y_out, Py_ssize_t* record_event,
                                      double* record_t, double* record_y,
                                      double* record_y_after, bint* record_reset,
                                      Py_ssize_t max_records,
                                      fni_stats* stats, Py_ssize_t* n_resets,
                                      fni_tangent* tangent) noexcept nogil:
    """Integrate a hybrid system from (t0, y0) to t1 without the GIL.

    With ``tangent`` (may be NULL), its ``X`` is carried along by the decoupled tangent
    propagator (see ``fni_tangent``): advanced over each accepted step, to an event
    before a reset, and mapped across each reset by ``tangent.reset``. On return it
    holds X at ``stats.t_final``.

    As :func:`fni_integrate`, except that a terminal event is a *guard*: when
    it fires, ``reset`` maps the state in place and integration continues from
    the event (see ``fni_reset_fn``), in one call and with the step size
    carried across. Non-terminal events are only recorded. ``hopt`` bounds the
    number of resets (FNI_STATUS_RESET_LIMIT) and their spacing
    (FNI_STATUS_ZENO). ``reset`` may be NULL, which makes every terminal event
    stop the integration as in :func:`fni_integrate`.

    Every located event is recorded, up to ``max_records``: ``record_y`` holds
    the state just before it and ``record_y_after`` (if not NULL) the state
    just after, which differs only for resets; ``record_reset`` (if not NULL)
    flags the records where the reset map was applied. ``n_resets`` (if not NULL)
    receives the number of resets applied. The final state at an ended
    integration is the state after the last reset map call.
    """
    cdef fni_solver s
    cdef fni_hybrid_state h
    cdef fni_event_scan scan
    cdef Py_ssize_t e, e_found = -1, last = -1
    cdef bint terminate
    cdef double* work = NULL
    cdef double* g
    cdef double* g_new
    cdef double* counts
    cdef double* y_event
    cdef double* tmp
    cdef int rc, hstatus
    cdef double t_event = NAN
    cdef _tangent_work tw
    cdef bint applied
    cdef const fni_tableau* tab = fni_get_tableau(method)
    cdef Py_ssize_t size_s, size_sc, size_h, size_w, size_t = 0
    cdef double* block = NULL

    stats.status = FNI_STATUS_FAILED
    stats.t_final = t0
    stats.nfev = 0
    stats.n_accepted = 0
    stats.n_rejected = 0
    stats.n_records = 0
    if n_resets != NULL:
        n_resets[0] = 0
    if tab == NULL or n < 0:
        return FNI_ERR_ARG
    if tangent != NULL:
        tangent.n_jac = 0
        tangent.n_pieces = 0
        size_t = _tangent_mem_size(tangent, n)
        if size_t < 0:
            return FNI_ERR_ARG
    # One allocation for the call: the solver, the guard bookkeeping, the event scan,
    # the event values and the tangent's work.
    size_s = _solver_mem_size(tab, n)
    size_h = _hybrid_mem_size(n_events)
    size_sc = _scan_mem_size(n_events, n)
    size_w = 3 * n_events + 3 * (n if n > 0 else 1) + 1
    block = <double*> malloc((size_s + size_h + size_sc + size_w + size_t) * sizeof(double))
    if block == NULL:
        return FNI_ERR_ALLOC
    s.mem = NULL                 # the block's, freed below
    scan.mem = NULL
    rc = _solver_init_on(&s, tab, fun, ctx, n, t0, y0, t1, opt, block)
    if rc != FNI_OK:
        free(block)
        return rc
    _hybrid_init_on(&h, n_events, block + size_s)
    _scan_init_on(&scan, n_events, n, block + size_s + size_h)
    work = block + size_s + size_h + size_sc
    if tangent != NULL:
        _tangent_work_init(&tw, tangent, n, t0, work + size_w)
    g = work
    g_new = g + n_events
    counts = g_new + n_events
    y_event = counts + n_events
    for e in range(n_events):
        counts[e] = 0.0
    rc = fni_events_eval(events, n_events, t0, s.y, n, g)

    while rc == FNI_OK:
        rc = fni_solver_step(&s)
        if rc != FNI_OK:
            break
        if s.status == FNI_FAILED:
            stats.status = FNI_STATUS_FAILED
            stats.t_final = s.t
            memcpy(y_out, s.y, n * sizeof(double))
            break

        terminate = False
        if n_events > 0:
            rc = fni_events_begin(&s, events, n_events, g, g_new, &h, &scan)
            while rc == FNI_OK:
                rc = fni_events_next(&s, events, n_events, counts, &h, &scan, &e_found,
                                     &t_event, &terminate)
                if rc != FNI_OK or e_found < 0:
                    break
                if stats.n_records < max_records:
                    record_event[stats.n_records] = e_found
                    record_t[stats.n_records] = t_event
                    if record_y != NULL:
                        fni_solver_dense_eval(&s, t_event, record_y + stats.n_records * n)
                    if record_y_after != NULL:
                        fni_solver_dense_eval(&s, t_event,
                                              record_y_after + stats.n_records * n)
                    if record_reset != NULL:
                        record_reset[stats.n_records] = False
                    last = stats.n_records
                stats.n_records += 1
                if terminate:
                    break
            if rc != FNI_OK:
                break

        if terminate:
            if opt.step_to_event:
                rc = _reach_event(&s, &events[e_found], &t_event, y_event, y_event + n,
                                  y_event + 2 * n, tangent, &tw)
                if rc != FNI_OK:
                    break
                if s.status == FNI_FAILED:
                    stats.status = FNI_STATUS_FAILED
                    stats.t_final = s.t
                    memcpy(y_out, s.y, n * sizeof(double))
                    break
                if last >= 0 and last == stats.n_records - 1:
                    # the record holds the interpolant's root: make it the event reached
                    record_t[last] = t_event
                    if record_y != NULL:
                        memcpy(record_y + last * n, y_event, n * sizeof(double))
                    if record_y_after != NULL:
                        memcpy(record_y_after + last * n, y_event, n * sizeof(double))
                if tangent != NULL:
                    memcpy(tw.y_before, y_event, n * sizeof(double))
            else:
                fni_solver_dense_eval(&s, t_event, y_event)
                if tangent != NULL:
                    # X to the event, on the step's dense output, before the reset moves y.
                    rc = fni_solver_ensure_dense(&s)
                    if rc == FNI_OK:
                        rc = _tangent_advance(&s, tangent, &tw, t_event)
                    if rc != FNI_OK:
                        break
                    memcpy(tw.y_before, y_event, n * sizeof(double))
            rc = fni_hybrid_reset(&s, &h, hopt, events, n_events, counts, e_found,
                                  t_event, y_event, reset, reset_ctx, g, &hstatus)
            if rc != FNI_OK:
                break
            applied = reset != NULL and (hstatus == 2 or hstatus == FNI_STATUS_EVENT)
            if tangent != NULL and applied:
                tw.have_ja = False
                if tangent.reset != NULL and tangent.reset(
                        e_found, t_event, tw.y_before, y_event, tangent.X, n, tangent.m,
                        tangent.reset_ctx) != 0:
                    rc = FNI_ERR_CALLBACK
                    break
            if last == stats.n_records - 1 and reset != NULL and (
                    hstatus == 2 or hstatus == FNI_STATUS_EVENT):
                if record_y_after != NULL:
                    memcpy(record_y_after + last * n, y_event, n * sizeof(double))
                if record_reset != NULL:
                    record_reset[last] = True
            if hstatus != 2:
                stats.status = hstatus
                stats.t_final = t_event
                memcpy(y_out, y_event, n * sizeof(double))
                break
            continue

        if tangent != NULL:
            rc = fni_solver_ensure_dense(&s)
            if rc == FNI_OK:
                rc = _tangent_advance(&s, tangent, &tw, s.t)
            if rc != FNI_OK:
                break
        if n_events > 0:
            fni_hybrid_unmask(&h, n_events, g_new)
            tmp = g
            g = g_new
            g_new = tmp
        if s.status == FNI_FINISHED:
            stats.status = FNI_STATUS_FINISHED
            stats.t_final = s.t
            memcpy(y_out, s.y, n * sizeof(double))
            break

    stats.nfev = s.nfev
    stats.n_accepted = s.n_accepted
    stats.n_rejected = s.n_rejected
    if n_resets != NULL:
        n_resets[0] = h.n_resets
    free(block)
    return rc


cdef int fni_integrate(int method, fni_rhs_fn fun, void* ctx, Py_ssize_t n,
                       double t0, const double* y0, double t1, const fni_options* opt,
                       const fni_event* events, Py_ssize_t n_events,
                       double* y_out, Py_ssize_t* record_event, double* record_t,
                       double* record_y, Py_ssize_t max_records,
                       fni_stats* stats) noexcept nogil:
    """Integrate from (t0, y0) to t1 (or a terminal event) without the GIL.

    Writes the final state to ``y_out`` (the state at the terminal event, if one
    fired) and fills ``stats``. Located events are recorded into
    ``record_event`` / ``record_t`` (and ``record_y``, ``max_records x n``
    row-major, if not NULL) up to ``max_records``; ``stats.n_records`` counts
    all of them. Same steps, events and results as :func:`solve_ivp`.
    """
    cdef fni_hybrid_options hopt
    hopt.max_resets = -1
    hopt.min_dwell = 0.0
    hopt.reselect_step = False
    return fni_integrate_hybrid(method, fun, ctx, n, t0, y0, t1, opt, events, n_events,
                                NULL, NULL, &hopt, y_out, record_event, record_t, record_y,
                                NULL, NULL, max_records, stats, NULL)
