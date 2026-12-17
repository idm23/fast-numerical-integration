# Guard bookkeeping and resets of a hybrid integration (``fni_hybrid_*``).
# Included by integrators.pyx, which compiles the whole engine as one module.

# --- hybrid integration --------------------------------------------------------------

cdef int fni_hybrid_init(fni_hybrid_state* h, Py_ssize_t n_events) noexcept nogil:
    """Set up guard bookkeeping; call :func:`fni_hybrid_free` afterwards."""
    cdef double* mem = <double*> malloc(_hybrid_mem_size(n_events) * sizeof(double))
    h.masked = NULL
    h.t_probe = NULL
    h.t_fired = NULL
    h.g_pending = NULL
    if mem == NULL:
        return FNI_ERR_ALLOC
    _hybrid_init_on(h, n_events, mem)      # owned: one block, based at t_probe
    return FNI_OK


cdef inline Py_ssize_t _hybrid_mem_size(Py_ssize_t n_events) noexcept nogil:
    """Doubles the guard bookkeeping takes: three per event, then the masks."""
    cdef Py_ssize_t m = n_events if n_events > 0 else 1
    return 3 * m + (m * sizeof(bint) + sizeof(double) - 1) // sizeof(double)


cdef void _hybrid_init_on(fni_hybrid_state* h, Py_ssize_t n_events, double* mem) noexcept nogil:
    """Guard bookkeeping on ``_hybrid_mem_size`` doubles at ``mem``."""
    cdef Py_ssize_t e, m = n_events if n_events > 0 else 1
    h.n_resets = 0
    h.last_reset_t = NAN
    h.t_probe = mem
    h.t_fired = mem + m
    h.g_pending = mem + 2 * m
    h.masked = <bint*> (mem + 3 * m)
    for e in range(n_events):
        h.masked[e] = False
        h.t_probe[e] = NAN
        h.t_fired[e] = NAN
        h.g_pending[e] = NAN


cdef void fni_hybrid_free(fni_hybrid_state* h) noexcept nogil:
    if h.t_probe != NULL:
        free(h.t_probe)          # the block from fni_hybrid_init
    h.masked = NULL
    h.t_probe = NULL
    h.t_fired = NULL
    h.g_pending = NULL


cdef void fni_hybrid_unmask(fni_hybrid_state* h, Py_ssize_t n_events,
                            const double* g_new) noexcept nogil:
    """After an accepted step without a reset: re-arm each masked guard whose
    value at the end of the step is nonzero, and forget the probe times."""
    cdef Py_ssize_t e
    for e in range(n_events):
        if h.masked[e] and g_new[e] != 0:
            h.masked[e] = False
        h.t_probe[e] = NAN


cdef double _time_scale_ulps(const fni_solver* s, double t) noexcept nogil:
    """A thousand ulps of the time scale at ``t``, in the direction of integration."""
    cdef double delta = 1000 * EPS * (fabs(t) + (s.h_abs if s.h_abs < INFINITY else 0.0))
    if delta == 0:
        delta = 1000 * EPS
    return delta * s.direction


cdef int _find_coincident(fni_solver* s, fni_hybrid_state* h, const fni_event* events,
                          Py_ssize_t n_events, Py_ssize_t event, double t_event,
                          const double* y, const double* g) noexcept nogil:
    """Note in ``h.g_pending`` the guards with a root at ``t_event`` too.

    Such a guard is at zero or has changed sign since the start of the step, and it
    had not changed sign just before. Without this its crossing is lost: the values
    refreshed after the reset are already past it, or on zero, which is not a
    crossing. A guard that fired at this instant does not count.
    """
    cdef Py_ssize_t i
    cdef double delta = _time_scale_ulps(s, t_event)
    cdef double value
    cdef double* buf = NULL
    cdef int rc = FNI_OK
    for i in range(n_events):
        h.g_pending[i] = NAN
    for i in range(n_events):
        if (i == event or h.masked[i] or fabs(t_event - h.t_fired[i]) <= fabs(delta)
                or g[i] == 0):
            continue
        rc = events[i].fn(t_event, y, s.n, events[i].ctx, &value)
        if rc != 0:
            rc = FNI_ERR_CALLBACK
            break
        if value * g[i] > 0:
            continue                  # on the near side of any root: the next step finds it
        if buf == NULL:
            buf = <double*> malloc(s.n * sizeof(double))
            if buf == NULL:
                rc = FNI_ERR_ALLOC
                break
        fni_solver_dense_eval(s, t_event - delta, buf)
        rc = events[i].fn(t_event - delta, buf, s.n, events[i].ctx, &value)
        if rc != 0:
            rc = FNI_ERR_CALLBACK
            break
        if value * g[i] > 0:
            h.g_pending[i] = g[i]
    if buf != NULL:
        free(buf)
    return rc


cdef int fni_hybrid_reset(fni_solver* s, fni_hybrid_state* h, const fni_hybrid_options* hopt,
                          const fni_event* events, Py_ssize_t n_events, double* counts,
                          Py_ssize_t event, double t_event, double* y,
                          fni_reset_fn reset, void* reset_ctx, double* g,
                          int* status) noexcept nogil:
    """Handle terminal event ``event`` located at ``t_event`` with state ``y``.

    Checks the reset limits, applies the reset map to ``y`` in place, and on
    FNI_RESET_CONTINUE restarts the solver from (t_event, y) and refreshes
    the event values ``g``. ``status`` is set to FNI_STATUS_EVENT,
    FNI_STATUS_RESET_LIMIT or FNI_STATUS_ZENO when the integration ends here
    (always FNI_STATUS_EVENT if ``reset`` is NULL), and to 2 when it continues.

    Right after the reset the guard that fired sits on zero, where round-off
    decides its sign. So its value is probed a little later, at
    ``t_event + delta`` along the new flow (``y + delta * f``, with ``delta``
    a thousand ulps of the time scale), and taken as its value at the start
    of the next step. The next root search for it starts at the probe time.
    If the probe is still exactly zero (a tangential flow, or a guard that
    stays at zero), the guard is masked until a step ends with it away from
    zero. Its occurrence count restarts, so it fires on every later crossing.

    Guards with a root at the same instant each fire once, in index order. One not
    yet fired keeps its value from before the root, so the next step reports it
    at once; one that has fired is probed again at every reset of that instant, or
    round-off would let two of them re-trigger each other for ever.
    """
    cdef int rc
    cdef Py_ssize_t i
    cdef double delta, gp
    status[0] = 2          # still running
    if reset == NULL:
        status[0] = FNI_STATUS_EVENT
        return FNI_OK
    if hopt.max_resets >= 0 and h.n_resets >= hopt.max_resets:
        status[0] = FNI_STATUS_RESET_LIMIT
        return FNI_OK
    if (hopt.min_dwell > 0 and h.n_resets > 0
            and fabs(t_event - h.last_reset_t) < hopt.min_dwell):
        status[0] = FNI_STATUS_ZENO
        return FNI_OK
    rc = _find_coincident(s, h, events, n_events, event, t_event, y, g)
    if rc != FNI_OK:
        return rc
    rc = reset(event, t_event, y, s.n, reset_ctx)
    if rc < 0:
        return FNI_ERR_CALLBACK
    if rc == FNI_RESET_STOP:
        status[0] = FNI_STATUS_EVENT
        return FNI_OK
    if rc != FNI_RESET_CONTINUE:
        return FNI_ERR_CALLBACK
    h.n_resets += 1
    h.last_reset_t = t_event
    counts[event] = 0.0
    rc = fni_solver_restart(s, t_event, y, hopt.reselect_step)
    if rc != FNI_OK:
        return rc
    rc = fni_events_eval(events, n_events, t_event, s.y, s.n, g)
    if rc != FNI_OK:
        return rc
    h.t_fired[event] = t_event
    delta = _time_scale_ulps(s, t_event)
    for i in range(s.n):
        s.y_new[i] = s.y[i] + delta * s.f[i]      # y_new is scratch until the next step
    for i in range(n_events):
        h.t_probe[i] = NAN
        if h.g_pending[i] == h.g_pending[i] and h.g_pending[i] * g[i] <= 0:
            g[i] = h.g_pending[i]                 # still past it: the next step reports it
        if not fabs(t_event - h.t_fired[i]) <= fabs(delta):     # also when it never fired
            continue
        if events[i].fn(t_event + delta, s.y_new, s.n, events[i].ctx, &gp) != 0:
            return FNI_ERR_CALLBACK
        if gp != 0:
            g[i] = gp
            h.t_probe[i] = t_event + delta
            h.masked[i] = False
        else:
            h.masked[i] = True
    return FNI_OK
