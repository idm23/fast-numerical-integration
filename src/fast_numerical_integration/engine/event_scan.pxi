# Finding event roots inside a step (``fni_events_*``).
# Included by integrators.pyx, which compiles the whole engine as one module.

# --- events --------------------------------------------------------------------------

cdef int fni_events_eval(const fni_event* events, Py_ssize_t n_events, double t,
                         const double* y, Py_ssize_t n, double* g) noexcept nogil:
    cdef Py_ssize_t e
    for e in range(n_events):
        if events[e].fn(t, y, n, events[e].ctx, &g[e]) != 0:
            return FNI_ERR_CALLBACK
    return FNI_OK


cdef inline int _event_on_dense(const fni_solver* s, const fni_event* ev, double t,
                                double* buf, double* g) noexcept nogil:
    fni_solver_dense_eval(s, t, buf)
    if ev.fn(t, buf, s.n, ev.ctx, g) != 0:
        return FNI_ERR_CALLBACK
    return FNI_OK


cdef int _brentq_event(const fni_solver* s, const fni_event* ev, double xa, double xb,
                       double* buf, double* root) noexcept nogil:
    """Root of ``ev(t, sol(t))`` on [xa, xb]: scipy's C ``brentq`` with
    ``xtol = rtol = 4 * EPS``, ``maxiter = 100``."""
    cdef double xtol = 4 * EPS, rtol = 4 * EPS
    cdef double xpre = xa, xcur = xb, xblk = 0.0
    cdef double fpre, fcur, fblk = 0.0, spre = 0.0, scur = 0.0, sbis
    cdef double delta, stry, dpre, dblk
    cdef int i, rc

    rc = _event_on_dense(s, ev, xpre, buf, &fpre)
    if rc != FNI_OK:
        return rc
    rc = _event_on_dense(s, ev, xcur, buf, &fcur)
    if rc != FNI_OK:
        return rc
    if fpre * fcur > 0:
        # The scan saw a sign change between these ends, but on the dense
        # output both lie on one side: the values differ in the last bits
        # (the step's state against its interpolant there), so the root is
        # within rounding of an end. Take the end closer to zero. scipy's
        # brentq would raise here instead.
        root[0] = xpre if fabs(fpre) <= fabs(fcur) else xcur
        return FNI_OK
    if fpre == 0:
        root[0] = xpre
        return FNI_OK
    if fcur == 0:
        root[0] = xcur
        return FNI_OK

    for i in range(BRENTQ_MAXITER):
        if fpre != 0 and fcur != 0 and ((fpre < 0) != (fcur < 0)):
            xblk = xpre
            fblk = fpre
            spre = scur = xcur - xpre
        if fabs(fblk) < fabs(fcur):
            xpre = xcur
            xcur = xblk
            xblk = xpre
            fpre = fcur
            fcur = fblk
            fblk = fpre

        delta = (xtol + rtol * fabs(xcur)) / 2
        sbis = (xblk - xcur) / 2
        if fcur == 0 or fabs(sbis) < delta:
            root[0] = xcur
            return FNI_OK

        if fabs(spre) > delta and fabs(fcur) < fabs(fpre):
            if xpre == xblk:
                # interpolate
                stry = -fcur * (xcur - xpre) / (fcur - fpre)
            else:
                # extrapolate
                dpre = (fpre - fcur) / (xpre - xcur)
                dblk = (fblk - fcur) / (xblk - xcur)
                stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            if 2 * fabs(stry) < min(fabs(spre), 3 * fabs(sbis) - delta):
                # good short step
                spre = scur
                scur = stry
            else:
                # bisect
                spre = sbis
                scur = sbis
        else:
            # bisect
            spre = sbis
            scur = sbis

        xpre = xcur
        fpre = fcur
        if fabs(scur) > delta:
            xcur += scur
        else:
            xcur += delta if sbis > 0 else -delta
        rc = _event_on_dense(s, ev, xcur, buf, &fcur)
        if rc != FNI_OK:
            return rc

    root[0] = xcur
    return FNI_ERR_ROOT_CONV


# --- event scan ----------------------------------------------------------------------
#
# Events are located by a scan over each accepted step, in the direction of
# integration. The step is cut into pieces at test points: its end (and with
# FNI_EVENTS_INTERIOR, n_interior evenly spaced points inside it, evaluated on
# the interpolant), and at every root located in it. An event is found on a
# piece when its sign differs between the piece's ends (scipy's test, so a
# value of exactly zero counts as either sign). The scan reports roots one at
# a time, earliest first. Before reporting a root it checks every other event
# at that time, so a crossing hidden between two test points but before the
# root (one that a later pair of crossings would cancel at the test points) is
# found and reported first. A terminal event ends the scan, as it ends the step.
#
# With FNI_EVENTS_ENDPOINTS and no such hidden crossings, the roots are the
# ones scipy finds: the same brackets and the same Brent iterations.

cdef int REFINE_MAXITER = 64


cdef inline bint _crosses(double ga, double gb, double direction) noexcept nogil:
    cdef bint up = ga <= 0 and gb >= 0
    cdef bint down = ga >= 0 and gb <= 0
    return (up and direction > 0) or (down and direction < 0) or ((up or down)
                                                                   and direction == 0)


cdef inline bint _before(double x, double y, double direction) noexcept nogil:
    """``x`` comes strictly before ``y`` in the direction of integration."""
    return (y - x) * direction > 0


cdef void fni_options_init(fni_options* opt) noexcept nogil:
    """Fill ``opt`` with the defaults of :func:`solve_ivp` (rtol 1e-3, atol 1e-6,
    automatic first step, no step limit, endpoint event detection, terminal events
    reached on the interpolant). Call it
    before setting fields, so fields added in later versions get defaults."""
    opt.rtol = 1e-3
    opt.rtol_vec = NULL
    opt.atol = 1e-6
    opt.atol_vec = NULL
    opt.first_step = -1.0
    opt.max_step = INFINITY
    opt.event_detection = FNI_EVENTS_ENDPOINTS
    opt.n_interior = 4
    opt.step_to_event = False


cdef int fni_event_scan_init(fni_event_scan* sc, Py_ssize_t n_events,
                             Py_ssize_t n) noexcept nogil:
    """Allocate the scan scratch; call :func:`fni_event_scan_free` afterwards."""
    sc.mem = <double*> malloc(_scan_mem_size(n_events, n) * sizeof(double))
    if sc.mem == NULL:
        return FNI_ERR_ALLOC
    _scan_init_on(sc, n_events, n, sc.mem)
    return FNI_OK


cdef inline Py_ssize_t _scan_mem_size(Py_ssize_t n_events, Py_ssize_t n) noexcept nogil:
    cdef Py_ssize_t m = n_events if n_events > 0 else 1
    return 7 * m + (n if n > 0 else 1)


cdef void _scan_init_on(fni_event_scan* sc, Py_ssize_t n_events, Py_ssize_t n,
                        double* mem) noexcept nogil:
    """The scan scratch on ``_scan_mem_size`` doubles at ``mem`` (``sc.mem`` is left
    as the caller set it)."""
    cdef Py_ssize_t m = n_events if n_events > 0 else 1
    sc.n_events = n_events
    sc.ga = mem
    sc.ta = sc.ga + m
    sc.gb = sc.ta + m
    sc.gr = sc.gb + m
    sc.root = sc.gr + m
    sc.rt = sc.root + m
    sc.rv = sc.rt + m
    sc.buf = sc.rv + m
    sc.g_end = NULL
    sc.i_point = 0
    sc.n_points = 0


cdef void fni_event_scan_free(fni_event_scan* sc) noexcept nogil:
    if sc.mem != NULL:
        free(sc.mem)
    sc.mem = NULL


cdef int _scan_bracket(fni_solver* s, const fni_event* events, Py_ssize_t e,
                       fni_event_scan* sc) noexcept nogil:
    """Locate event ``e`` on [ta, b] if its sign changes there."""
    cdef int rc
    if not (_before(sc.ta[e], sc.b, s.direction)
            and _crosses(sc.ga[e], sc.gb[e], events[e].direction)):
        return FNI_OK
    rc = fni_solver_ensure_dense(s)
    if rc != FNI_OK:
        return rc
    rc = _brentq_event(s, &events[e], sc.ta[e], sc.b, sc.buf, &sc.root[e])
    if rc != FNI_OK:
        return rc
    sc.rt[e] = sc.b
    sc.rv[e] = sc.gb[e]
    return FNI_OK


cdef int _scan_step_off_zero(fni_solver* s, const fni_event* ev, Py_ssize_t e,
                             fni_event_scan* sc) noexcept nogil:
    """Move event ``e``'s search start from a zero at ta (inside the step) to
    just after it: a thousand ulps of the time scale, as the post-reset probe.
    If it is still zero there, the event is not searched again in this step."""
    cdef double delta = 1000 * EPS * (fabs(sc.ta[e]) + fabs(s.t - s.t_old)) * s.direction
    cdef double tp = sc.ta[e] + delta
    if _before(tp, s.t, s.direction):
        fni_solver_dense_eval(s, tp, sc.buf)
        if ev.fn(tp, sc.buf, s.n, ev.ctx, &sc.ga[e]) != 0:
            return FNI_ERR_CALLBACK
        sc.ta[e] = tp
        if sc.ga[e] != 0:
            return FNI_OK
    sc.ga[e] = sc.g_end[e]
    sc.ta[e] = s.t
    return FNI_OK


cdef int _scan_load(fni_solver* s, const fni_event* events, Py_ssize_t n_events,
                    const fni_hybrid_state* h, fni_event_scan* sc) noexcept nogil:
    """Move to the next test point and locate the events that change sign
    between the scan position and it."""
    cdef Py_ssize_t e
    cdef int rc
    sc.i_point += 1
    if sc.i_point == sc.n_points:
        sc.b = s.t
        memcpy(sc.gb, sc.g_end, n_events * sizeof(double))
    else:
        rc = fni_solver_ensure_dense(s)
        if rc != FNI_OK:
            return rc
        sc.b = s.t_old + (s.t - s.t_old) * (<double> sc.i_point / <double> sc.n_points)
        fni_solver_dense_eval(s, sc.b, sc.buf)
        rc = fni_events_eval(events, n_events, sc.b, sc.buf, s.n, sc.gb)
        if rc != FNI_OK:
            return rc
    for e in range(n_events):
        if (h != NULL and h.masked[e]) or sc.root[e] == sc.root[e]:
            continue
        rc = _scan_bracket(s, events, e, sc)
        if rc != FNI_OK:
            return rc
    return FNI_OK


cdef int fni_events_begin(fni_solver* s, const fni_event* events, Py_ssize_t n_events,
                          const double* g, double* g_new, const fni_hybrid_state* h,
                          fni_event_scan* sc) noexcept nogil:
    """Start the event scan of the step just taken; report its events with
    :func:`fni_events_next`.

    ``g`` holds the event values at the start of the step and ``g_new``
    receives the values at its end (the caller then copies them into ``g``).
    ``h`` is a hybrid integration's guard state (may be NULL): masked events
    are ignored, and the search for an event probed after its reset starts at
    the probe time. ``sc`` comes from :func:`fni_event_scan_init`.
    """
    cdef Py_ssize_t e
    cdef double tp, t_old = s.t_old, t = s.t
    cdef int rc
    rc = fni_events_eval(events, n_events, t, s.y, s.n, g_new)
    if rc != FNI_OK:
        return rc
    sc.g_end = g_new
    sc.a = t_old
    for e in range(n_events):
        sc.ga[e] = g[e]
        sc.ta[e] = t_old
        sc.root[e] = NAN
        if h != NULL:
            tp = h.t_probe[e]
            if (tp > t_old and tp < t) or (tp < t_old and tp > t):
                sc.ta[e] = tp
    sc.n_points = (s.n_interior + 1 if s.event_detection == FNI_EVENTS_INTERIOR
                   and n_events > 0 else 1)
    sc.i_point = 0
    return _scan_load(s, events, n_events, h, sc)


cdef int fni_events_next(fni_solver* s, const fni_event* events, Py_ssize_t n_events,
                         double* counts, const fni_hybrid_state* h, fni_event_scan* sc,
                         Py_ssize_t* event, double* root, bint* terminal) noexcept nogil:
    """Report the next event of the step: its index in ``event`` (-1 when the
    step has no more) and its time in ``root``.

    ``counts`` holds the occurrences per event and is updated here.
    ``terminal`` is set when this occurrence reaches the event's
    ``max_events``; the step then ends at ``root`` and the scan must not be
    continued. Events at the same time are reported in index order.
    """
    cdef Py_ssize_t e, best, it = 0
    cdef double r, c
    cdef double dirn = s.direction
    cdef bint improved
    cdef int rc

    event[0] = -1
    terminal[0] = False
    while True:
        best = -1
        for e in range(n_events):
            if sc.root[e] == sc.root[e] and (best < 0
                                             or _before(sc.root[e], sc.root[best], dirn)):
                best = e
        if best < 0:
            if sc.i_point >= sc.n_points:
                return FNI_OK
            # Nothing left before b: move the scan position there.
            for e in range(n_events):
                if not _before(sc.b, sc.ta[e], dirn):
                    sc.ga[e] = sc.gb[e]
                    sc.ta[e] = sc.b
            sc.a = sc.b
            rc = _scan_load(s, events, n_events, h, sc)
            if rc != FNI_OK:
                return rc
            continue

        r = sc.root[best]
        if not _before(sc.a, r, dirn):
            memcpy(sc.gr, sc.ga, n_events * sizeof(double))
            break
        # Any other event whose sign differs between its search start and r
        # crosses before r (or at it): locate it and take the earliest.
        fni_solver_dense_eval(s, r, sc.buf)
        rc = fni_events_eval(events, n_events, r, sc.buf, s.n, sc.gr)
        if rc != FNI_OK:
            return rc
        improved = False
        for e in range(n_events):
            if e == best or (h != NULL and h.masked[e]):
                continue
            if not (_before(sc.ta[e], r, dirn) and _crosses(sc.ga[e], sc.gr[e],
                                                             events[e].direction)):
                continue
            if sc.root[e] == sc.root[e] and not _before(r, sc.root[e], dirn):
                continue      # already located at or before r
            rc = _brentq_event(s, &events[e], sc.ta[e], r, sc.buf, &c)
            if rc != FNI_OK:
                return rc
            sc.root[e] = c
            sc.rt[e] = r
            sc.rv[e] = sc.gr[e]
            improved = True
        it += 1
        if improved and it < REFINE_MAXITER:
            continue          # an earlier root was found: check before it
        break

    # Report ``best`` at r. Every other event's search now starts at r (unless
    # it starts later, at a probe), and ``best`` resumes from the right end of
    # its bracket, where its sign is known: a further crossing beyond it in
    # this piece is located now.
    for e in range(n_events):
        if e != best and not _before(r, sc.ta[e], dirn):
            sc.ga[e] = sc.gr[e]
            sc.ta[e] = r
    sc.ga[best] = sc.rv[best]
    sc.ta[best] = sc.rt[best]
    sc.root[best] = NAN
    sc.a = r
    if sc.rv[best] == 0 and sc.rt[best] != s.t:
        # The root sits exactly on its bracket's right end, inside the step
        # (a test point, or another event's root): the zero there must not
        # count as a second crossing, so search on from just after it.
        rc = _scan_step_off_zero(s, &events[best], best, sc)
        if rc != FNI_OK:
            return rc
    # Look again for crossings on [ta, b]: ``best`` from the end of its
    # bracket, and events whose sign changed at r in the direction they ignore.
    for e in range(n_events):
        if (h != NULL and h.masked[e]) or sc.root[e] == sc.root[e]:
            continue
        rc = _scan_bracket(s, events, e, sc)
        if rc != FNI_OK:
            return rc

    counts[best] += 1
    event[0] = best
    root[0] = r
    terminal[0] = counts[best] >= events[best].max_events
    return FNI_OK
