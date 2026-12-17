# One adaptive Runge-Kutta step, its error control and its interpolant (``fni_solver_*``).
# Included by integrators.pyx, which compiles the whole engine as one module.

# =============================================================================
# Plain-C core
# =============================================================================

cdef inline double _rms_norm_scaled(const double* x, const double* scale, Py_ssize_t n) noexcept nogil:
    """RMS norm of ``x / scale`` (scipy's ``norm(x / scale)``)."""
    cdef Py_ssize_t i
    cdef double v, acc = 0.0
    for i in range(n):
        v = x[i] / scale[i]
        acc += v * v
    return sqrt(acc / n)


cdef void _interp_eval(int kind, Py_ssize_t ncoef, Py_ssize_t n, double t_old,
                       double h, const double* y_old, const double* coef,
                       double t, double* out) noexcept nogil:
    """Evaluate one step's dense-output polynomial at ``t``.

    ``coef`` is (ncoef, n) row-major. ``h == 0`` is the constant interpolant
    scipy uses for zero-length steps.
    """
    cdef Py_ssize_t i, k
    cdef double x, acc
    if h == 0.0:
        if n > 0:
            memcpy(out, y_old, n * sizeof(double))
        return
    x = (t - t_old) / h
    if kind == FNI_DENSE_RK:
        # Horner form of h * sum_k coef[k] x^(k+1).
        for i in range(n):
            acc = coef[(ncoef - 1) * n + i]
            for k in range(ncoef - 2, -1, -1):
                acc = acc * x + coef[k * n + i]
            out[i] = y_old[i] + h * (acc * x)
    else:
        # scipy's Dop853DenseOutput: alternate multiplication by x and (1 - x).
        for i in range(n):
            acc = 0.0
            for k in range(ncoef - 1, -1, -1):
                acc += coef[k * n + i]
                if (ncoef - 1 - k) % 2 == 0:
                    acc *= x
                else:
                    acc *= 1.0 - x
            out[i] = acc + y_old[i]


cdef inline int _fun(fni_solver* s, double t, const double* y, double* dydt) noexcept nogil:
    s.nfev += 1
    if s.fun(t, y, dydt, s.n, s.ctx) != 0:
        return FNI_ERR_CALLBACK
    return FNI_OK


cdef int _select_initial_step(fni_solver* s, double* h_out) noexcept nogil:
    """Hairer-Norsett-Wanner initial step heuristic (scipy's select_initial_step)."""
    cdef Py_ssize_t i, n = s.n
    cdef double interval_length = fabs(s.t_bound - s.t)
    cdef double d0, d1, d2, h0, h1
    cdef double* y0 = s.y
    cdef double* f0 = s.f
    cdef double* scale = s.scale
    cdef double* y1 = s.y_new
    cdef double* f1 = s.K          # free scratch before the first step
    cdef double* diff = s.y_stage
    cdef int rc

    if interval_length == 0.0:
        h_out[0] = 0.0
        return FNI_OK

    for i in range(n):
        scale[i] = s.atol[i] + fabs(y0[i]) * s.rtol[i]
    d0 = _rms_norm_scaled(y0, scale, n)
    d1 = _rms_norm_scaled(f0, scale, n)
    if d0 < 1e-5 or d1 < 1e-5:
        h0 = 1e-6
    else:
        h0 = 0.01 * d0 / d1
    h0 = min(h0, interval_length)

    for i in range(n):
        y1[i] = y0[i] + h0 * s.direction * f0[i]
    rc = _fun(s, s.t + h0 * s.direction, y1, f1)
    if rc != FNI_OK:
        return rc
    for i in range(n):
        diff[i] = f1[i] - f0[i]
    d2 = _rms_norm_scaled(diff, scale, n) / h0

    if d1 <= 1e-15 and d2 <= 1e-15:
        h1 = max(1e-6, h0 * 1e-3)
    else:
        h1 = pow(0.01 / max(d1, d2), 1.0 / (s.tab.error_estimator_order + 1))

    h_out[0] = min(100 * h0, h1, interval_length, s.max_step)
    return FNI_OK


cdef int fni_solver_init(fni_solver* s, int method, fni_rhs_fn fun, void* ctx, Py_ssize_t n,
                         double t0, const double* y0, double t_bound,
                         const fni_options* opt) noexcept nogil:
    """Set up a solver at (t0, y0); evaluates f(t0, y0) and the initial step.

    Always call :func:`fni_solver_free` afterwards, even if this fails.
    """
    cdef const fni_tableau* tab = fni_get_tableau(method)
    cdef Py_ssize_t total
    cdef double* mem
    s.mem = NULL
    if tab == NULL or n < 0:
        return FNI_ERR_ARG
    total = _solver_mem_size(tab, n)
    mem = <double*> malloc(total * sizeof(double))
    if mem == NULL:
        return FNI_ERR_ALLOC
    s.mem = mem                  # owned: fni_solver_free releases it
    return _solver_init_on(s, tab, fun, ctx, n, t0, y0, t_bound, opt, mem)


cdef inline Py_ssize_t _solver_mem_size(const fni_tableau* tab, Py_ssize_t n) noexcept nogil:
    """Doubles a solver's buffers take (at least one)."""
    cdef Py_ssize_t total = (8 + tab.n_k_rows + tab.n_dense_coef) * n
    return total if total > 0 else 1


cdef int _solver_init_on(fni_solver* s, const fni_tableau* tab, fni_rhs_fn fun, void* ctx,
                         Py_ssize_t n, double t0, const double* y0, double t_bound,
                         const fni_options* opt, double* mem) noexcept nogil:
    """:func:`fni_solver_init` on caller-provided memory of ``_solver_mem_size``
    doubles (``s.mem`` is left as the caller set it: NULL when not owned)."""
    cdef Py_ssize_t i
    cdef double r, a
    if n < 0 or fun == NULL or not (opt.max_step > 0):
        return FNI_ERR_ARG
    if not (opt.event_detection == FNI_EVENTS_ENDPOINTS or (
            opt.event_detection == FNI_EVENTS_INTERIOR and opt.n_interior >= 1)):
        return FNI_ERR_ARG
    s.y = mem
    s.y_old = s.y + n
    s.f = s.y_old + n
    s.y_new = s.f + n
    s.y_stage = s.y_new + n
    s.scale = s.y_stage + n
    s.atol = s.scale + n
    s.rtol = s.atol + n
    s.K = s.rtol + n
    s.dense = s.K + tab.n_k_rows * n

    for i in range(n):
        s.y[i] = y0[i]
        r = opt.rtol_vec[i] if opt.rtol_vec != NULL else opt.rtol
        if r < 100 * EPS:
            r = 100 * EPS
        s.rtol[i] = r
        a = opt.atol_vec[i] if opt.atol_vec != NULL else opt.atol
        if a < 0:
            return FNI_ERR_ARG
        s.atol[i] = a

    s.tab = tab
    s.fun = fun
    s.ctx = ctx
    s.n = n
    s.t = t0
    s.t_bound = t_bound
    s.direction = 1.0 if t_bound >= t0 else -1.0
    s.max_step = opt.max_step
    s.event_detection = opt.event_detection
    s.n_interior = opt.n_interior
    s.t_old = NAN
    s.has_t_old = False
    s.dense_valid = False
    s.error_exponent = -1.0 / (tab.error_estimator_order + 1)
    s.h_previous = NAN
    s.nfev = 0
    s.n_accepted = 0
    s.n_rejected = 0
    s.status = FNI_RUNNING

    if n == 0:
        s.h_abs = INFINITY
        return FNI_OK

    cdef int rc = _fun(s, s.t, s.y, s.f)
    if rc != FNI_OK:
        return rc
    if opt.first_step > 0:
        if opt.first_step > fabs(t_bound - t0):
            return FNI_ERR_ARG
        s.h_abs = opt.first_step
        return FNI_OK
    return _select_initial_step(s, &s.h_abs)


cdef void fni_solver_free(fni_solver* s) noexcept nogil:
    if s.mem != NULL:
        free(s.mem)
    s.mem = NULL


cdef int fni_solver_restart(fni_solver* s, double t, const double* y,
                            bint reselect_step) noexcept nogil:
    """Continue a running solver from a new point (t, y), e.g. after a reset map.

    Discards the last step and its dense output, then re-evaluates f(t, y).
    The derivative is discontinuous across a reset, so the FSAL value cannot
    be reused. The next step starts from the controller's current step-size
    proposal, or from the initial-step heuristic if ``reselect_step``.
    Statistics (nfev, step counts) accumulate.
    """
    cdef int rc
    if s.direction * (t - s.t_bound) > 0:
        return FNI_ERR_ARG
    memcpy(s.y, y, s.n * sizeof(double))
    s.t = t
    s.t_old = NAN
    s.has_t_old = False
    s.dense_valid = False
    s.status = FNI_RUNNING
    if s.n == 0:
        return FNI_OK
    rc = _fun(s, s.t, s.y, s.f)
    if rc != FNI_OK:
        return rc
    if reselect_step and s.t != s.t_bound:
        return _select_initial_step(s, &s.h_abs)
    return FNI_OK


cdef int _rk_stages(fni_solver* s, double h) noexcept nogil:
    """Fill K with all stages for step ``h``; write the solution into y_new.

    Each stage argument is built with column sweeps ``acc += a_sj * K[j, :]``
    over contiguous rows, skipping zero tableau entries (DOP853's A is
    roughly half zeros).
    """
    cdef const fni_tableau* tab = s.tab
    cdef Py_ssize_t st, j, i, n = s.n, ns = tab.n_stages
    cdef double a
    cdef double* y = s.y
    cdef double* acc = s.y_stage
    cdef double* y_new = s.y_new
    cdef double* Kj
    cdef int rc

    memcpy(s.K, s.f, n * sizeof(double))

    for st in range(1, ns):
        for i in range(n):
            acc[i] = 0.0
        for j in range(st):
            a = tab.A[st * tab.a_stride + j]
            if a != 0.0:
                Kj = s.K + j * n
                for i in range(n):
                    acc[i] += a * Kj[i]
        for i in range(n):
            acc[i] = y[i] + h * acc[i]
        rc = _fun(s, s.t + tab.C[st] * h, acc, s.K + st * n)
        if rc != FNI_OK:
            return rc

    for i in range(n):
        acc[i] = 0.0
    for j in range(ns):
        a = tab.B[j]
        if a != 0.0:
            Kj = s.K + j * n
            for i in range(n):
                acc[i] += a * Kj[i]
    for i in range(n):
        y_new[i] = y[i] + h * acc[i]

    # FSAL: the derivative at the new point is row n_stages of K.
    return _fun(s, s.t + h, y_new, s.K + ns * n)


cdef double _error_norm(const fni_solver* s, double h) noexcept nogil:
    """Embedded error norm: RMS of ``h K^T E / scale`` (DOP853: blended 5th/3rd)."""
    cdef const fni_tableau* tab = s.tab
    cdef Py_ssize_t i, j, n = s.n, nk = tab.n_stages + 1
    cdef double err, acc = 0.0
    cdef double e5, e3, k, inv_scale
    cdef double err5_norm_2 = 0.0, err3_norm_2 = 0.0, denom
    if tab.E3 == NULL:
        for i in range(n):
            err = 0.0
            for j in range(nk):
                err += s.K[j * n + i] * tab.E[j]
            err = h * err / s.scale[i]
            acc += err * err
        return sqrt(acc / n)
    for i in range(n):
        e5 = 0.0
        e3 = 0.0
        for j in range(nk):
            k = s.K[j * n + i]
            e5 += k * tab.E[j]
            e3 += k * tab.E3[j]
        inv_scale = 1.0 / s.scale[i]
        e5 *= inv_scale
        e3 *= inv_scale
        err5_norm_2 += e5 * e5
        err3_norm_2 += e3 * e3
    if err5_norm_2 == 0.0 and err3_norm_2 == 0.0:
        return 0.0
    denom = err5_norm_2 + 0.01 * err3_norm_2
    return fabs(h) * err5_norm_2 / sqrt(denom * n)


cdef int _step_impl(fni_solver* s, bint* accepted) noexcept nogil:
    """One accepted step with rejection/retry (scipy's RungeKutta._step_impl)."""
    cdef Py_ssize_t i, n = s.n
    cdef double t = s.t
    cdef double min_step = 10 * fabs(nextafter(t, s.direction * INFINITY) - t)
    cdef double h_abs, h, t_new, error_norm, factor, yi, yn
    cdef bint step_rejected = False
    cdef double* tmp
    cdef int rc

    accepted[0] = False
    if s.h_abs > s.max_step:
        h_abs = s.max_step
    elif s.h_abs < min_step:
        h_abs = min_step
    else:
        h_abs = s.h_abs

    while True:
        if h_abs < min_step:
            return FNI_OK

        h = h_abs * s.direction
        t_new = t + h
        if s.direction * (t_new - s.t_bound) > 0:
            t_new = s.t_bound
        h = t_new - t
        h_abs = fabs(h)

        rc = _rk_stages(s, h)
        if rc != FNI_OK:
            return rc

        for i in range(n):
            yi = fabs(s.y[i])
            yn = fabs(s.y_new[i])
            s.scale[i] = s.atol[i] + (yi if yi > yn else yn) * s.rtol[i]
        error_norm = _error_norm(s, h)

        if error_norm < 1:
            if error_norm == 0:
                factor = MAX_FACTOR
            else:
                factor = min(MAX_FACTOR, SAFETY * pow(error_norm, s.error_exponent))
            if step_rejected:
                factor = min(1.0, factor)
            h_abs *= factor
            break
        else:
            h_abs *= max(MIN_FACTOR, SAFETY * pow(error_norm, s.error_exponent))
            step_rejected = True
            s.n_rejected += 1

    # Accept: keep y_old for dense output, swap y <-> y_new, take f from FSAL.
    s.h_previous = h
    memcpy(s.y_old, s.y, n * sizeof(double))
    tmp = s.y
    s.y = s.y_new
    s.y_new = tmp
    memcpy(s.f, s.K + s.tab.n_stages * n, n * sizeof(double))
    s.t = t_new
    s.h_abs = h_abs
    s.n_accepted += 1
    accepted[0] = True
    return FNI_OK


cdef int fni_solver_step(fni_solver* s) noexcept nogil:
    """Advance one accepted step (scipy's OdeSolver.step). Updates ``s.status``."""
    cdef double t = s.t
    cdef bint accepted
    cdef int rc
    if s.status != FNI_RUNNING:
        return FNI_ERR_ARG
    s.dense_valid = False
    if s.n == 0 or s.t == s.t_bound:
        s.t_old = t
        s.has_t_old = True
        if s.n > 0:
            memcpy(s.y_old, s.y, s.n * sizeof(double))
        s.t = s.t_bound
        s.status = FNI_FINISHED
        return FNI_OK
    rc = _step_impl(s, &accepted)
    if rc != FNI_OK:
        return rc
    if not accepted:
        s.status = FNI_FAILED
    else:
        s.t_old = t
        s.has_t_old = True
        if s.direction * (s.t - s.t_bound) >= 0:
            s.status = FNI_FINISHED
    return FNI_OK


cdef int _build_dense(fni_solver* s) noexcept nogil:
    cdef const fni_tableau* tab = s.tab
    cdef Py_ssize_t k, j, i, st, r, n = s.n, nk = tab.n_stages + 1
    cdef Py_ssize_t n_ext = tab.n_k_rows, ncoef = tab.n_dense_coef
    cdef double p, a, d, dy, h, t_old
    cdef double* row
    cdef double* Kj
    cdef double* acc
    cdef double* f_old
    cdef int rc

    if tab.dense_kind == FNI_DENSE_RK:
        # RK23/RK45: Q = K^T P, stored transposed as (n_coef, n).
        for k in range(ncoef):
            row = s.dense + k * n
            for i in range(n):
                row[i] = 0.0
            for j in range(nk):
                p = tab.P[j * ncoef + k]
                if p != 0.0:
                    Kj = s.K + j * n
                    for i in range(n):
                        row[i] += p * Kj[i]
        return FNI_OK

    # DOP853: extra stages 13-15, then F (7, n) exactly as scipy's _dense_output_impl.
    h = s.h_previous
    t_old = s.t_old
    acc = s.y_stage
    f_old = s.K
    for st in range(tab.n_stages + 1, n_ext):
        for i in range(n):
            acc[i] = 0.0
        for j in range(st):
            a = tab.A[st * tab.a_stride + j]
            if a != 0.0:
                Kj = s.K + j * n
                for i in range(n):
                    acc[i] += a * Kj[i]
        for i in range(n):
            acc[i] = s.y_old[i] + acc[i] * h
        rc = _fun(s, t_old + tab.C[st] * h, acc, s.K + st * n)
        if rc != FNI_OK:
            return rc

    for i in range(n):
        dy = s.y[i] - s.y_old[i]
        s.dense[i] = dy
        s.dense[n + i] = h * f_old[i] - dy
        s.dense[2 * n + i] = 2 * dy - h * (s.f[i] + f_old[i])

    for r in range(ncoef - 3):
        row = s.dense + (3 + r) * n
        for i in range(n):
            row[i] = 0.0
        for j in range(n_ext):
            d = tab.D[r * n_ext + j]
            if d != 0.0:
                Kj = s.K + j * n
                for i in range(n):
                    row[i] += d * Kj[i]
        for i in range(n):
            row[i] *= h
    return FNI_OK


cdef int fni_solver_ensure_dense(fni_solver* s) noexcept nogil:
    """Build the last step's interpolant once (DOP853 costs 3 RHS calls)."""
    cdef int rc
    if not s.dense_valid:
        if s.n > 0 and s.t != s.t_old:
            rc = _build_dense(s)
            if rc != FNI_OK:
                return rc
        s.dense_valid = True
    return FNI_OK


cdef void fni_solver_dense_eval(const fni_solver* s, double t, double* out) noexcept nogil:
    """Interpolate over the last step. Requires :func:`fni_solver_ensure_dense`."""
    _interp_eval(s.tab.dense_kind, s.tab.n_dense_coef, s.n, s.t_old, s.t - s.t_old,
                 s.y_old, s.dense, t, out)
