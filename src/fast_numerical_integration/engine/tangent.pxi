# The decoupled tangent propagator (``fni_tangent``).
# Included by integrators.pyx, which compiles the whole engine as one module.

# -----------------------------------------------------------------------------
# Decoupled tangent propagator
# -----------------------------------------------------------------------------

cdef struct _tangent_work:
    double* mem
    Py_ssize_t nnz           # entries of one Jacobian (n * n dense, or the pattern's)
    double* Ja               # J at t_tan (valid when have_ja)
    double* Jm               # J at a piece's middle
    double* Jb               # J at the start of the current piece
    double* Jn               # J at a piece's end
    double* x0               # X at the start of the interval (for retries)
    double* k1
    double* k2
    double* k3
    double* k4
    double* k5
    double* k6
    double* k7
    double* r2               # the order-6 scheme's embedded RK4 stages
    double* r3
    double* r4
    double* tmp
    double* J13              # order 6: J at 1/3 and 2/3 of a piece
    double* J23
    double* y_node
    double* y_before         # the state just before a reset
    double t_tan             # X is advanced up to here
    bint have_ja


cdef void fni_tangent_init(fni_tangent* tg) noexcept nogil:
    """Defaults: dense J, order 4, rtol 1e-8, atol 1e-10, max_depth 4, no tangent
    reset, counts zeroed. Set ``jac`` (and ``ctx``), ``m`` and ``X`` before use."""
    tg.jac = NULL
    tg.ctx = NULL
    tg.m = 0
    tg.X = NULL
    tg.row_ptr = NULL
    tg.col_idx = NULL
    tg.rtol = 1e-8
    tg.atol = 1e-10
    tg.max_depth = 4
    tg.order = 4
    tg.reset = NULL
    tg.reset_ctx = NULL
    tg.n_jac = 0
    tg.n_pieces = 0


cdef Py_ssize_t _tangent_mem_size(const fni_tangent* tg, Py_ssize_t n) noexcept nogil:
    """Doubles the tangent's work takes, or -1 for invalid arguments."""
    cdef Py_ssize_t nm, nnz
    if tg.jac == NULL or tg.m < 0 or tg.max_depth < 0 or not (tg.rtol >= 0) or not (
            tg.atol >= 0) or (tg.row_ptr == NULL) != (tg.col_idx == NULL) or not (
            tg.order == 4 or tg.order == 6):
        return -1
    nm = n * tg.m
    if nm > 0 and tg.X == NULL:
        return -1
    nnz = tg.row_ptr[n] if tg.row_ptr != NULL else n * n
    if nnz < 0:
        return -1
    return 6 * nnz + 12 * nm + 2 * n + 1


cdef void _tangent_work_init(_tangent_work* w, const fni_tangent* tg, Py_ssize_t n,
                             double t0, double* mem) noexcept nogil:
    """The tangent's work on ``_tangent_mem_size`` doubles at ``mem``."""
    cdef Py_ssize_t nm = n * tg.m
    w.mem = mem
    w.nnz = tg.row_ptr[n] if tg.row_ptr != NULL else n * n
    w.Ja = mem
    w.Jm = w.Ja + w.nnz
    w.Jb = w.Jm + w.nnz
    w.Jn = w.Jb + w.nnz
    w.x0 = w.Jn + w.nnz
    w.k1 = w.x0 + nm
    w.k2 = w.k1 + nm
    w.k3 = w.k2 + nm
    w.k4 = w.k3 + nm
    w.k5 = w.k4 + nm
    w.k6 = w.k5 + nm
    w.k7 = w.k6 + nm
    w.r2 = w.k7 + nm
    w.r3 = w.r2 + nm
    w.r4 = w.r3 + nm
    w.tmp = w.r4 + nm
    w.J13 = w.tmp + nm
    w.J23 = w.J13 + w.nnz
    w.y_node = w.J23 + w.nnz
    w.y_before = w.y_node + n
    w.t_tan = t0
    w.have_ja = False


cdef inline void _tangent_mul(const fni_tangent* tg, Py_ssize_t n, const double* J,
                              const double* X, double* out) noexcept nogil:
    """out = J X, with X and out n x m row-major and J dense or on the CSR pattern."""
    cdef Py_ssize_t i, j, k, p, m = tg.m
    cdef double a
    cdef double* row
    cdef const double* xk
    for i in range(n):
        row = out + i * m
        for j in range(m):
            row[j] = 0.0
        if tg.row_ptr == NULL:
            for k in range(n):
                a = J[i * n + k]
                if a != 0.0:
                    xk = X + k * m
                    for j in range(m):
                        row[j] += a * xk[j]
        else:
            for p in range(tg.row_ptr[i], tg.row_ptr[i + 1]):
                a = J[p]
                if a != 0.0:
                    xk = X + tg.col_idx[p] * m
                    for j in range(m):
                        row[j] += a * xk[j]


cdef inline void _y_at(const fni_solver* s, double t, double* out) noexcept nogil:
    """The state at ``t`` in the current step: its ends exactly, else dense output."""
    if t == s.t:
        memcpy(out, s.y, s.n * sizeof(double))
    elif s.has_t_old and t == s.t_old:
        memcpy(out, s.y_old, s.n * sizeof(double))
    else:
        fni_solver_dense_eval(s, t, out)


cdef inline int _tangent_jac(const fni_solver* s, fni_tangent* tg, _tangent_work* w,
                             double t, double* J) noexcept nogil:
    _y_at(s, t, w.y_node)
    tg.n_jac += 1
    if tg.jac(t, w.y_node, s.n, tg.ctx, J) != 0:
        return FNI_ERR_CALLBACK
    return FNI_OK


cdef int _tangent_piece(const fni_solver* s, fni_tangent* tg, _tangent_work* w, double a,
                        double b, const double* Ja, double* err) noexcept nogil:
    """Advance X over [a, b] by classical RK4 with J(a) given and J at the middle and
    at b evaluated (into w.Jm, w.Jn). ``err`` receives the RMS of RK4 against Kutta's
    third-order solution from the same Jacobians, scaled by (rtol, atol)."""
    cdef Py_ssize_t n = s.n, nm = s.n * tg.m, i
    cdef double h = b - a, d, sc, acc = 0.0, x4, x3
    cdef double* X = tg.X
    cdef int rc = _tangent_jac(s, tg, w, 0.5 * (a + b), w.Jm)
    if rc == FNI_OK:
        rc = _tangent_jac(s, tg, w, b, w.Jn)
    if rc != FNI_OK:
        return rc
    _tangent_mul(tg, n, Ja, X, w.k1)
    for i in range(nm):
        w.tmp[i] = X[i] + 0.5 * h * w.k1[i]
    _tangent_mul(tg, n, w.Jm, w.tmp, w.k2)
    for i in range(nm):
        w.tmp[i] = X[i] + 0.5 * h * w.k2[i]
    _tangent_mul(tg, n, w.Jm, w.tmp, w.k3)
    for i in range(nm):
        w.tmp[i] = X[i] + h * w.k3[i]
    _tangent_mul(tg, n, w.Jn, w.tmp, w.k4)
    for i in range(nm):
        w.tmp[i] = X[i] - h * w.k1[i] + 2.0 * h * w.k2[i]
    _tangent_mul(tg, n, w.Jn, w.tmp, w.k5)
    for i in range(nm):
        x4 = X[i] + h / 6.0 * (w.k1[i] + 2.0 * w.k2[i] + 2.0 * w.k3[i] + w.k4[i])
        x3 = X[i] + h / 6.0 * (w.k1[i] + 4.0 * w.k2[i] + w.k5[i])
        sc = tg.atol + tg.rtol * (fabs(X[i]) if fabs(X[i]) > fabs(x4) else fabs(x4))
        d = (x4 - x3) / sc if sc > 0 else (0.0 if x4 == x3 else INFINITY)
        acc += d * d
        X[i] = x4
    err[0] = sqrt(acc / nm) if nm > 0 else 0.0
    return FNI_OK


cdef int _tangent_piece6(const fni_solver* s, fni_tangent* tg, _tangent_work* w, double a,
                         double b, const double* Ja, double* err) noexcept nogil:
    """Advance X over [a, b] by Butcher's 7-stage sixth-order method (J at 1/3, 2/3,
    1/2 and the end evaluated into w.J13, w.J23, w.Jm, w.Jn). ``err`` receives the
    RMS of it against classical RK4 from the same Jacobians, scaled by (rtol, atol)."""
    cdef Py_ssize_t n = s.n, nm = s.n * tg.m, i
    cdef double h = b - a, d, sc, acc = 0.0, x6, x4
    cdef double* X = tg.X
    cdef int rc = _tangent_jac(s, tg, w, a + h / 3.0, w.J13)
    if rc == FNI_OK:
        rc = _tangent_jac(s, tg, w, a + 2.0 * h / 3.0, w.J23)
    if rc == FNI_OK:
        rc = _tangent_jac(s, tg, w, 0.5 * (a + b), w.Jm)
    if rc == FNI_OK:
        rc = _tangent_jac(s, tg, w, b, w.Jn)
    if rc != FNI_OK:
        return rc
    _tangent_mul(tg, n, Ja, X, w.k1)
    for i in range(nm):
        w.tmp[i] = X[i] + h / 3.0 * w.k1[i]
    _tangent_mul(tg, n, w.J13, w.tmp, w.k2)
    for i in range(nm):
        w.tmp[i] = X[i] + h * 2.0 / 3.0 * w.k2[i]
    _tangent_mul(tg, n, w.J23, w.tmp, w.k3)
    for i in range(nm):
        w.tmp[i] = X[i] + h * (w.k1[i] / 12.0 + w.k2[i] / 3.0 - w.k3[i] / 12.0)
    _tangent_mul(tg, n, w.J13, w.tmp, w.k4)
    for i in range(nm):
        w.tmp[i] = X[i] + h * (-w.k1[i] / 16.0 + 9.0 / 8.0 * w.k2[i]
                               - 3.0 / 16.0 * w.k3[i] - 3.0 / 8.0 * w.k4[i])
    _tangent_mul(tg, n, w.Jm, w.tmp, w.k5)
    for i in range(nm):
        w.tmp[i] = X[i] + h * (9.0 / 8.0 * w.k2[i] - 3.0 / 8.0 * w.k3[i] - 0.75 * w.k4[i]
                               + 0.5 * w.k5[i])
    _tangent_mul(tg, n, w.Jm, w.tmp, w.k6)
    for i in range(nm):
        w.tmp[i] = X[i] + h * (9.0 / 44.0 * w.k1[i] - 9.0 / 11.0 * w.k2[i]
                               + 63.0 / 44.0 * w.k3[i] + 18.0 / 11.0 * w.k4[i]
                               - 16.0 / 11.0 * w.k6[i])
    _tangent_mul(tg, n, w.Jn, w.tmp, w.k7)
    # Classical RK4 from J(a), J(middle) and J(b): the error estimate.
    for i in range(nm):
        w.tmp[i] = X[i] + 0.5 * h * w.k1[i]
    _tangent_mul(tg, n, w.Jm, w.tmp, w.r2)
    for i in range(nm):
        w.tmp[i] = X[i] + 0.5 * h * w.r2[i]
    _tangent_mul(tg, n, w.Jm, w.tmp, w.r3)
    for i in range(nm):
        w.tmp[i] = X[i] + h * w.r3[i]
    _tangent_mul(tg, n, w.Jn, w.tmp, w.r4)
    for i in range(nm):
        x6 = X[i] + h * (11.0 / 120.0 * (w.k1[i] + w.k7[i])
                         + 27.0 / 40.0 * (w.k3[i] + w.k4[i])
                         - 4.0 / 15.0 * (w.k5[i] + w.k6[i]))
        x4 = X[i] + h / 6.0 * (w.k1[i] + 2.0 * w.r2[i] + 2.0 * w.r3[i] + w.r4[i])
        sc = tg.atol + tg.rtol * (fabs(X[i]) if fabs(X[i]) > fabs(x6) else fabs(x6))
        d = (x6 - x4) / sc if sc > 0 else (0.0 if x6 == x4 else INFINITY)
        acc += d * d
        X[i] = x6
    err[0] = sqrt(acc / nm) if nm > 0 else 0.0
    return FNI_OK


cdef int _tangent_advance(const fni_solver* s, fni_tangent* tg, _tangent_work* w,
                          double b) noexcept nogil:
    """Advance X from w.t_tan to ``b``, both in the current step (dense output valid).
    The interval is one RK4 piece, or 2**k equal pieces (k <= max_depth) when the
    error estimate asks for it; J at ``b`` is kept for the next interval."""
    cdef double a = w.t_tan, ta, tb, err, worst
    cdef Py_ssize_t nm = s.n * tg.m, pieces, q, depth = 0
    cdef Py_ssize_t nbytes = w.nnz * sizeof(double)
    cdef int rc
    if b == a:
        return FNI_OK
    if nm == 0:
        w.t_tan = b
        return FNI_OK
    if not w.have_ja:
        rc = _tangent_jac(s, tg, w, a, w.Ja)
        if rc != FNI_OK:
            return rc
        w.have_ja = True
    memcpy(w.x0, tg.X, nm * sizeof(double))
    while True:
        pieces = (<Py_ssize_t> 1) << depth
        memcpy(w.Jb, w.Ja, nbytes)
        ta = a
        worst = 0.0
        for q in range(pieces):
            tb = b if q == pieces - 1 else a + (b - a) * (q + 1) / pieces
            if tg.order == 6:
                rc = _tangent_piece6(s, tg, w, ta, tb, w.Jb, &err)
            else:
                rc = _tangent_piece(s, tg, w, ta, tb, w.Jb, &err)
            if rc != FNI_OK:
                return rc
            tg.n_pieces += 1
            if err > worst:
                worst = err
            memcpy(w.Jb, w.Jn, nbytes)
            ta = tb
        if worst <= 1.0 or depth >= tg.max_depth:
            break
        depth += 1
        memcpy(tg.X, w.x0, nm * sizeof(double))
    memcpy(w.Ja, w.Jb, nbytes)
    w.t_tan = b
    return FNI_OK
