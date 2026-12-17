# Dense output and trajectory storage.
# Included by integrators.pyx, which compiles the whole engine as one module.

cdef class OdeSolution:
    """Piecewise dense-output interpolant (the ``sol`` of scipy's result).

    ``sol(t)`` returns shape (n,) for scalar ``t`` and (n, m) for a 1-D array.
    Segment selection at breakpoints and extrapolation outside
    ``[t_min, t_max]`` follow :class:`scipy.integrate.OdeSolution`.
    """

    cdef readonly object ts
    cdef readonly double t_min
    cdef readonly double t_max
    cdef readonly Py_ssize_t n_segments
    cdef bint ascending
    cdef bint side_left
    cdef double[::1] ts_sorted
    cdef double[:, ::1] segs   # rows: [t_old, h, y_old (n), coef (ncoef * n)]
    cdef int kind
    cdef Py_ssize_t n
    cdef Py_ssize_t ncoef

    def __init__(self, ts, segments, int kind, Py_ssize_t n, Py_ssize_t ncoef):
        ts = np.ascontiguousarray(ts, dtype=np.float64)
        if ts.ndim != 1 or ts.shape[0] == 0:
            raise ValueError("`ts` must be a non-empty 1-D array.")
        # (No negative indexing: this module compiles with wraparound=False.)
        cdef double t_first = ts[0]
        cdef double t_last = ts[ts.shape[0] - 1]
        d = np.diff(ts)
        if not ((ts.size == 2 and t_first == t_last)
                or np.all(d > 0) or np.all(d < 0)):
            raise ValueError("`ts` must be strictly increasing or decreasing.")
        segments = np.ascontiguousarray(segments, dtype=np.float64)
        self.n_segments = segments.shape[0]
        if ts.shape != (self.n_segments + 1,):
            raise ValueError("Numbers of time stamps and interpolants don't match.")
        if segments.shape[1] != 2 + n + ncoef * n:
            raise ValueError("segment rows have the wrong width")
        self.ts = ts
        self.segs = segments
        self.kind = kind
        self.n = n
        self.ncoef = ncoef
        if t_last >= t_first:
            self.t_min, self.t_max = t_first, t_last
            self.ascending = True
            self.side_left = True
            self.ts_sorted = ts
        else:
            self.t_min, self.t_max = t_last, t_first
            self.ascending = False
            self.side_left = False
            self.ts_sorted = ts[::-1].copy()

    cdef inline Py_ssize_t _segment(self, double t) noexcept:
        cdef Py_ssize_t seg = _searchsorted(self.ts_sorted, t, self.side_left) - 1
        if seg < 0:
            seg = 0
        if seg > self.n_segments - 1:
            seg = self.n_segments - 1
        if not self.ascending:
            seg = self.n_segments - 1 - seg
        return seg

    cdef inline void _eval(self, double t, double* out) noexcept:
        cdef const double* row = &self.segs[self._segment(t), 0]
        _interp_eval(self.kind, self.ncoef, self.n, row[0], row[1], row + 2,
                     row + 2 + self.n, t, out)

    def __call__(self, t):
        cdef Py_ssize_t j, m
        cdef const double[::1] tv
        cdef double[:, ::1] out_t
        if self.n_segments == 0:
            raise ValueError("OdeSolution has no segments to evaluate.")
        t_arr = np.asarray(t, dtype=np.float64)
        if t_arr.ndim == 0:
            out = _empty1d(self.n)
            self._eval(float(t_arr), <double*> cnp.PyArray_DATA(out))
            return out
        if t_arr.ndim != 1:
            raise ValueError("`t` must be a float or a 1-D array.")
        tv = np.ascontiguousarray(t_arr)
        m = tv.shape[0]
        out = _empty2d(m, self.n)
        out_t = out
        if self.n > 0:
            for j in range(m):
                self._eval(tv[j], &out_t[j, 0])
        return out.T


cdef class _RowBuffer:
    """Growable (time, row) storage with amortised doubling."""

    cdef Py_ssize_t count
    cdef Py_ssize_t cap
    cdef Py_ssize_t width
    cdef object t_arr
    cdef object r_arr
    cdef double[::1] t
    cdef double[:, ::1] r

    def __cinit__(self, Py_ssize_t width, Py_ssize_t cap=64):
        self.width = width
        self.cap = cap
        self.count = 0
        self.t_arr = _empty1d(cap)
        self.r_arr = _empty2d(cap, width)
        self.t = self.t_arr
        self.r = self.r_arr

    cdef Py_ssize_t push(self, double t) except -1:
        """Append a time; return the row index for the caller to fill."""
        if self.count == self.cap:
            self.cap *= 2
            new_t = _empty1d(self.cap)
            new_r = _empty2d(self.cap, self.width)
            new_t[:self.count] = self.t_arr[:self.count]
            new_r[:self.count] = self.r_arr[:self.count]
            self.t_arr, self.r_arr = new_t, new_r
            self.t = self.t_arr
            self.r = self.r_arr
        self.t[self.count] = t
        self.count += 1
        return self.count - 1

    cdef int push_row(self, double t, const double* row) except -1:
        cdef Py_ssize_t idx = self.push(t)
        if self.width > 0:
            memcpy(&self.r[idx, 0], row, self.width * sizeof(double))
        return 0

    def times(self):
        """Copy of the stored times, shape (count,)."""
        return self.t_arr[:self.count].copy()

    def rows(self):
        """Copy of the stored rows, shape (count, width)."""
        return self.r_arr[:self.count].copy()
