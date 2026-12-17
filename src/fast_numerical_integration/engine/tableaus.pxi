# Butcher tableaus as module-level C structs.
# Included by integrators.pyx, which compiles the whole engine as one module.

# =============================================================================
# Tableaus (module-level C structs pointing into kept-alive NumPy arrays)
# =============================================================================

cdef fni_tableau _TABLEAUS[3]
_TABLEAU_ARRAYS = []   # keeps the coefficient buffers alive


cdef const double* _keep(arr):
    a = np.ascontiguousarray(arr, dtype=np.float64)
    _TABLEAU_ARRAYS.append(a)
    return <const double*> cnp.PyArray_DATA(a)


cdef void _init_tableaus():
    cdef fni_tableau* t = &_TABLEAUS[FNI_RK23]
    t.method = FNI_RK23
    t.order = tableaus.RK23_ORDER
    t.error_estimator_order = tableaus.RK23_ERROR_ESTIMATOR_ORDER
    t.n_stages = tableaus.RK23_N_STAGES
    t.n_k_rows = t.n_stages + 1
    t.dense_kind = FNI_DENSE_RK
    t.n_dense_coef = tableaus.RK23_P.shape[1]
    t.A = _keep(tableaus.RK23_A)
    t.a_stride = tableaus.RK23_A.shape[1]
    t.B = _keep(tableaus.RK23_B)
    t.C = _keep(tableaus.RK23_C)
    t.E = _keep(tableaus.RK23_E)
    t.E3 = NULL
    t.P = _keep(tableaus.RK23_P)
    t.D = NULL

    t = &_TABLEAUS[FNI_RK45]
    t.method = FNI_RK45
    t.order = tableaus.RK45_ORDER
    t.error_estimator_order = tableaus.RK45_ERROR_ESTIMATOR_ORDER
    t.n_stages = tableaus.RK45_N_STAGES
    t.n_k_rows = t.n_stages + 1
    t.dense_kind = FNI_DENSE_RK
    t.n_dense_coef = tableaus.RK45_P.shape[1]
    t.A = _keep(tableaus.RK45_A)
    t.a_stride = tableaus.RK45_A.shape[1]
    t.B = _keep(tableaus.RK45_B)
    t.C = _keep(tableaus.RK45_C)
    t.E = _keep(tableaus.RK45_E)
    t.E3 = NULL
    t.P = _keep(tableaus.RK45_P)
    t.D = NULL

    t = &_TABLEAUS[FNI_DOP853]
    t.method = FNI_DOP853
    t.order = tableaus.DOP853_ORDER
    t.error_estimator_order = tableaus.DOP853_ERROR_ESTIMATOR_ORDER
    t.n_stages = tableaus.DOP853_N_STAGES
    t.n_k_rows = tableaus.DOP853_N_STAGES_EXTENDED
    t.dense_kind = FNI_DENSE_DOP853
    t.n_dense_coef = tableaus.DOP853_INTERPOLATOR_POWER
    # The full 16x16 matrix: its leading 12x12 block is the main tableau and
    # rows 13-15 are the dense-output stages.
    t.A = _keep(tableaus.DOP853_A)
    t.a_stride = tableaus.DOP853_A.shape[1]
    t.B = _keep(tableaus.DOP853_B)
    t.C = _keep(tableaus.DOP853_C)
    t.E = _keep(tableaus.DOP853_E5)
    t.E3 = _keep(tableaus.DOP853_E3)
    t.P = NULL
    t.D = _keep(tableaus.DOP853_D)


_init_tableaus()


cdef const fni_tableau* fni_get_tableau(int method) noexcept nogil:
    if method < FNI_RK23 or method > FNI_DOP853:
        return NULL
    return &_TABLEAUS[method]
