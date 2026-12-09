# cython: language_level=3
# cython: language=c++
# cython: cdivision=True
# distutils: define_macros=NPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION
"""
cyEDM._core: compiled kernels.

Neighbour search, simplex and S-Map kernels (run without the GIL; parallel over prediction points when built
with OpenMP), LAPACK least-squares solvers, and the two batch wrappers used by the rest of the package:
_smap_many and _simplex_many.
"""
# =================================================================================================================== #
cimport cython
import  numpy as np
from cython.parallel  cimport prange
from libc.math        cimport sqrt, exp, isnan, NAN
from libc.stdlib      cimport malloc, free, qsort
from scipy.linalg     cimport cython_lapack         as cyLAPACK

from ._utils import _as_f64
# =================================================================================================================== #

cdef double TOL = 1e-12   # Tolerance for zero comparison

ctypedef struct IndexedElement:
    double value
    Py_ssize_t index

cdef int compare_elements(const void* a, const void* b) noexcept nogil:
    cdef double va = (<IndexedElement*>a).value
    cdef double vb = (<IndexedElement*>b).value
    return (va > vb) - (va < vb)


# =================================================================================================================== #
#  Low-level kernels (nogil)
# =================================================================================================================== #

cdef int c_dgelss(double* A, double* B, int m, int n) noexcept nogil:
    """
    Minimum-norm least squares, argmin_x ||A x - B||, for one right-hand side.
    A : (m, n) Fortran-ordered (lda = m), overwritten.
    B : (max(m, n),) overwritten; on success B[:n] holds x.
    Returns LAPACK info (0 = success, <0 bad argument, >0 SVD did not converge, -1000 = out of memory).
    """
    cdef:
        int nrhs = 1, lda = m, ldb = m if m > n else n
        int rank = 0, info = 0, lwork = -1
        int k = m if m < n else n
        double wkopt = 0.0, rcond = -1.0
        double* S = <double*> malloc(k * sizeof(double))
        double* work = NULL

    if S == NULL:
        return -1000

    # Workspace query
    cyLAPACK.dgelss(&m, &n, &nrhs, A, &lda, B, &ldb, S, &rcond, &rank, &wkopt, &lwork, &info)
    if info == 0:
        lwork = <int> wkopt
        work  = <double*> malloc(lwork * sizeof(double))
        if work == NULL:
            info = -1000
        else:
            cyLAPACK.dgelss(&m, &n, &nrhs, A, &lda, B, &ldb, S, &rcond, &rank, work, &lwork, &info)
            free(work)
    free(S)
    return info


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
cdef Py_ssize_t find_neighbors(const double[:, ::1] lib,
                               const double[::1] B,
                               const Py_ssize_t[::1] rows,
                               const double* prd,
                               Py_ssize_t center,
                               int window,
                               int Tp,
                               IndexedElement* dist,
                               bint do_sort,
                               ) noexcept nogil:
    """
    Collect every usable library row, with its Euclidean distance to prd, into dist[0:n]
    (sorted ascending if do_sort). dist needs room for len(rows) entries.

    Candidates are the rows listed in `rows` (the library; a repeated row counts more than once). A row l is
    usable when B[l] and lib[l, :] are finite and (if window >= 0) neither its state time l nor its target
    time l + Tp lies within `window` steps of `center` (exclusion / Theiler window). Returns n.
    """
    cdef:
        Py_ssize_t d = lib.shape[1], nr = rows.shape[0]
        Py_ssize_t r, l, i, gap, n = 0
        double s, diff, v
        bint ok

    for i in range(d):
        if isnan(prd[i]):
            return 0

    for r in range(nr):
        l = rows[r]
        if isnan(B[l]):
            continue
        if window >= 0:
            gap = l - center
            if (-window <= gap <= window) or (-window <= gap + Tp <= window):
                continue
        s  = 0.0
        ok = True
        for i in range(d):
            v = lib[l, i]
            if isnan(v):
                ok = False
                break
            diff = v - prd[i]
            s += diff * diff
        if ok:
            dist[n].value = sqrt(s)
            dist[n].index = l
            n += 1

    if do_sort:
        qsort(dist, n, sizeof(IndexedElement), compare_elements)
    return n


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
cdef Py_ssize_t find_knn(const double[:, ::1] lib,
                         const double[::1] B,
                         const Py_ssize_t[::1] rows,
                         const double* prd,
                         Py_ssize_t center,
                         int window,
                         int Tp,
                         Py_ssize_t K,
                         IndexedElement* dist,
                         ) noexcept nogil:
    """
    Like find_neighbors, but keeps only the K nearest rows, sorted (insertion into a sorted buffer:
    O(len(rows) * K) instead of a full sort). dist needs room for K entries. Returns n <= K.
    """
    cdef:
        Py_ssize_t d = lib.shape[1], nr = rows.shape[0]
        Py_ssize_t r, l, i, gap, pos, n = 0
        double s, diff, v
        bint ok

    if K <= 0:
        return 0
    for i in range(d):
        if isnan(prd[i]):
            return 0

    for r in range(nr):
        l = rows[r]
        if isnan(B[l]):
            continue
        if window >= 0:
            gap = l - center
            if (-window <= gap <= window) or (-window <= gap + Tp <= window):
                continue
        s  = 0.0
        ok = True
        for i in range(d):
            v = lib[l, i]
            if isnan(v):
                ok = False
                break
            diff = v - prd[i]
            s += diff * diff
            if n == K and s >= dist[K - 1].value:     # early exit: already farther than the K-th neighbour
                ok = False
                break
        if not ok:
            continue
        if n < K:
            pos = n
            n += 1
        else:
            pos = K - 1
        while pos > 0 and dist[pos - 1].value > s:
            dist[pos] = dist[pos - 1]
            pos -= 1
        dist[pos].value = s
        dist[pos].index = l

    for i in range(n):
        dist[i].value = sqrt(dist[i].value)
    return n


cdef int c_dgels(double* A, double* B, int m, int n) noexcept nogil:
    """
    Least squares by QR (LAPACK dgels), m >= n, one right-hand side; same storage convention as c_dgelss.
    About 2-3x faster than the SVD solver; returns info > 0 if A is rank deficient (caller falls back to SVD).
    """
    cdef:
        char trans = b'N'
        int nrhs = 1, lda = m, ldb = m, info = 0
        int lwork = n + n * 64
        double* work = <double*> malloc(lwork * sizeof(double))
    if work == NULL:
        return -1000
    cyLAPACK.dgels(&trans, &m, &n, &nrhs, A, &lda, B, &ldb, work, &lwork, &info)
    free(work)
    return info


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
cdef void fill_weighted(const double[:, ::1] lib,
                        const double[::1] B,
                        const IndexedElement* dist,
                        Py_ssize_t n,
                        double theta,
                        double d_mean,
                        double* Af,
                        double* Bw,
                        ) noexcept nogil:
    """Weighted S-Map design matrix [w, w*x_1, ..., w*x_d] (Fortran order, lda = n) and weighted target."""
    cdef:
        Py_ssize_t d = lib.shape[1], r, j, l
        double w
    for r in range(n):
        l = dist[r].index
        w = exp(-theta * dist[r].value / d_mean)
        Af[r] = w
        for j in range(d):
            Af[r + (j + 1) * n] = w * lib[l, j]
        Bw[r] = w * B[l]


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
cdef int smap_one(const double[:, ::1] lib,
                  const double[::1] B,
                  const Py_ssize_t[::1] rows,
                  const double* prd,
                  Py_ssize_t center,
                  int window,
                  int Tp,
                  double theta,
                  Py_ssize_t knn,
                  IndexedElement* dist,
                  double* Af,
                  double* Bw,
                  double* C,
                  ) noexcept nogil:
    """
    S-Map (Sugihara 1994): weighted linear fit  B ~ C[0] + sum_j C[j+1] * lib[:, j]
    with weights w = exp(-theta * dist / mean(dist)) over the neighbours used.

    knn <= 0 uses all usable library rows; otherwise only the knn nearest.
    dist must hold len(rows) entries, Af must hold len(rows)*(d+1) doubles and Bw L doubles (scratch). C receives d+1 coefficients (NaN on failure).
    Returns 0 on success.
    """
    cdef:
        Py_ssize_t d = lib.shape[1], p = d + 1
        Py_ssize_t n, r, j, l
        double d_mean = 0.0, w
        int info

    if knn > 0:
        n = find_knn(lib, B, rows, prd, center, window, Tp, knn, dist)
    else:
        n = find_neighbors(lib, B, rows, prd, center, window, Tp, dist, False)   # order not needed

    if n < p:
        for j in range(p):
            C[j] = NAN
        return 1

    for r in range(n):
        d_mean += dist[r].value
    d_mean /= n
    if d_mean < TOL:
        d_mean = 1.0

    # Weighted design matrix, written directly in Fortran order (lda = n); QR first, SVD fallback
    fill_weighted(lib, B, dist, n, theta, d_mean, Af, Bw)
    info = c_dgels(Af, Bw, <int> n, <int> p)
    if info != 0:
        fill_weighted(lib, B, dist, n, theta, d_mean, Af, Bw)
        info = c_dgelss(Af, Bw, <int> n, <int> p)
    if info != 0:
        for j in range(p):
            C[j] = NAN
        return 2

    for j in range(p):
        C[j] = Bw[j]
    return 0


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
cdef double simplex_one(const double[:, ::1] lib,
                        const double[::1] B,
                        const Py_ssize_t[::1] rows,
                        const double* prd,
                        Py_ssize_t center,
                        int window,
                        int Tp,
                        Py_ssize_t knn,
                        IndexedElement* dist,
                        ) noexcept nogil:
    """Simplex projection (Sugihara & May 1990) with knn nearest neighbours (knn <= 0 -> d + 1)."""
    cdef:
        Py_ssize_t d = lib.shape[1]
        Py_ssize_t n, r
        double d_min, w, W_sum = 0.0, res = 0.0
        Py_ssize_t K = knn if knn > 0 else d + 1

    n = find_knn(lib, B, rows, prd, center, window, Tp, K, dist)
    if n == 0:
        return NAN

    d_min = dist[0].value
    for r in range(n):
        if d_min < TOL:
            w = 1.0 if dist[r].value < TOL else 0.0
        else:
            w = exp(-dist[r].value / d_min)
        W_sum += w
        res   += w * B[dist[r].index]

    if W_sum < TOL:
        return NAN
    return res / W_sum


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
cdef void smap_batch(const double[:, ::1] lib,
                     const double[::1] B,
                     const Py_ssize_t[::1] rows,
                     const double[:, ::1] prds,
                     const Py_ssize_t[::1] centers,
                     int window,
                     int Tp,
                     double theta,
                     Py_ssize_t knn,
                     double[:, ::1] out,
                     ) noexcept nogil:
    """S-Map coefficients for many prediction points (parallel over points when built with OpenMP)."""
    cdef:
        Py_ssize_t L = rows.shape[0], p = lib.shape[1] + 1
        Py_ssize_t m = prds.shape[0], k, j
        IndexedElement* dist
        double* Af
        double* Bw

    for k in prange(m, schedule='dynamic'):
        dist = <IndexedElement*> malloc((L if L > 0 else 1) * sizeof(IndexedElement))
        Af   = <double*> malloc((L * p if L > 0 else 1) * sizeof(double))
        Bw   = <double*> malloc((L if L > p else p) * sizeof(double))
        if dist == NULL or Af == NULL or Bw == NULL:
            for j in range(p):
                out[k, j] = NAN
        else:
            smap_one(lib, B, rows, &prds[k, 0], centers[k], window, Tp, theta, knn, dist, Af, Bw, &out[k, 0])
        free(dist)
        free(Af)
        free(Bw)


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.initializedcheck(False)
cdef void simplex_batch(const double[:, ::1] lib,
                        const double[::1] B,
                        const Py_ssize_t[::1] rows,
                        const double[:, ::1] prds,
                        const Py_ssize_t[::1] centers,
                        int window,
                        int Tp,
                        Py_ssize_t knn,
                        double[::1] out,
                        ) noexcept nogil:
    """Simplex predictions for many prediction points."""
    cdef:
        Py_ssize_t m = prds.shape[0], k
        Py_ssize_t K = knn if knn > 0 else lib.shape[1] + 1
        IndexedElement* dist

    for k in prange(m, schedule='static'):
        dist = <IndexedElement*> malloc(K * sizeof(IndexedElement))
        if dist == NULL:
            out[k] = NAN
        else:
            out[k] = simplex_one(lib, B, rows, &prds[k, 0], centers[k], window, Tp, knn, dist)
        free(dist)

# =================================================================================================================== #
#  Python entry points
# =================================================================================================================== #

def _check_rows(rows, Py_ssize_t N):
    """Library row indices -> sorted contiguous intp array (None = all rows). Duplicates are kept."""
    if rows is None:
        return np.arange(N, dtype=np.intp)
    rows = np.sort(np.asarray(rows, dtype=np.intp).ravel())
    if rows.size and (rows[0] < 0 or rows[rows.size - 1] >= N):
        raise IndexError("Library indices out of range.")
    return rows


def _smap_many(lib, B, rows, prds, centers, int window, int Tp, double theta, Py_ssize_t knn):
    prds    = _as_f64(np.atleast_2d(prds))
    centers = np.ascontiguousarray(centers, dtype=np.intp)
    rows    = _check_rows(rows, lib.shape[0])
    if prds.shape[1] != lib.shape[1]:
        raise ValueError("Prediction points must have the same dimension as LIB.")
    out = np.empty((prds.shape[0], lib.shape[1] + 1), dtype=np.float64)
    cdef:
        const double[:, ::1] lib_v = lib
        const double[::1] B_v = B
        const Py_ssize_t[::1] rows_v = rows
        const double[:, ::1] prd_v = prds
        const Py_ssize_t[::1] cen_v = centers
        double[:, ::1] out_v = out
    with nogil:
        smap_batch(lib_v, B_v, rows_v, prd_v, cen_v, window, Tp, theta, knn, out_v)
    return out


def _simplex_many(lib, B, rows, prds, centers, int window, int Tp, Py_ssize_t knn):
    prds    = _as_f64(np.atleast_2d(prds))
    centers = np.ascontiguousarray(centers, dtype=np.intp)
    rows    = _check_rows(rows, lib.shape[0])
    if prds.shape[1] != lib.shape[1]:
        raise ValueError("Prediction points must have the same dimension as LIB.")
    out = np.empty(prds.shape[0], dtype=np.float64)
    cdef:
        const double[:, ::1] lib_v = lib
        const double[::1] B_v = B
        const Py_ssize_t[::1] rows_v = rows
        const double[:, ::1] prd_v = prds
        const Py_ssize_t[::1] cen_v = centers
        double[::1] out_v = out
    with nogil:
        simplex_batch(lib_v, B_v, rows_v, prd_v, cen_v, window, Tp, knn, out_v)
    return out
