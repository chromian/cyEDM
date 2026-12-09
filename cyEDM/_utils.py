"""cyEDM._utils: small Python helpers shared by the public modules."""
import numpy as np

TOL = 1e-12   # tolerance for zero comparison


def _as_f64(x):
    return np.ascontiguousarray(x, dtype=np.float64)


def _library(LIB, target, Tp):
    """Split LIB (L, d) into feature rows lib = LIB[:L-Tp] and targets B = LIB[Tp:, target]. Nothing is modified."""
    LIB = _as_f64(LIB)
    if LIB.ndim != 2:
        raise ValueError("LIB must be a 2-D array of shape (L, d).")
    if Tp < 0 or Tp >= LIB.shape[0]:
        raise ValueError("Tp must satisfy 0 <= Tp < LIB.shape[0].")
    L_cy = LIB.shape[0] - Tp
    lib = LIB[:L_cy]                                          # C-contiguous row slice (read-only use)
    B   = np.array(LIB[Tp:, target], dtype=np.float64)        # always an independent copy
    return lib, B


def _shift_target(target, Tp, N):
    """B[t] = target[t + Tp] where 0 <= t + Tp < N, else NaN (Tp may be negative)."""
    B = np.full(N, np.nan)
    if Tp >= 0:
        B[:N - Tp] = target[Tp:]
    else:
        B[-Tp:] = target[:N + Tp]
    return B


def _crossmap_inputs(manifold, target, Tp):
    manifold = _as_f64(manifold)
    if manifold.ndim == 1:
        manifold = manifold[:, None]
    target = np.asarray(target, dtype=np.float64).ravel()
    N = manifold.shape[0]
    if len(target) != N:
        raise ValueError("manifold and target must have the same number of time points.")
    if abs(Tp) >= N:
        raise ValueError("|Tp| must be smaller than the series length.")
    B = _shift_target(target, Tp, N)
    usable = np.where(np.isfinite(manifold).all(axis=1) & np.isfinite(B))[0]
    return manifold, B, usable


def _sample_points(candidates, sample, rng):
    n = len(candidates)
    if n == 0:
        return candidates
    k = sample if sample > 0 else max(2, int(0.2 * n))
    k = min(k, n)
    return np.sort(rng.choice(candidates, size=k, replace=False))


def _interval(iv, N, name):
    b, e = int(iv[0]), int(iv[1])
    if not 0 <= b <= e < N:
        raise ValueError(f"{name} [{b}, {e}] must satisfy 0 <= begin <= end < {N}.")
    return b, e


def _pearson(actual, predicted):
    ok = np.isfinite(actual) & np.isfinite(predicted)
    if ok.sum() < 2:
        return np.nan
    a, p = actual[ok], predicted[ok]
    if np.std(a) <= TOL or np.std(p) <= TOL:
        return np.nan
    return float(np.corrcoef(a, p)[0, 1])


def _skill(observed, predicted):
    """(rho, rmse, mae) over the rows where both are finite."""
    ok = np.isfinite(observed) & np.isfinite(predicted)
    if ok.sum() == 0:
        return np.nan, np.nan, np.nan
    err = predicted[ok] - observed[ok]
    return _pearson(observed, predicted), float(np.sqrt(np.mean(err * err))), float(np.mean(np.abs(err)))
