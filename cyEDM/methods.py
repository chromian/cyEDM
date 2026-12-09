"""cyEDM.methods: Nested-Library Analysis."""
import warnings
import numpy as np

from ._core  import _smap_many, _simplex_many
from ._utils import _as_f64, _shift_target, _skill, _interval
from .edm    import Embed

__all__ = ["NestedLibraryAnalysis"]


def NestedLibraryAnalysis(series    : np.ndarray,
                          test      ,
                          libraries ,
                          Es        = range(1, 11),
                          thetas    = [0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1, 1.5, 2, 3, 4, 6, 8],
                          tau       : int = 1,
                          Tp        : int = 1,
                          knn       : int = 0,
                          theiler   : int = 0,
                          metric    : str = "rho",
                          ) -> dict:
    """
    Nested-Library Analysis.

    For a fixed test set and a sequence of nested library intervals L_1 ⊇ L_2 ⊇ ... ⊇ L_K:
      for k = 1..K
        1. E_opt_k     = best simplex E using library L_k, predicting the test set
        2. theta_opt_k = best S-Map theta (with E_opt_k) using library L_k, predicting the test set
        3. for every l >= k: S-Map forecast skill on the test set with (E_opt_k, theta_opt_k) and library L_l

    series    : (N,) time series (NaN allowed; affected points are skipped).
    test      : [begin, end] time indices (inclusive) of the prediction points; point t forecasts series[t + Tp].
                Its delay vector may use data before `begin`.
    libraries : [[L1b, L1e], [L2b, L2e], ...] inclusive time-index intervals, expected to be nested (shrinking).
                A library point t is used only if its whole delay vector and its target lie inside the interval
                (t - (E-1)*tau >= Lb and t + Tp <= Le), so each library uses only data from its own interval.
    Es        : candidate embedding dimensions for simplex.
    thetas    : candidate S-Map nonlinearity parameters.
    tau, Tp   : delay and forecast horizon.
    knn       : neighbours for S-Map (0 = whole library); simplex always uses E + 1.
    theiler   : exclusion window between test and library points (matters only if they overlap; 0 = exclude self,
                -1 = none).
    metric    : skill used to pick E_opt and theta_opt: "rho" (maximise), "rmse" or "mae" (minimise).

    Returns a dict
        "E_opt", "theta_opt"   : (K,) optimal parameters chosen with library k (NaN if no valid choice)
        "rho", "rmse", "mae"   : (K, K) S-Map skill; entry [k, l] uses (E_opt_k, theta_opt_k) and library l.
                                 Entries with l < k are NaN.
        "E_skill"              : (K, len(Es))    simplex skill (chosen metric) for each E, library k
        "theta_skill"          : (K, len(thetas)) S-Map skill (chosen metric) for each theta, E_opt_k, library k
        "Es", "thetas"         : the candidate grids
        "n_lib"                : (K, K) number of library points behind each [k, l] entry
        "n_test"               : number of test points that could be predicted
    """
    series = np.asarray(series, dtype=np.float64).ravel()
    N      = len(series)
    if metric not in ("rho", "rmse", "mae"):
        raise ValueError('metric must be "rho", "rmse" or "mae".')
    if tau < 1 or Tp < 0:
        raise ValueError("tau must be >= 1 and Tp >= 0.")
    Es     = [int(E) for E in Es]
    thetas = [float(t) for t in thetas]
    if not Es or not thetas or min(Es) < 1:
        raise ValueError("Es (all >= 1) and thetas must be non-empty.")

    tb, te = _interval(test, N, "test")
    libs   = [_interval(iv, N, f"library {k + 1}") for k, iv in enumerate(libraries)]
    K      = len(libs)
    if K == 0:
        raise ValueError("At least one library interval is required.")
    for k in range(1, K):
        if libs[k][0] < libs[k - 1][0] or libs[k][1] > libs[k - 1][1]:
            warnings.warn(f"Library {k + 1} {list(libs[k])} is not inside library {k} {list(libs[k - 1])}.")

    B         = _shift_target(series, Tp, N)                       # B[t] = series[t + Tp]
    test_rows = np.arange(tb, min(te, N - 1 - Tp) + 1, dtype=np.intp)
    observed  = B[test_rows]
    sel       = 0 if metric == "rho" else (1 if metric == "rmse" else 2)
    better    = (lambda a, b: a > b) if metric == "rho" else (lambda a, b: a < b)

    manifolds = {}
    def manifold(E):
        if E not in manifolds:
            manifolds[E] = _as_f64(Embed(series, E, tau))
        return manifolds[E]

    def lib_rows(k, E):
        Lb, Le = libs[k]
        return np.arange(Lb + (E - 1) * tau, Le - Tp + 1, dtype=np.intp)

    smap_cache = {}
    def smap_skill(E, theta, k):
        key = (E, theta, k)
        if key not in smap_cache:
            M    = manifold(E)
            rows = lib_rows(k, E)
            if len(test_rows) == 0 or len(rows) == 0:
                smap_cache[key] = (np.nan, np.nan, np.nan, len(rows))
            else:
                prds = M[test_rows]
                C    = _smap_many(M, B, rows, prds, test_rows, theiler, Tp, theta, knn)
                pred = C[:, 0] + np.sum(C[:, 1:] * prds, axis=1)
                smap_cache[key] = _skill(observed, pred) + (len(rows),)
        return smap_cache[key]

    def pick(scores):
        best = -1
        for i, s in enumerate(scores):
            if np.isfinite(s) and (best < 0 or better(s, scores[best])):
                best = i
        return best

    E_opt       = np.full(K, np.nan)
    theta_opt   = np.full(K, np.nan)
    E_skill     = np.full((K, len(Es)), np.nan)
    theta_skill = np.full((K, len(thetas)), np.nan)
    rho, rmse, mae = (np.full((K, K), np.nan) for _ in range(3))
    n_lib       = np.zeros((K, K), dtype=np.intp)

    for k in range(K):
        # 1. E_opt_k by simplex
        for i, E in enumerate(Es):
            rows = lib_rows(k, E)
            if len(test_rows) == 0 or len(rows) == 0:
                continue
            M    = manifold(E)
            pred = _simplex_many(M, B, rows, M[test_rows], test_rows, theiler, Tp, 0)
            E_skill[k, i] = _skill(observed, pred)[sel]
        iE = pick(E_skill[k])
        if iE < 0:
            continue
        E = Es[iE]
        E_opt[k] = E

        # 2. theta_opt_k by S-Map with E_opt_k
        for j, th in enumerate(thetas):
            theta_skill[k, j] = smap_skill(E, th, k)[sel]
        jT = pick(theta_skill[k])
        if jT < 0:
            continue
        th = thetas[jT]
        theta_opt[k] = th

        # 3. Skill of (E_opt_k, theta_opt_k) on every library l >= k
        for l in range(k, K):
            r, s, a, n = smap_skill(E, th, l)
            rho[k, l], rmse[k, l], mae[k, l], n_lib[k, l] = r, s, a, n

    return {"E_opt": E_opt, "theta_opt": theta_opt,
            "rho": rho, "rmse": rmse, "mae": mae,
            "E_skill": E_skill, "theta_skill": theta_skill,
            "Es": np.array(Es), "thetas": np.array(thetas),
            "n_lib": n_lib, "n_test": int(np.isfinite(observed).sum())}
