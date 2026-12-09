"""cyEDM.edm: standard empirical dynamic modelling methods."""
import numpy as np

from ._core  import _smap_many, _simplex_many
from ._utils import _as_f64, _library, _pearson, _sample_points

__all__ = ["Embed", "SimplexProjection", "SMapCoefficients", "PredictDimension", "PredictNonlinear"]


def Embed(series : np.ndarray,
          dim    : int = 1,
          tau    : int = 1,
          ) -> np.ndarray:
    """
    Takens delay embedding. Row t = [x_t, x_{t-tau}, ..., x_{t-(dim-1)*tau}]; rows without a full history are NaN.
    """
    series = np.asarray(series, dtype=np.float64).ravel()
    if dim < 1 or tau < 1:
        raise ValueError("dim and tau must be >= 1.")
    L = len(series)
    embedded = np.full((L, dim), np.nan, dtype=np.float64)
    for k in range(dim):
        delay = k * tau
        if delay == 0:
            embedded[:, k] = series
        elif delay < L:
            embedded[delay:, k] = series[:-delay]
    return embedded


def SimplexProjection(LIB     : np.ndarray,
                      PRD     : np.ndarray,
                      target  : int = 0,
                      Tp      : int = 1,
                      knn     : int = 0,
                      center  : int = -1,
                      theiler : int = -1,
                      ) -> float:
    """
    Simplex prediction of LIB[t+Tp, target] at PRD (knn = 0 -> d + 1 neighbours).
    If PRD is itself a row of LIB, pass its index as `center` with theiler >= 0 to avoid a self-match.
    """
    lib, B = _library(LIB, target, Tp)
    window = theiler if center >= 0 else -1
    return float(_simplex_many(lib, B, None, PRD, [center], window, Tp, knn)[0])


def SMapCoefficients(LIB     : np.ndarray,
                     PRD     : np.ndarray,
                     target  : int   = 0,
                     theta   : float = 0.5,
                     Tp      : int   = 1,
                     knn     : int   = 0,
                     center  : int   = -1,
                     theiler : int   = -1,
                     ) -> np.ndarray:
    """
    S-Map coefficients [c_0, c_1, ..., c_d] for predicting LIB[t+Tp, target] from LIB[t, :] around PRD.

    LIB     : (L, d) library. Rows containing NaN (or whose target is NaN) are skipped. LIB is not modified.
    PRD     : (d,) prediction point.
    knn     : number of nearest neighbours used in the fit (0 = all usable rows).
    center  : time index of PRD inside LIB (only needed for the exclusion window).
    theiler : exclude library rows whose state or target time lies within `theiler` steps of `center`
              (-1 = no exclusion).
    Returns NaNs when the fit is not possible.
    """
    lib, B = _library(LIB, target, Tp)
    window = theiler if center >= 0 else -1
    return _smap_many(lib, B, None, PRD, [center], window, Tp, theta, knn)[0]


def PredictDimension(series  : np.ndarray,
                     dims    : list = [1, 2, 3, 4, 5, 6, 7, 8],
                     tau     : int  = 1,
                     sample  : int  = 0,
                     Tp      : int  = 1,
                     knn     : int  = 0,
                     seed    : int  = -1,
                     theiler : int  = 0,
                     ) -> np.ndarray:
    """
    Simplex-projection embedding-dimension test: out-of-sample Pearson rho for each embedding dimension.

    The prediction points are sampled once (from rows that are valid at the largest dimension) and reused
    for every dimension, so the rho values are directly comparable. Sampled points are removed from the library.

    Returns a (2, len(dims)) array: row 0 = dimension, row 1 = rho.
    """
    series = np.asarray(series, dtype=np.float64).ravel()
    dims   = [int(d) for d in dims]
    rng    = np.random.default_rng(seed if seed >= 0 else None)
    L      = len(series)
    RHO    = np.full(len(dims), np.nan)
    if Tp < 0 or Tp >= L:
        raise ValueError("Tp must satisfy 0 <= Tp < len(series).")

    L_cy   = L - Tp
    B      = np.array(series[Tp:], dtype=np.float64)
    E_max  = Embed(series, max(dims), tau)[:L_cy]
    usable = np.where(np.isfinite(E_max).all(axis=1) & np.isfinite(B))[0]
    idx    = _sample_points(usable, sample, rng)
    if len(idx) < 2:
        return np.array([dims, RHO])

    rows      = np.setdiff1d(np.arange(L_cy), idx)               # held-out points are not in the library
    actuals   = B[idx]

    for i, d in enumerate(dims):
        lib  = _as_f64(Embed(series, d, tau)[:L_cy])
        pred = _simplex_many(lib, B, rows, lib[idx], idx, theiler, Tp, knn)
        RHO[i] = _pearson(actuals, pred)

    return np.array([dims, RHO])


def PredictNonlinear(LIB     : np.ndarray,
                     thetas  : list = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1, 1.5, 2, 3, 4],
                     sample  : int  = 0,
                     target  : int  = 0,
                     Tp      : int  = 1,
                     knn     : int  = 0,
                     seed    : int  = -1,
                     theiler : int  = 0,
                     ) -> np.ndarray:
    """
    S-Map nonlinearity test: out-of-sample Pearson rho as a function of theta.

    A random `sample` of prediction points (0 = 20 % of usable rows) is held out of the library; the same points
    are used for every theta. `theiler` additionally removes library rows within that many steps of each
    prediction point (0 = only the point itself and the row whose target is that point).

    Returns a (2, len(thetas)) array: row 0 = theta, row 1 = rho.
    """
    lib, B = _library(LIB, target, Tp)
    rng    = np.random.default_rng(seed if seed >= 0 else None)

    usable = np.where(np.isfinite(lib).all(axis=1) & np.isfinite(B))[0]
    idx    = _sample_points(usable, sample, rng)
    thetas = [float(t) for t in thetas]
    RHO    = np.full(len(thetas), np.nan)
    if len(idx) < 2:
        return np.array([thetas, RHO])

    rows        = np.setdiff1d(np.arange(lib.shape[0]), idx)       # held-out points are not in the library
    prds        = lib[idx]
    actuals     = B[idx]
    design      = np.column_stack([np.ones(len(idx)), prds])

    for i, th in enumerate(thetas):
        C    = _smap_many(lib, B, rows, prds, idx, theiler, Tp, th, knn)
        pred = np.sum(C * design, axis=1)
        RHO[i] = _pearson(actuals, pred)

    return np.array([thetas, RHO])
