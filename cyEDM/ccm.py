import warnings
import numpy as np

from ._core  import _simplex_many
from ._utils import _crossmap_inputs, _pearson
from .edm    import Embed

__all__ = ["CrossMap", "CCM"]


def CrossMap(manifold : np.ndarray,
             target   : np.ndarray,
             lib      = None,
             pred     = None,
             Tp       : int = 0,
             knn      : int = 0,
             theiler  : int = 0,
             ):
    """
    Cross-map `target` from the shadow manifold `manifold` with simplex projection, using any library you choose.
    This is the building block for CCM and for custom library designs (e.g. nested libraries).

    manifold : (N, d) state-space reconstruction (e.g. Embed(effect, E, tau)); 1-D input is treated as d = 1.
    target   : (N,) series to estimate; row t of the manifold is paired with target[t + Tp] (Tp may be negative).
    lib      : time indices allowed as neighbours (None = all). Repeated indices count more than once (bootstrap).
    pred     : time indices to predict (None = every usable row).
    knn      : neighbours (0 = d + 1).
    theiler  : exclude neighbours whose time (or target time) is within `theiler` steps of the predicted time
               (0 = exclude only the point itself; -1 = no exclusion, which leaks the answer when Tp = 0).

    Returns (rho, predictions, observed): Pearson rho and the arrays for the `pred` rows.
    """
    manifold, B, usable = _crossmap_inputs(manifold, target, Tp)
    N    = manifold.shape[0]
    pred = usable if pred is None else np.asarray(pred, dtype=np.intp).ravel()
    if pred.size and (pred.min() < 0 or pred.max() >= N):
        raise IndexError("Prediction indices out of range.")
    predictions = _simplex_many(manifold, B, lib, manifold[pred], pred, theiler, Tp, knn)
    observed    = B[pred]
    return _pearson(observed, predictions), predictions, observed


def CCM(cause      : np.ndarray,
        effect     : np.ndarray,
        E          : int  = 2,
        tau        : int  = 1,
        Tp         : int  = 0,
        lib_sizes  = None,
        n_samples  : int  = 100,
        sampling   : str  = "random",
        replace    : bool = False,
        pred       = None,
        knn        : int  = 0,
        theiler    : int  = 0,
        seed       : int  = -1,
        return_libraries : bool = False,
        ) -> dict:
    """
    Convergent cross mapping (Sugihara et al. 2012): does `cause` drive `effect`?

    The shadow manifold of `effect` is used to estimate `cause` ("effect xmap cause"). If cause -> effect, the
    effect's manifold carries information about the cause, and the cross-map skill rho rises and converges as
    the library grows.

    cause, effect : (N,) series. `effect` may also be an (N, k) array, used directly as the manifold
                    (multivariate or pre-built embedding; E and tau are then ignored).
    E, tau     : embedding of `effect`.
    Tp         : cross-map lag; row t estimates cause[t + Tp]. Scan Tp over negative and positive values for
                 the extended-CCM lag test (Ye et al. 2015).
    lib_sizes  : int n         - n evenly spaced sizes from d + 2 to all usable rows (rounded down; duplicates
                                 removed, so very small series can give fewer than n sizes). With n = 1 the
                                 single size is d + 2.
                 sequence      - the library sizes themselves, e.g. [10, 50, 200]. For one size, pass [500].
                 None          - same as 10.
    n_samples  : random libraries per size.
    sampling   : "random"     - independent random library for every size and sample
                 "nested"     - each sample draws one random ordering; libraries are its prefixes, so
                                L1 subset L2 subset ... (smoother curves, paired comparisons across sizes)
                 "contiguous" - a random block of consecutive usable time points
    replace    : sample library points with replacement (bootstrap; not used for "contiguous").
    pred       : time indices to predict (None = every usable row).
    knn        : neighbours (0 = d + 1).
    theiler    : exclusion window around each predicted time (0 = exclude itself).
    seed       : random seed (-1 = random).
    return_libraries : also return the library indices used, libraries[i][s] for size i and sample s.

    Returns a dict with
        "lib_sizes" : (n_sizes,) library sizes
        "rho"       : (n_sizes, n_samples) cross-map skill per library
        "rho_mean"  : (n_sizes,) mean over samples
        "libraries" : only if return_libraries
    """
    cause  = np.asarray(cause, dtype=np.float64).ravel()
    effect = np.asarray(effect, dtype=np.float64)
    manifold = Embed(effect, E, tau) if effect.ndim == 1 else effect
    manifold, B, usable = _crossmap_inputs(manifold, cause, Tp)
    N, d     = manifold.shape
    n_usable = len(usable)
    K        = knn if knn > 0 else d + 1
    rng      = np.random.default_rng(seed if seed >= 0 else None)

    if sampling not in ("random", "nested", "contiguous"):
        raise ValueError('sampling must be "random", "nested" or "contiguous".')
    if n_usable <= K:
        raise ValueError(f"Only {n_usable} usable time points; need more than knn = {K}.")

    if lib_sizes is None:
        lib_sizes = 10
    if isinstance(lib_sizes, (int, np.integer)) and not isinstance(lib_sizes, (bool, np.bool_)):
        n_sizes = int(lib_sizes)
        if n_sizes < 1:
            raise ValueError("An integer lib_sizes is the number of sizes and must be >= 1.")
        lib_sizes = np.linspace(min(d + 2, n_usable), n_usable, n_sizes)
    elif np.ndim(lib_sizes) == 0:
        raise TypeError("lib_sizes must be an int (number of sizes) or a sequence of library sizes.")
    lib_sizes = np.unique(np.asarray(lib_sizes, dtype=np.intp))
    lib_sizes = lib_sizes[lib_sizes > 0]
    cap = n_usable if (sampling == "contiguous" or not replace) else np.iinfo(np.intp).max
    if (lib_sizes > cap).any():
        warnings.warn(f"Library sizes above the {n_usable} usable points were clipped.")
        lib_sizes = np.unique(np.minimum(lib_sizes, cap))

    pred_idx = usable if pred is None else np.asarray(pred, dtype=np.intp).ravel()
    prds     = manifold[pred_idx]
    observed = B[pred_idx]

    rho       = np.full((len(lib_sizes), n_samples), np.nan)
    libraries = [[None] * n_samples for _ in lib_sizes] if return_libraries else None
    L_max     = int(lib_sizes[-1])

    for s in range(n_samples):
        if sampling == "nested":
            order = rng.choice(usable, size=L_max, replace=replace)
        for i, Ls in enumerate(lib_sizes):
            if sampling == "random":
                lib_idx = rng.choice(usable, size=Ls, replace=replace)
            elif sampling == "nested":
                lib_idx = order[:Ls]
            else:
                start   = rng.integers(0, n_usable - Ls + 1)
                lib_idx = usable[start:start + Ls]
            predictions = _simplex_many(manifold, B, lib_idx, prds, pred_idx, theiler, Tp, knn)
            rho[i, s] = _pearson(observed, predictions)
            if return_libraries:
                libraries[i][s] = np.sort(lib_idx)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rho_mean = np.nanmean(rho, axis=1)
    out = {"lib_sizes": lib_sizes, "rho": rho, "rho_mean": rho_mean}
    if return_libraries:
        out["libraries"] = libraries
    return out
