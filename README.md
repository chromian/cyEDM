# cyEDM

A fast Cython toolbox for empirical dynamic modelling (EDM): delay embedding, simplex projection, S-Map,
embedding-dimension and nonlinearity tests, convergent cross mapping (CCM) and Nested-Library Analysis (NLA).

- **Fast:** all neighbour searches and local fits run in compiled code without the GIL, in parallel over
  prediction points (OpenMP).
- **Self-contained:** depends only on NumPy and SciPy; no pyEDM/cppEDM required.
- **NaN-aware:** time points whose delay vector or target contains NaN are skipped automatically.

## Installation (from source)

Requirements: Python ≥ 3.9 and a C++ compiler. NumPy, SciPy and Cython are installed automatically.

```bash
git clone https://github.com/chromian/cyEDM.git
cd cyEDM
pip install .
```

Use `pip install -e .` instead if you want to edit the code.

OpenMP is used automatically when the compiler supports it; otherwise cyEDM is built single-threaded with
identical results. On macOS, install `libomp` first (`brew install libomp`) to enable it. Set `CYEDM_NO_OPENMP=1`
to force a single-threaded build.

**Google Colab:** run `!pip install -q git+https://github.com/chromian/cyEDM.git` in a cell.

## Functions

| Module | Function | Purpose |
|---|---|---|
| `edm` | `Embed` | Delay-coordinate embedding |
| | `SimplexProjection` | Nearest-neighbour forecast |
| | `SMapCoefficients` | Local linear (S-Map) fit |
| | `PredictDimension` | Embedding-dimension test (simplex) |
| | `PredictNonlinear` | Nonlinearity test (S-Map θ) |
| `ccm` | `CrossMap` | Cross mapping with any library |
| | `CCM` | Convergent cross mapping |
| `methods` | `NestedLibraryAnalysis` | Parameter transfer across nested library intervals |

All functions are importable from the top level, e.g. `from cyEDM import CCM`. Each function's docstring
describes its arguments and return values (`help(cyEDM.CCM)`).

## Quick example

```python
import numpy as np
from cyEDM import CCM

# Coupled logistic maps: x drives y strongly, y drives x weakly
x, y = np.empty(1000), np.empty(1000)
x[0], y[0] = 0.4, 0.2
for t in range(999):
    x[t + 1] = x[t] * (3.8 - 3.8 * x[t] - 0.02 * y[t])
    y[t + 1] = y[t] * (3.5 - 3.5 * y[t] - 0.1 * x[t])

res = CCM(cause=x, effect=y, E=2, lib_sizes=[10, 50, 200, 800], n_samples=50, seed=1)
print(res["lib_sizes"], res["rho_mean"])   # rho rises and converges -> evidence that x drives y
```

## Package layout

```
cyEDM/
├── _core.pyx     # compiled kernels: neighbour search, simplex/S-Map, LAPACK solvers
├── _utils.py     # internal helpers
├── edm.py        # standard EDM methods
├── ccm.py        # cross mapping and CCM
└── methods.py    # Nested-Library Analysis
examples/         # (to be added)
```

## License

BSD 3-Clause. See [LICENSE](LICENSE).
