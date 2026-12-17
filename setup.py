"""
Build script for the compiled part of cyEDM (cyEDM._core).

OpenMP is used when the compiler supports it (parallel over prediction points); otherwise the package is built
without it and runs single-threaded with identical results. Set CYEDM_NO_OPENMP=1 to force a build without it.
"""
import os
import sys
import tempfile

import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, setup
from setuptools._distutils.ccompiler import new_compiler
from setuptools._distutils.sysconfig import customize_compiler


def openmp_flags():
    """Return (compile_args, link_args) for OpenMP, or ([], []) if the compiler cannot use it."""
    if os.environ.get("CYEDM_NO_OPENMP"):
        return [], []
    if sys.platform == "win32":
        candidates = [(["/openmp"], [])]
    elif sys.platform == "darwin":                       # Apple clang needs libomp (e.g. `brew install libomp`)
        candidates = [(["-Xpreprocessor", "-fopenmp"], ["-lomp"]), (["-fopenmp"], ["-fopenmp"])]
    else:
        candidates = [(["-fopenmp"], ["-fopenmp"])]

    test = "#include <omp.h>\nint main(void) { return omp_get_max_threads() > 0 ? 0 : 1; }\n"
    for cflags, lflags in candidates:
        compiler = new_compiler()
        customize_compiler(compiler)
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "omp_test.c")
            with open(src, "w") as f:
                f.write(test)
            try:
                objs = compiler.compile([src], output_dir=tmp, extra_postargs=cflags)
                compiler.link_executable(objs, os.path.join(tmp, "omp_test"), extra_postargs=lflags)
                return cflags, lflags
            except Exception:
                continue
    print("cyEDM: OpenMP not available, building single-threaded.")
    return [], []


omp_compile, omp_link = openmp_flags()
opt = ["/O2"] if sys.platform == "win32" else ["-O3"]

extensions = [
    Extension(
        "cyEDM._core",
        ["cyEDM/_core.pyx"],
        include_dirs=[np.get_include()],
        extra_compile_args=opt + omp_compile,
        extra_link_args=omp_link,
        language="c++",
    )
]

setup(
    ext_modules=cythonize(extensions, compiler_directives={"language_level": "3"}),
    version='0.1.1',
    author='Yong-Jin Huang',
)
