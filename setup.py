# The project metadata are in pyproject.toml: this file only declares the compiled extensions.
import sys
from pathlib import Path

from pybind11.setup_helpers import ParallelCompile, Pybind11Extension, build_ext
from setuptools import Extension, setup

ParallelCompile("NPY_NUM_BUILD_JOBS").install()   # GEMS3K has ~50 source files

# ORCHESTRA C++ solver of H. Meeussen (Apache 2.0, see pycte/orchestra_src/NOTICE.txt), built as pycte.PyORCHESTRA.
# optional: without a C++ compiler (no wheel for the platform), pycte installs without ORCHESTRA
ORCHESTRA_SRC = Path("pycte") / "orchestra_src"
sources = sorted(p.as_posix() for p in ORCHESTRA_SRC.glob("*.cpp"))  # sorted: reproducible builds

# GEMS3K (LGPL 3) and xGEMS (GPL 3) of the GEMS team, without ThermoFun (see pycte/gems_src/NOTICE.txt), built as
# pycte.PyxGEMS. The sources are git submodules in extern/, each at a release tag (git submodule update --init).
# Eigen and spdlog (with its bundled fmt) are header-only: no DLL, nothing to conflict with.
# optional, as ORCHESTRA
EXTERN = Path("extern")
GEMS_DIRS = (EXTERN / "GEMS3K" / "GEMS3K", EXTERN / "xGEMS" / "xGEMS", EXTERN / "xGEMS" / "python" / "src" / "xgems")
gemsSources = sorted(p.as_posix() for d in GEMS_DIRS for p in d.glob("*.cpp"))
# Optima (gemshub fork) compiled into the same module: the solver modes aop, sop, hop and shp
OPTIMA_SRC = EXTERN / "optima"
optimaSources = sorted(p.as_posix() for p in (OPTIMA_SRC / "Optima").glob("*.cpp"))
gemsMacros = [("NODEARRAYLEVEL", None), ("IPMGEMPLUGIN", None), ("NO_THERMOFUN", None), ("NOMINMAX", None),
              ("_CRT_SECURE_NO_WARNINGS", None)] + ([("USE_OPTIMA_SOLVER", None)] if optimaSources else [])
if not gemsSources:
    print("pycte: extern/ is empty (run: git submodule update --init), pycte.PyxGEMS is not built", file=sys.stderr)
gemsArgs = ["/utf-8"] if sys.platform == "win32" else ["-Wno-deprecated", "-Wno-ignored-attributes"]

# reader of the PhreeqC selected output (C code of pycte, pycte/phreeqc_src), built as pycte._phreeqcRow: a row in one
# call instead of one ctypes call per column (same values). optional, as ORCHESTRA: without it, the Python loop
PHREEQC_SRC = Path("pycte") / "phreeqc_src"

# float64 values written as repr writes them (C code of pycte, pycte/text_src), built as pycte._floatText: the text
# files (outputs, inputTransport.txt of COMSOL) and the PhreeqC scripts, same characters, faster. optional, as
# ORCHESTRA: without it, the Python formatting
TEXT_SRC = Path("pycte") / "text_src"

gemsExtensions = [
    Pybind11Extension(
        "pycte.PyxGEMS",
        gemsSources + optimaSources,
        include_dirs=[(EXTERN / "GEMS3K").as_posix(), (EXTERN / "GEMS3K" / "GEMS3K").as_posix(),
                      (EXTERN / "xGEMS").as_posix(), OPTIMA_SRC.as_posix(), (EXTERN / "include").as_posix(),
                      (EXTERN / "include" / "eigen3").as_posix(),
                      (EXTERN / "spdlog" / "include").as_posix()],
        define_macros=gemsMacros,
        extra_compile_args=gemsArgs,
        cxx_std=20,
        optional=True,
    ),
] if gemsSources else []

setup(
    ext_modules=[
        Pybind11Extension(
            "pycte.PyORCHESTRA",
            sources,
            include_dirs=[ORCHESTRA_SRC.as_posix()],
            optional=True,
        ),
        Extension(
            "pycte._phreeqcRow",
            [(PHREEQC_SRC / "phreeqcRow.c").as_posix()],
            optional=True,
        ),
        Extension(
            "pycte._floatText",
            [(TEXT_SRC / "floatText.c").as_posix()],
            include_dirs=[TEXT_SRC.as_posix()],
            optional=True,
        ),
    ] + gemsExtensions,
    cmdclass={"build_ext": build_ext},
)
