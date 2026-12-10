"""GEMS engines are kept between time steps: one engine for a cold mode, one per cell for a warm mode.
A fake xGEMS records which engine solves which cell."""
import sys
import types

import numpy as np
import pandas as pd
import pytest

gems = pytest.importorskip("pycte.Source.gems")


class Engine:
    made = []

    def __init__(self, path):
        self.mode, self.cells = None, []
        Engine.made.append(self)

    def setSolverMode(self, mode):
        self.mode = mode

    def numSpecies(self):
        return 1

    def speciesName(self, i):
        return "A"

    def equilibrate(self, T, P, b):
        self.cells.append(int(b[0]))
        self.last = b[0]
        return 2

    def speciesAmounts(self):
        return np.array([self.last], dtype=np.float64)

    def pressure(self):
        return 101325.0

    def temperature(self):
        return 298.15

    def numIterations(self):
        return 1


@pytest.fixture
def run(tmp_path, monkeypatch):
    fake = types.ModuleType("xgems")
    fake.ChemicalEngine = Engine
    monkeypatch.setitem(sys.modules, "xgems", fake)
    (tmp_path / "dat.lst").write_text('-j "dch.json"')
    Engine.made = []

    def steps(mode, runId, nSteps=3, cells=(0, 1, 2)):
        for step in range(nSteps):
            commMtrx = pd.DataFrame({"A": [float(c) for c in cells]}, index=list(cells))
            centralDict = {"gemsEnginePath": tmp_path / "dat.lst", "xGEMSSolverMode": mode, "xGEMSRunId": runId,
                           "crossDependencies": {"speciation": {"total": [], "quantity": {}, "output": []}},
                           "MultiCompoundTransport": False, "gemsSpecies": ["A"], "independentComponents": ["A"],
                           "primToSecSpecies": {"A": {"A": 1.0}}, "lStep": step + 1, "commMtrx": commMtrx}
            gems.speciation_xGEMS(centralDict, commMtrx)
        return Engine.made

    return steps


@pytest.mark.parametrize("mode", [None, "aia", "aop", "hop"])
def test_cold_mode_keeps_one_engine(run, mode):
    engines = run(mode, "run1")
    assert len(engines) == 1
    assert engines[0].mode == mode
    assert engines[0].cells == [0, 1, 2] * 3


@pytest.mark.parametrize("mode", ["sia", "sop", "shp"])
def test_warm_mode_keeps_one_engine_per_cell(run, mode):
    engines = run(mode, "run1")
    assert [e.cells for e in engines] == [[0] * 3, [1] * 3, [2] * 3]
    assert all(e.mode == mode for e in engines)


def test_a_new_run_makes_new_engines(run):
    run("sia", "run1")
    assert len(run("sia", "run2")) == 6


def test_solver_mode_keyword():
    from pycte.Source import keywordValidation
    assert keywordValidation.errorsOf("xGEMSSolverMode", "sia") == []
    assert keywordValidation.errorsOf("xGEMSSolverMode", None) == []
    assert keywordValidation.errorsOf("xGEMSSolverMode", "fast")
