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

    def steps(mode, runId, nSteps=3, cells=(0, 1, 2), amounts=None):
        for step in range(nSteps):
            commMtrx = pd.DataFrame({"A": [float(amounts[c] if amounts else c) for c in cells]}, index=list(cells))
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


class SeedEngine(Engine):
    def __init__(self, path):
        super().__init__(path)
        self.starts = []

    def writeDbrToJsonString(self):
        return f"result {self.last}"

    def startFromDbrJsonString(self, dbr):
        self.starts.append(dbr)


@pytest.mark.parametrize("mode", ["sia", "sop", "shp"])
def test_new_cell_starts_from_a_cell_with_the_same_input(run, monkeypatch, mode):
    """The first cell with an input solves it; a later new cell with the same input starts from that result."""
    monkeypatch.setattr(sys.modules["xgems"], "ChemicalEngine", SeedEngine)
    engines = run(mode, "seed1", nSteps=2, cells=(0, 1, 2, 3, 4), amounts={0: 5, 1: 5, 2: 7, 3: 5, 4: 7})
    assert [e.starts for e in engines] == [[], ["result 5.0"], [], ["result 5.0"], ["result 7.0"]]


@pytest.mark.parametrize("mode", [None, "aia"])
def test_cold_mode_does_not_seed(run, monkeypatch, mode):
    monkeypatch.setattr(sys.modules["xgems"], "ChemicalEngine", SeedEngine)
    engines = run(mode, "seed2", nSteps=2)
    assert all(e.starts == [] for e in engines)


def test_results_of_another_mode_are_not_used(run, monkeypatch):
    monkeypatch.setattr(sys.modules["xgems"], "ChemicalEngine", SeedEngine)
    run("sia", "seed3", nSteps=1, cells=(0,), amounts={0: 5})
    engines = run("sop", "seed3", nSteps=1, cells=(1,), amounts={1: 5})
    assert engines[-1].starts == []

