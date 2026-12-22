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



class CopyEngine(SeedEngine):
    """An xGEMS that can copy an engine: ChemicalEngine(other) is a copy of other."""

    def __init__(self, path):
        if isinstance(path, CopyEngine):
            super().__init__(None)
            self.mode, self.last, self.copyOf = path.mode, path.last, path.last
        else:
            super().__init__(path)
            self.copyOf = None

    def __copy__(self):
        return CopyEngine(self)


@pytest.mark.parametrize("mode", ["sia", "shp"])
def test_new_cell_is_a_copy_of_a_cell_with_the_same_input(run, monkeypatch, mode):
    """With an xGEMS that can copy, a new cell gets a copy of the engine that first solved its input; no DBR text."""
    monkeypatch.setattr(sys.modules["xgems"], "ChemicalEngine", CopyEngine)
    run(mode, "copy1", nSteps=2, cells=(0, 1, 2, 3, 4), amounts={0: 5, 1: 5, 2: 7, 3: 5, 4: 7})
    cells = {e.cells[0]: e for e in CopyEngine.made if e.cells}
    assert sorted(cells) == [5, 7]
    users = [e for e in CopyEngine.made if e.cells]
    assert [(e.copyOf, len(e.cells)) for e in users] == [(None, 2), (5.0, 2), (None, 2), (5.0, 2), (7.0, 2)]
    assert all(e.starts == [] and e.mode == mode for e in users)


@pytest.mark.parametrize("mode", [None, "aia"])
def test_cold_mode_does_not_copy(run, monkeypatch, mode):
    monkeypatch.setattr(sys.modules["xgems"], "ChemicalEngine", CopyEngine)
    engines = run(mode, "copy2", nSteps=2)
    assert len(engines) == 1 and engines[0].copyOf is None


def test_sop_starts_from_the_dbr_text(run, monkeypatch):
    monkeypatch.setattr(sys.modules["xgems"], "ChemicalEngine", CopyEngine)
    run("sop", "copy4", nSteps=1, cells=(0, 1), amounts={0: 5, 1: 5})
    solved = [e for e in CopyEngine.made if e.cells]
    assert [(e.copyOf, e.starts) for e in solved] == [(None, []), (None, ["result 5.0"])]


def test_copies_of_another_mode_are_not_used(run, monkeypatch):
    monkeypatch.setattr(sys.modules["xgems"], "ChemicalEngine", CopyEngine)
    run("sia", "copy3", nSteps=1, cells=(0,), amounts={0: 5})
    engines = run("shp", "copy3", nSteps=1, cells=(1,), amounts={1: 5})
    solved = [e for e in engines if e.cells]
    assert solved[-1].mode == "shp" and solved[-1].copyOf is None
