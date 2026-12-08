"""pycte interface to ORCHESTRA: speciation of commMtrx with PyORCHESTRA."""
import numpy as np
import time
import pandas as pd
import sys
import os
from pathlib import Path
import concurrent.futures
import contextlib
import functools
try:
    from .. import PyORCHESTRA
except ImportError:
    try:
        import PyORCHESTRA
        if not hasattr(getattr(PyORCHESTRA, 'ORCHESTRA', None), 'set_and_calculate_multi_2'):
            raise ImportError(f"{getattr(PyORCHESTRA, '__file__', 'PyORCHESTRA')} is not the ORCHESTRA solver of "
                              "H. Meeussen (no ORCHESTRA.set_and_calculate_multi_2) : the PyPI project PyORCHESTRA "
                              "is unrelated, pip uninstall PyORCHESTRA")
    except ImportError as err:
        raise ImportError("chemistryModule = 'ORCHESTRA' : this pycte installation has no compiled ORCHESTRA (no pycte "
                          "wheel for this platform and Python version, and no C++ compiler when pycte was installed). "
                          "Install a C++ compiler (e.g. Visual Studio Build Tools on Windows) and reinstall pycte from its "
                          "sources : pip install --force-reinstall --no-deps --no-binary pycte pycte. Do not "
                          "'pip install PyORCHESTRA' from PyPI : that name is an unrelated project.") from err
import faulthandler
if 'jpype' not in sys.modules:
    faulthandler.enable()
import ctypes
import tempfile
try:
    from . import outputManager
    from . import warningManager
    from . import display
    from . import frames
except ImportError:
    import outputManager
    import warningManager
    import display
    import frames
solver = None
solverCells = 0
outputArray = None
initWorker = 0
firstCalc = True
SIGNED_COMPONENTS = ('H', 'E')

try:
    _crt = ctypes.CDLL("ucrtbase") if os.name == "nt" else ctypes.CDLL(None)
except OSError:
    _crt = None


def _dtypes(df):
    try:
        return df._mgr.get_dtypes()
    except AttributeError:
        return df.dtypes.to_numpy()


_indexer = frames.indexer


def _takeColumns(df, names):
    return frames.columnsOf(df, names)


def _takeValues(df, names):
    names = list(names)
    taken = frames.takeArray(df, names)
    return taken if taken is not None else df[names].to_numpy()


def _positions(df, names):
    if not (df.columns.is_unique and frames.allFloat64(df)):
        return None
    positions = _indexer(df.columns, names)
    return positions if np.all(positions >= 0) else None


def _literbulkValues(frame, colAq, waterMass, cross):
    columns = frame.columns
    if not (columns.is_unique and frames.allFloat64(frame)):
        return None
    if len(set(colAq)) != len(colAq):
        return None

    known, keep, keptColumns, rowOf = _literbulkLayout(columns, cross)
    if not known:
        return None
    aq = _indexer(columns, colAq)
    if np.any(aq < 0):
        return None
    water = np.asarray(waterMass)
    if water.dtype.kind not in 'fiu' or not (water.ndim == 0 or (water.ndim == 1 and len(water) == len(frame))):
        return None
    block = frame.to_numpy().T.copy()
    block[aq] = block[aq] * water
    if keep is not None:
        block = block[keep]
    values = block.T
    return values, keptColumns, rowOf


def _flushC():
    sys.stdout.flush()
    sys.stderr.flush()
    if _crt is not None:
        _crt.fflush(None)


_capture = None


def _captureFile():
    global _capture
    if _capture is None or _capture.closed:
        _capture = tempfile.TemporaryFile()
    elif _captureWritten[0] or os.lseek(_capture.fileno(), 0, os.SEEK_CUR) != 0:
        _capture.seek(0)
        _capture.truncate()
        _captureWritten[0] = False
    return _capture


@contextlib.contextmanager
def captureOutput(label):
    _flushC()
    saved = os.dup(1), os.dup(2)
    capture = _captureFile()
    os.dup2(capture.fileno(), 1)
    os.dup2(capture.fileno(), 2)
    try:
        yield
    finally:
        _flushC()
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        os.close(saved[0])
        os.close(saved[1])

        text = ""
        if os.lseek(capture.fileno(), 0, os.SEEK_END):
            capture.seek(0)
            text = capture.read().decode(errors="replace").replace("\r\n", "\n").strip()
            _captureWritten[0] = True
        if text:
            warningManager.info(f"ORCHESTRA, {label} :\n{text}")


def _stepLabel(t, dt, lStep, timeUnit):
    return f"t={t}{timeUnit}, dt={dt}{timeUnit}, time-step #{lStep+1}"

def writeTime(tps, arr=2):
    if tps >= 3600 * 24:
        return f"{tps / (3600 * 24):.{arr}f} d"
    elif tps >= 3600:
        return f"{tps / 3600:.{arr}f} h"
    elif tps >= 60:
        return f"{tps / 60:.{arr}f} min"
    elif tps < 1:
        return f"{tps *1000 :.{arr}f} msec"
    else:
        return f"{tps:.{arr}f} sec"

def resetOrchestra():
    global solver, solverCells, outputArray, initWorker, firstCalc
    with captureOutput("end of run"):
        if solver is not None:
            try:
                solver.stop()
            except Exception:
                pass
        solver = None
    solverCells = 0
    outputArray = None
    initWorker = 0
    firstCalc = True


def _init_worker(chemPath, inVars, outVars,t,dt,l,unit):
    global solver, initWorker
    with captureOutput(_stepLabel(t, dt, l, unit)):
        ref = time.perf_counter()
        solver = PyORCHESTRA.ORCHESTRA()
        solver.initialise(str(chemPath), 1, inVars, outVars)
        initWorker = time.perf_counter() - ref

_checkedOutputs = set()


def checkOutputVariables(outputVariables, columns):
    key = (tuple(outputVariables), tuple(columns))
    if key in _checkedOutputs:
        return
    _checkOutputVariables(outputVariables, columns)
    _checkedOutputs.add(key)


def _checkOutputVariables(outputVariables, columns):
    if len(outputVariables) < len(columns):
        raise ValueError(f"ORCHESTRA : {len(outputVariables)} variables in outputVariableOrchestra for {len(columns)} "
                         f"coupled columns {columns}")
    known = set(columns)
    wrong = []
    for k, (variable, column) in enumerate(zip(outputVariables, columns)):
        named = variable if variable in known else (variable[:-4] if variable.endswith('.con') else None)
        if named in known and named != column:
            wrong.append(f"  position {k} : {variable!r} fills column {column!r}")
    if wrong:
        raise ValueError("ORCHESTRA : outputVariableOrchestra must follow the order of coupledVariables (each output "
                         "variable fills the column at the same position) :\n" + "\n".join(wrong))


def _waterMass(centralDict, nrCells):
    waterMass = centralDict['waterMass']
    values = np.asarray(waterMass, dtype=float)
    if values.ndim == 0 or len(values) == nrCells:
        return waterMass
    if len(values) and np.all(values == values[0]):
        warningManager.info(f"ORCHESTRA, time-step #{centralDict['lStep']+1} : waterMass resized from "
                            f"{len(values)} to {nrCells} nodes (uniform value {values[0]:g})")
        centralDict['waterMass'] = [float(values[0])] * nrCells
        return centralDict['waterMass']
    raise ValueError(f"ORCHESTRA : waterMass has {len(values)} values (not uniform) but the grid has {nrCells} nodes ; "
                     "give a single value, a uniform list or one value per node of the current grid")


def speciationOrchestra(centralDict,commMtrxPart):
    global solver, solverCells, outputArray, initWorker, firstCalc
    pd.set_option('display.max_columns', None)


    inputVariableOrchestra = centralDict['inputVariableOrchestra']

    if centralDict['couplingFormalism'] == 'literbulk' :
        waterMass = _waterMass(centralDict, len(commMtrxPart))
        if centralDict.get('saturationColumn'):
            waterMass = (np.asarray(waterMass, dtype=float)
                         * centralDict['commMtrx'][centralDict['saturationColumn']].to_numpy(dtype=float))
        cross = centralDict['crossDependencies']['speciation']['total']
        literbulk = _literbulkValues(commMtrxPart, centralDict['colAq'], waterMass, cross)
        if literbulk is None:
            commMtrxPart = commMtrxPart.copy()
            commMtrxPart.loc[:, centralDict['colAq']] = (commMtrxPart.loc[:, centralDict['colAq']].mul(waterMass, axis=0))

            if cross:
                commMtrxPart.drop(columns=cross, inplace=True)
            values = commMtrxPart.to_numpy()
            column = lambda name: commMtrxPart[name].to_numpy()
            keptColumns = commMtrxPart.columns
        else:
            values, keptColumns, rowOf = literbulk
            column = lambda name: values[:, rowOf[name]]

        if 'O' in centralDict['stoich']:
            del centralDict['stoich']['O']


        product = values @ centralDict['stoich'].to_numpy()
        comm = centralDict['commMtrx']
        crossPositions = _positions(comm, cross) if cross else None

        names_ = _literbulkNames(centralDict, cross)
        if crossPositions is not None and product.dtype == np.float64 and len(comm) == len(product):
            species, names = names_.species, names_.names
            if (not outputManager.wanted(centralDict, 'speciation') and product.ndim == 2
                    and product.shape[1] == len(species) and names_.unique and names_.covered):


                commValues = comm.to_numpy()
                commMtrx_primSpecies = {name: commValues[:, p] for name, p in zip(cross, crossPositions.tolist())}
                commMtrx_primSpecies.update((name, product[:, j]) for j, name in enumerate(species))
            else:
                commMtrx_primSpecies = pd.DataFrame(np.hstack([comm.to_numpy()[:, crossPositions], product]),
                                                    columns=frames.columnIndex(names))
        else:
            species, names = names_.species, names_.names
            crossArrays = (_crossArrays(comm, cross)
                           if cross and not outputManager.wanted(centralDict, 'speciation') else None)
            if (crossArrays is not None and product.dtype == np.float64 and product.ndim == 2
                    and product.shape[1] == len(species) and len(comm) == len(product)
                    and names_.unique and names_.covered):


                commMtrx_primSpecies = crossArrays
                commMtrx_primSpecies.update((name, product[:, j]) for j, name in enumerate(species))
            else:
                commMtrx_primSpecies = pd.DataFrame(
                    product,
                    columns=centralDict["inputVariableOrchestraSpecies"]
                    )

                if cross:
                    commMtrx_primSpecies = pd.concat([comm[cross].reset_index(drop=True),commMtrx_primSpecies], axis=1)


        minerals = names_.minerals
        missing = [m for m in minerals if m not in keptColumns]
        if missing:
            raise ValueError(f"ORCHESTRA literbulk : outputVariableOrchestra gives {[m + '.m1' for m in missing]}, "
                             f"whose amount is given back to ORCHESTRA from the column(s) {missing} : not in "
                             "coupledVariables")
        for mineral in minerals:
            commMtrx_primSpecies[mineral] = column(mineral)
        if minerals:
            inputVariableOrchestra = names_.inputs

    elif centralDict['couplingFormalism'] == 'tot':
        components = centralDict['primarySpecies'][-1]
        totals = _takeValues(commMtrxPart, centralDict['systemSpecies']) @ centralDict['stoichReduced'].to_numpy()
        names_ = _totNames(components, inputVariableOrchestra)
        signed = names_.signed
        if (outputManager.wanted(centralDict, 'speciation') or totals.dtype != np.float64
                or not names_.componentsUnique or not names_.inputsUnique):
            commMtrx_primSpecies = pd.DataFrame(np.where(signed | (totals >= 0), totals, 0),
                                                columns=components, index=commMtrxPart.index)

            cross = centralDict['crossDependencies']['speciation']['total']
            if cross:
                commMtrx_primSpecies[cross] = commMtrxPart[cross]


            source = [v if v in commMtrx_primSpecies.columns else v.rsplit('.', 1)[0]
                      for v in centralDict["inputVariableOrchestra"]]
            commMtrx_primSpecies = commMtrx_primSpecies[source]
            commMtrx_primSpecies.columns = centralDict["inputVariableOrchestra"]
        else:
            clipped = np.where(np.isnan(totals) | signed | (totals >= 0), totals, 0)
            columns = {c: clipped[:, j] for j, c in enumerate(components)}
            cross = centralDict['crossDependencies']['speciation']['total']
            crossPositions = _positions(commMtrxPart, cross) if cross else None
            if crossPositions is not None:
                partValues = commMtrxPart.to_numpy()
                for c, p in zip(cross, crossPositions.tolist()):
                    columns[c] = partValues[:, p]
            else:
                for c in cross:
                    columns[c] = commMtrxPart[c].to_numpy()
            commMtrx_primSpecies = {v: columns[v if v in columns else v.rsplit('.', 1)[0]]
                                    for v in centralDict["inputVariableOrchestra"]}


    else:
        raise ValueError(f'ORCHESTRA coupling formalism not recognized : {centralDict["couplingFormalism"]} '
                         '(tot, literbulk, diss available)')


    if isinstance(commMtrx_primSpecies, dict):
        rows = np.empty((len(commMtrxPart), len(inputVariableOrchestra)), dtype=np.float64, order="C")
        for j, col in enumerate(inputVariableOrchestra):
            rows[:, j] = np.asarray(commMtrx_primSpecies[col], dtype=np.float64)
    else:
        rows = np.empty((len(commMtrx_primSpecies), len(inputVariableOrchestra)), dtype=np.float64, order="C")
        positions = _positions(commMtrx_primSpecies, inputVariableOrchestra)
        if positions is not None:
            rows[:] = commMtrx_primSpecies.to_numpy()[:, positions]
        else:
            for j, col in enumerate(inputVariableOrchestra):
                rows[:, j] = commMtrx_primSpecies[col].to_numpy(dtype=np.float64)

    nrCells = rows.shape[0]
    calcTime = 0


    label = _stepLabel(centralDict['tStep'], centralDict['dtStep'], centralDict['lStep'], centralDict['timeUnit'])
    if solver is not None and solverCells != nrCells:
        warningManager.info(f"ORCHESTRA, time-step #{centralDict['lStep']+1} : {nrCells} cells instead of {solverCells}, solver re-initialised")
        with captureOutput(label):
            try:
                solver.stop()
            except Exception:
                pass
        solver = None
        firstCalc = True

    if solver is None:
        _cwd = os.getcwd()
        os.chdir(Path(centralDict['chemPath']).parent)

        try:
            with captureOutput(label):
                ref = time.perf_counter()
                solver = PyORCHESTRA.ORCHESTRA()
                solver.initialise(Path(centralDict['chemPath']).name, nrCells, inputVariableOrchestra, centralDict['outputVariableOrchestra'])
                init = time.perf_counter() - ref
                solverCells = nrCells
        finally:
            os.chdir(_cwd)
    else:
        init = 0

    outShape = (nrCells, len(centralDict['outputVariableOrchestra']))
    if outputArray is None or outputArray.shape != outShape:
        outputArray = np.empty(outShape, dtype=np.float64, order="C")
    outputarray = outputArray

    _runDir = os.getcwd()
    with captureOutput(label):
        if firstCalc or not centralDict['OrchestraMemory']:
            memory_option = 1
        else:
            memory_option = 0

        ref = time.perf_counter()


        try:
            solver.set_and_calculate_multi_2(rows, centralDict['speciationThreads'], memory_option, outputarray)
        except RuntimeError:
            if memory_option != 1:
                raise


            warningManager.info(f"ORCHESTRA, time-step #{centralDict['lStep']+1} : failure with chained start estimates, "
                                "new attempt with each cell starting from its own estimate (memory option 0)")
            try:
                solver.stop()
            except Exception:
                pass
            os.chdir(Path(centralDict['chemPath']).parent)
            try:
                solver = PyORCHESTRA.ORCHESTRA()
                solver.initialise(Path(centralDict['chemPath']).name, nrCells, inputVariableOrchestra, centralDict['outputVariableOrchestra'])
            finally:
                os.chdir(_runDir)
            solver.set_and_calculate_multi_2(rows, centralDict['speciationThreads'], 0, outputarray)


        calcTime = time.perf_counter() - ref
        firstCalc = False

    if False :
        refdf = commMtrx_primSpecies
        output = pd.DataFrame(outputarray, columns=(centralDict['coupledVariables']))
        output.loc[:, centralDict['colAq']] = (output.loc[:, centralDict['colAq']].mul(centralDict['waterMass'], axis=0))

        output = pd.DataFrame(
            output.to_numpy() @ centralDict['stoich'].to_numpy(),
            columns=centralDict['stoich'].columns)
        output.columns = refdf.columns
        tol = 1e-11
        diff = (output - refdf).abs()

        if (diff > tol).any().any():
            warningManager.block(f"ORCHESTRA : mass balance problem\noutput orchestra:\n{output.to_string()}\n"
                                 f"\nrefdf:\n{refdf.to_string()}\ndiff: \n{diff.to_string()}\n", 1)
            raise RuntimeError(f"ORCHESTRA : mass balance not kept (tol = {tol}, details above in warning.log)")

    else:
        kept = centralDict['crossDependencies']['transport']['total']
        coupled, outputVariables = centralDict['coupledVariables'], centralDict['outputVariableOrchestra']


        outCols = frames.constant('orchestraOutCols', (coupled, kept), lambda: [s for s in coupled if s not in kept])
        frames.constant('orchestraCheck', (outputVariables, outCols),
                        lambda: checkOutputVariables(outputVariables, outCols))
        if 'failed' not in outCols and not outputManager.wanted(centralDict, 'speciation'):
            outputOrchestra = _OrchestraOutput(outputarray[:, :len(outCols)], outCols)
        else:
            outputOrchestra = pd.DataFrame(outputarray[:, :len(outCols)], columns=_columnIndexOf(outCols))


    return outputOrchestra, commMtrx_primSpecies, calcTime, init

_literbulkLayouts = {}


def _literbulkLayout(columns, cross):
    key = (id(columns), tuple(cross))
    found = _literbulkLayouts.get(key)
    if found is not None and found[0] is columns:
        return found[1:]
    known = not any(c not in columns for c in cross)
    keep, keptColumns = None, columns
    if known and cross:
        crossSet = set(cross)
        keep = [k for k, c in enumerate(columns.tolist()) if c not in crossSet]
        keptColumns = columns[keep]
    rowOf = {name: k for k, name in enumerate(keptColumns.tolist())} if known else None
    if len(_literbulkLayouts) >= 64:
        _literbulkLayouts.clear()
    _literbulkLayouts[key] = (columns, known, keep, keptColumns, rowOf)
    return known, keep, keptColumns, rowOf


class _LiterbulkNames:
    def __init__(self, centralDict, cross):
        self._species = centralDict["inputVariableOrchestraSpecies"]
        self._cross = cross
        self._outputs = centralDict['outputVariableOrchestra']
        self._inputs = centralDict['inputVariableOrchestra']

    @functools.cached_property
    def species(self):
        return list(self._species)

    @functools.cached_property
    def names(self):
        return list(self._cross) + self.species

    @functools.cached_property
    def minerals(self):
        return [v[:-len('.m1')] for v in self._outputs if v.endswith('[s].m1')]

    @functools.cached_property
    def unique(self):
        return len(set(self.names)) == len(self.names)

    @functools.cached_property
    def covered(self):
        return set(self._inputs + self.minerals) <= set(self.names) | set(self.minerals)

    @functools.cached_property
    def inputs(self):
        return self._inputs + self.minerals


def _literbulkNames(centralDict, cross):
    sources = (centralDict["inputVariableOrchestraSpecies"], cross, centralDict['outputVariableOrchestra'],
               centralDict['inputVariableOrchestra'])
    return frames.constant('orchestraLiterbulk', sources, lambda: _LiterbulkNames(centralDict, cross))


class _TotNames:
    def __init__(self, components, inputs):
        self._components, self._inputs = components, inputs

    @functools.cached_property
    def signed(self):
        return np.array([c in SIGNED_COMPONENTS for c in self._components])

    @functools.cached_property
    def componentsUnique(self):
        return len(set(self._components)) == len(self._components)

    @functools.cached_property
    def inputsUnique(self):
        return len(set(self._inputs)) == len(self._inputs)


def _totNames(components, inputs):
    return frames.constant('orchestraTot', (components, inputs), lambda: _TotNames(components, inputs))


def _columnIndexOf(names):
    return frames.constant('orchestraColumnIndex', (names,), lambda: frames.columnIndex(names))


_captureWritten = [False]


class _OrchestraOutput:
    def __init__(self, values, names):
        self.values, self.names = values, names
        self.columns = _columnIndexOf(names)

    def __len__(self):
        return len(self.values)

    def to_numpy(self):
        return self.values

    def frame(self):
        return pd.DataFrame(self.values, columns=frames.columnIndex(self.names))


def _totInput(centralDict, comm, col):
    if centralDict.get('couplingFormalism') != 'tot' or outputManager.wanted(centralDict, 'speciation'):
        return None
    blocks = getattr(getattr(comm, '_mgr', None), 'blocks', None)
    if (blocks is None or len(blocks) != 1 or blocks[0].dtype != np.float64 or blocks[0].values.ndim != 2
            or (blocks[0].values.flags.c_contiguous and blocks[0].values.flags.f_contiguous)
            or not comm.columns.is_unique):
        return None
    if len(set(col)) != len(col) or np.any(_indexer(comm.columns, col) < 0):
        return None
    names = set(col)
    if not (set(centralDict['systemSpecies']) <= names
            and set(centralDict['crossDependencies']['speciation']['total']) <= names):
        return None
    return comm


def _crossArrays(comm, cross):
    columns = comm.columns
    if not columns.is_unique or len(set(cross)) != len(cross):
        return None
    positions = _indexer(columns, cross)
    if np.any(positions < 0):
        return None
    dtypes = _dtypes(comm)
    found = {}
    for name, p in zip(cross, positions.tolist()):
        dtype = dtypes[p]
        if not isinstance(dtype, np.dtype) or dtype.kind not in 'iuf':
            return None
        found[name] = comm.iloc[:, p].to_numpy()
    return found


_columnsSplits = {}


def _columnsSplit(commColumns, spctColumns, col, computed):
    key = (id(commColumns), id(spctColumns), tuple(col))
    found = _columnsSplits.get(key)
    if found is not None and found[0] is commColumns and found[1] is spctColumns:
        return found[2]
    answer = (not set(col) & set(computed) and set(commColumns.tolist()) == set(col) | set(computed)
              and len(set(col)) == len(col) and len(set(computed)) == len(computed))
    if len(_columnsSplits) >= 64:
        _columnsSplits.clear()
    _columnsSplits[key] = (commColumns, spctColumns, answer)
    return answer


def spct(centralDict):
    display.stepPrint("ORCHESTRA", end=" ", flush=True)
    startOrchestra = time.perf_counter()


    systemSpecies, coupled = centralDict['systemSpecies'], centralDict['coupledVariables']
    crossSpeciation = centralDict['crossDependencies']['speciation']['total']
    col = frames.constant('orchestraInputColumns', (systemSpecies, crossSpeciation, coupled),
                          lambda: [c for c in coupled if c in set(systemSpecies + crossSpeciation)])

    direct = _totInput(centralDict, centralDict['commMtrx'], col)
    commMtrxSpct, commMtrx_primSpecies, calcWallClock, init = speciationOrchestra(
        centralDict, direct if direct is not None else _takeColumns(centralDict['commMtrx'], col))


    if 'failed' in commMtrxSpct.columns:
        if (commMtrxSpct["failed"] == 1).any():
            commMtrxSpct.to_csv("commMtrx_failed.txt", index=False, header=True, sep='\t')
            failed = np.flatnonzero(commMtrxSpct["failed"].to_numpy() == 1)
            raise RuntimeError(f"ORCHESTRA : speciation failed at time step #{centralDict['lStep'] + 1} in "
                               f"{len(failed)} node(s), first : {failed[:10].tolist()} (output in commMtrx_failed.txt)")
        commMtrxSpct = commMtrxSpct.drop(columns="failed")


    others, crossTransport = centralDict["anythingButSpecies"], centralDict['crossDependencies']['transport']['total']
    col = frames.constant('orchestraKeptColumns', (others, crossTransport), lambda: others + crossTransport)

    comm = centralDict['commMtrx']

    computed = frames.constant('labels', (commMtrxSpct.columns,), commMtrxSpct.columns.tolist)
    light = isinstance(commMtrxSpct, _OrchestraOutput)
    if (comm.columns.is_unique and frames.allFloat64(comm)
            and (light or frames.allFloat64(commMtrxSpct)) and len(commMtrxSpct) == len(comm)
            and _columnsSplit(comm.columns, commMtrxSpct.columns, col, computed)):
        full = comm.to_numpy(dtype=float, copy=True)
        full[:, _indexer(comm.columns, computed)] = commMtrxSpct.to_numpy()
        commMtrxSpct = pd.DataFrame(full, index=pd.RangeIndex(len(comm)), columns=comm.columns)
    else:
        if light:
            commMtrxSpct = commMtrxSpct.frame()
        commMtrxSpct = pd.concat([centralDict['commMtrx'][col].reset_index(drop=True),commMtrxSpct], axis=1)
        commMtrxSpct = commMtrxSpct[centralDict['commMtrx'].columns]
    if outputManager.wanted(centralDict, 'speciation'):
       outputManager.write(centralDict, commMtrx_primSpecies, 'primarySpecies', 'PrimarySpecies')
       outputManager.write(centralDict, commMtrxSpct, 'speciation', 'ORCHESTRA')


    centralDict.update({
        "commMtrx": commMtrxSpct,
        "ORCHESTRAInterfTime_WallClock": centralDict['ORCHESTRAInterfTime_WallClock'] + time.perf_counter() - startOrchestra - calcWallClock - init,
        "ORCHESTRACalcTime_WallClock": centralDict['ORCHESTRACalcTime_WallClock'] + calcWallClock,
        "ORCHESTRACalcTime_ProcessorTime": centralDict['ORCHESTRACalcTime_ProcessorTime'] + calcWallClock,
        "ORCHESTRAInitTime" : centralDict['ORCHESTRAInitTime'] + init,
        "ORCHESTRATotalTime" : centralDict['ORCHESTRATotalTime'] + time.perf_counter() - startOrchestra
        })

    display.stepPrint(f"({writeTime((time.perf_counter() - startOrchestra))})")

    return centralDict
