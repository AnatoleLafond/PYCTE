"""Coupling engine of pycte: settings, solver set-up and the time loop."""
import time
import io
import pandas as pd
import math
import sys
import importlib.util
import os
import shutil
import difflib
import numpy as np
import re
import copy
import types
import uuid
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path


def normalize_choice(value, mapping, field_name):
    if isinstance(value, str):
        value_norm = value.lower()
    else:
        value_norm = value
    for canonical, aliases in mapping.items():
        for alias in aliases:
            if isinstance(alias, str):
                if value_norm == alias.lower():
                    return canonical
            else:
                if value_norm == alias:
                    return canonical

    str_aliases = [
        alias.lower()
        for aliases in mapping.values()
        for alias in aliases
        if isinstance(alias, str)
    ]

    suggestion = None
    if isinstance(value, str):
        matches = difflib.get_close_matches(value_norm, str_aliases, n=1, cutoff=0.6)
        if matches:
            suggestion = matches[0]

    if suggestion:
        raise ValueError(
            f"Invalid value for '{field_name}': {value!r}. "
            f"Do you mean '{suggestion}' ? "
        )
    else:
        raise ValueError(
            f"Invalid value for '{field_name}': {value!r}. "
        )

from . import OSschemes
from . import warningManager
from . import display
from . import timeUnits
from . import keywordValidation
from . import outputManager

operator_map = OSschemes.ALIASES

chem_map = {
    'none': [0, '0', 'none', None, 'transportOnly'],
    'PhreeqC': [1, '1', 'phreeqc','PhreeqC','Phreeqc'],
    'xGEMS': [2, '2', 'xgems','xGEMS','gems'],
    'ORCHESTRA': [3, '3', 'orchestra','ORCHESTRA', 'Orchestra'],
    'nativeKinetics': [4, '4', 'nativeKinetics','kinetics', 'nativekinetics'],
    'nativeSpeciation': [5, '5', 'nativeSpeciation','speciation', 'nativespeciation'],
    'PhreeqcRM': [6, '6', 'phreeqcrm', 'PhreeqcRM', 'phreeqcRM', 'rmphreeqc'],
    'monod': [7, '7', 'monod', 'Monod'],
}

trspt_map = {
    'COMSOL': [1, '1', 'comsol','Comsol','COMSOL'],
    'nativeTransport': [2, '2', 'nativeTransport','native','trspt'],
    'PFLOTRAN': [3, '3', 'Pflotran','pflotran','PFLOTRAN'],
}

def writeTime(tps, arr=10):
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


_MISSING = object()


def _initialConditionsText(path):
    raw = Path(path).read_bytes()
    if raw.startswith((b'\xff\xfe', b'\xfe\xff')):
        return raw.decode('utf-16')
    if raw.startswith(b'\xef\xbb\xbf'):
        return raw[3:].decode('utf-8', errors='replace')
    try:
        return raw.decode('utf-8')
    except UnicodeDecodeError:
        from charset_normalizer import from_bytes
        best = from_bytes(raw).best()
        return str(best) if best is not None else raw.decode('latin-1')


def _initialConditionsError(path, text, error):
    name = Path(path).name
    number = re.compile(r'^[-+]?(\d+\.?\d*|\.\d+)([eEdD][-+]?\d+)?$|^[-+]?(nan|inf)$', re.IGNORECASE)
    decimalComma = re.compile(r'^[-+]?\d+,\d*([eE][-+]?\d+)?$')
    first = True
    for k, line in enumerate(text.splitlines(), start=1):
        line = line.split('%', 1)[0].strip()
        if not line:
            continue
        if ';' in line:
            return (f"initial conditions {name}, line {k} : the values are separated by ';' (CSV file of Excel) : "
                    "separate them by spaces or tabs (Excel : save as 'Text (tab delimited)'), with '.' as the "
                    "decimal separator")
        for j, value in enumerate(line.split(), start=1):
            if number.match(value):
                continue
            if decimalComma.match(value):
                return (f"initial conditions {name}, line {k}, column {j} : '{value}' has a decimal comma : save the "
                        "file with '.' as the decimal separator (Excel : Options > Advanced > decimal separator, or "
                        "export from a version set to English)")
            if first:
                return (f"initial conditions {name}, line {k} : '{line[:80]}' is not a line of numbers : the header "
                        "line (names of the columns) must start with %, e.g. '% x Ca+2 Cl- ...'")
            return f"initial conditions {name}, line {k}, column {j} : '{value}' is not a number"
        first = False
    ragged = _raggedLines(text)
    if ragged:
        return _raggedMessage(name, ragged)
    return f"initial conditions {name} : {error}"


def _perPhase(setting, key, phases, default):
    given = setting(key, None) or {}
    unknown = [ph for ph in given if ph not in phases]
    if unknown:
        hints = {ph: difflib.get_close_matches(str(ph), [str(p) for p in phases], n=1) for ph in unknown}
        raise ValueError(f"{key} : " + ", ".join(f"{ph!r}" + (f" (did you mean {h[0]!r} ?)" if h else "")
                                                for ph, h in hints.items())
                         + f" not a phase of the run (phases : {', '.join(phases) or 'none'})")
    return {ph: given.get(ph, default) for ph in phases}


def _checkTransportNames(centralDict, mobileSpecies):
    from . import nativeTransport
    columns = list(centralDict['commMtrx'].columns)
    transported = list(centralDict['transportedSpecies'])

    def hint(name, names):
        match = difflib.get_close_matches(str(name), [str(n) for n in names], n=1)
        return f" (did you mean {match[0]!r} ?)" if match else ""

    unknown = [s for s in transported if s not in columns]
    if unknown:
        raise ValueError("transportedSpecies : " + ", ".join(f"{s!r}{hint(s, columns)}" for s in unknown)
                         + " not a column of the initial conditions")
    if mobileSpecies is not None:
        fixed = [s for s in transported if s in centralDict['systemSpecies'] and s not in mobileSpecies]
        if fixed:
            warningManager.warn(f"transportedSpecies : {fixed} are exchange, surface or phase species for the "
                                "database (fixed on the solid) : they are transported with the water")
    known = set(columns) | set(centralDict['coupledVariables'])
    for key in ('firstBoundary', 'secondBoundary', 'speciesDiffCoeff', 'speciesPorosity'):
        values = centralDict.get(key) or {}
        if not hasattr(values, 'keys'):
            continue
        wrong = [k for k in values if k not in known]
        if wrong:
            raise ValueError(f"{key} : " + ", ".join(f"{k!r}{hint(k, transported)}" for k in wrong)
                             + " not a transported species (transportedSpecies : " + ", ".join(transported) + ")")


    cross = centralDict.get('crossDiffusion') or {}
    wrong = sorted(str(k) for k in cross if k not in transported)
    if wrong:
        raise ValueError("crossDiffusion : " + ", ".join(f"{k!r}{hint(k, transported)}" for k in wrong)
                         + " not a transported species (transportedSpecies : " + ", ".join(transported) + ")")
    wrong = sorted({str(d) for drivers in cross.values() if hasattr(drivers, 'keys') for d in drivers
                    if d not in columns})
    if wrong:
        raise ValueError("crossDiffusion : driving species " + ", ".join(f"{k!r}{hint(k, columns)}" for k in wrong)
                         + " not a column of the initial conditions")


    velocity = float(centralDict.get('velocity') or 0.0)
    if velocity:
        side = 0 if velocity > 0 else 1
        if nativeTransport.parseCondition(centralDict['boundaryConditions'][side])[1] == 'closed':
            warningManager.warn(f"velocity = {velocity:g} : the water enters at {'x = 0' if side == 0 else 'x = L'}, "
                                f"whose boundary is closed (boundaryConditions[{side}]) : it enters at the concentration "
                                "of the boundary node, no inflow concentration is imposed ; to impose one, give "
                                f"'constant' or 'flux' there with {('firstBoundary', 'secondBoundary')[side]}"
                                + (" (velocity < 0 : flow from x = L to x = 0)" if velocity < 0 else ""))

    schedule = centralDict.get('boundarySchedule')
    for side, key, where in ((0, 'firstBoundary', 'x = 0'), (1, 'secondBoundary', 'x = L')):
        conditions = [c for _, c in schedule[side]] if schedule else [centralDict['boundaryConditions'][side]]
        if not any(nativeTransport.parseCondition(c)[1] in ('constant', 'flux') for c in conditions):
            continue
        values = centralDict.get(key) or {}
        absent = [s for s in transported if s not in values]
        if absent:
            warningManager.warn(f"{key} : no value for {absent[:10]}{' ...' if len(absent) > 10 else ''} at the "
                                f"{'/'.join(dict.fromkeys(conditions))} boundary {where} : zero flux for "
                                f"{'them' if len(absent) > 1 else 'it'} there (give 0 for a zero concentration)")


def _raggedLines(text):
    counts = [(k, len(line.split('%', 1)[0].split())) for k, line in enumerate(text.splitlines(), start=1)]
    counts = [(k, c) for k, c in counts if c]
    if not counts:
        return []
    expected = max(set(c for _, c in counts), key=[c for _, c in counts].count)
    return [(k, c, expected) for k, c in counts if c != expected]


def _raggedMessage(name, ragged):
    lines = ", ".join(f"line {k} : {c} values" for k, c, _ in ragged[:5]) + (", ..." if len(ragged) > 5 else "")
    return (f"initial conditions {name} : {len(ragged)} line(s) without the {ragged[0][2]} values of the other "
            f"lines ({lines}) : an empty cell would shift the following values of its line to the left ; fill "
            "every cell (0 for an absent species)")


def _settingText(value):
    with np.printoptions(linewidth=sys.maxsize):
        text = repr(value)
    return re.sub(r"\n\s*", " ", text)


class Settings:
    def __init__(self, config, known=None):
        self._config = config
        self._known = known
        self._copies = {}
        self.used = {}

    @property
    def config(self):
        return self._config

    @property
    def known(self):
        return self._known

    def _source(self, name):
        names = [n for n in [name] + [f for f, c in keywordValidation.ALIASES.items() if c == name]
                 if hasattr(self._config, n)]
        if len(names) > 1 and any(not _sameValue(getattr(self._config, names[0]), getattr(self._config, n))
                                  for n in names[1:]):
            raise ValueError(f"{' and '.join(names)} are the same setting (former names : "
                             f"{', '.join(names[1:])}) and are given with different values : keep {name} only")
        return names[0] if names else None

    def given(self, name):
        return name in self._copies or self._source(name) is not None

    def peek(self, name):
        return self._copies[name] if name in self._copies else getattr(self._config, self._source(name) or name)

    def get(self, name, default=_MISSING):
        if name in self._copies:
            return self._copies[name]
        source = self._source(name)
        if source is not None:
            value = getattr(self._config, source)
            try:
                value = copy.deepcopy(value)
            except Exception:
                pass
            self._copies[name] = value
            self.used[name] = (_settingText(value), True)
            return value
        if default is _MISSING:
            raise AttributeError(f"pycte : setting {name!r} is missing")
        self.used[name] = (_settingText(default), False)
        return default

    def givenNames(self):
        try:
            names = [n for n in vars(self._config) if not n.startswith('_')]
        except TypeError:
            names = [n for n in dir(self._config) if not n.startswith('_')]
        if isinstance(self._config, types.ModuleType):
            if self._known is not None:
                names = [n for n in names if n in self._known]
            else:
                names = [n for n in names if not isinstance(getattr(self._config, n),
                                                            (types.ModuleType, types.FunctionType, type))]
        return names

    def header(self):
        lines = [f"{SETTINGS_HEADER} (given, then default values) :"]
        lines += [f"    {n} = {text}" for n, (text, given) in self.used.items() if given]
        lines.append("    # default values")
        lines += [f"    {n} = {text}" for n, (text, given) in self.used.items() if not given]
        unused = [n for n in self.givenNames() if keywordValidation.ALIASES.get(n, n) not in self.used]
        if unused:
            lines.append("    # given but not used by this coupling")
            lines += [f"    {n} = {_settingText(getattr(self._config, n))}" for n in unused]
        return "\n".join(lines) + "\n\n"


def _sameValue(a, b):
    try:
        return bool(np.all(a == b)) if isinstance(a, np.ndarray) or isinstance(b, np.ndarray) else a == b
    except Exception:
        return a is b


SETTINGS_HEADER = "pycte : Settings of the run"


def saturationSpeciation(launcher):
    def call(centralDict):
        column = centralDict['saturationColumn']
        sIn = centralDict['commMtrx'][column].to_numpy(dtype=float).copy()
        previous = centralDict.get('saturationPrevious')
        if (previous is not None and not np.array_equal(sIn, previous)
                and not centralDict.get('saturationWarned')):


            warningManager.warn(f"saturation '{column}' : speciation called again before the transport has expelled "
                                "the water displaced by the previous call (operatorSplitting = 'alternative', ...) : "
                                "the chemistry sees these solutes concentrated in the remaining water (relative error "
                                "of the order of the saturation change of one call) ; 'SNIA' avoids it")
            centralDict['saturationWarned'] = True
        centralDict.update(launcher(centralDict))
        if centralDict.get('gasVolumeColumn'):
            from . import nativeTransport
            sGas = nativeTransport.saturationFromGas(centralDict)
            centralDict['commMtrx'] = centralDict['commMtrx'].copy()
            centralDict['commMtrx'][column] = sGas
        comm = centralDict['commMtrx']
        sOut = comm[column].to_numpy(dtype=float)
        bad = np.flatnonzero(~(np.isfinite(sOut) & (sOut > 0) & (sOut <= 1)))
        if len(bad):
            raise ValueError(f"pycte : saturation column '{column}' written by the chemistry outside ]0, 1] at node(s) "
                             f"{bad[:10].tolist()} (values {sOut[bad[:10]].tolist()})")
        if not np.array_equal(sIn, sOut):
            species = [s for s in centralDict['transportedSpecies'] if s in comm.columns]
            values = comm[species].to_numpy(dtype=float) * (sIn / sOut)[:, None]
            comm = comm.copy()
            comm[species] = values
            centralDict['commMtrx'] = comm
        return centralDict
    return call


def main(pycte_input, known=None):
    warningManager.begin()
    try:
        return _main(Settings(pycte_input, known))
    except (Exception, KeyboardInterrupt) as error:
        if isinstance(error, BrokenProcessPool):
            advice = RuntimeError("pycte : a worker process (speciationThreads / transportThreads > 1) stopped "
                                  "abruptly. Each worker runs your script again, except what is under  if __name__ == "
                                  "'__main__':  : keep there pycte.run() and every other action, before it (folder "
                                  "creation or removal, os.chdir, file copies) and after it (postProcess, plots, "
                                  "plt.show()) ; only the imports and the pycte.xxx(...) settings stay outside. The "
                                  f"error of the worker, if any, is printed above ({error})")
            warningManager.abort(advice)
            raise advice from error
        if not isinstance(error, keywordValidation.KeywordError):
            warningManager.abort(error)
        raise
    finally:
        display.finish()


        for moduleName, closer in (("comsol", "shutdownComsol"), ("phreeqc", "resetPhreeqC"),
                                   ("orchestra", "resetOrchestra"), ("rmphreeqc", "resetPhreeqcRM"),
                                   ("nativeTransport", "resetProcesses"), ("call", "resetProcesses")):
            solverModule = sys.modules.get(f"{__package__}.{moduleName}" if __package__ else moduleName)
            if solverModule is not None:
                getattr(solverModule, closer)()


        warningManager.shutdown()


        try:
            outputManager.close()
        except Exception as error:
            warningManager.warn(f"pycte : an output file could not be written : {type(error).__name__} : {error}")
        warningManager.end()


def _main(settings):
    setting = settings.get
    pyctestart = time.perf_counter()
    pathpycteInput = Path(os.getcwd())

    keywordValidation.checkGiven(settings)
    maxTime = setting('maxTime', 1)
    timeStep = setting('timeStep', 1)
    dtpycte = list(setting('dtpycte', []))

    if dtpycte and dtpycte[0]==0: del dtpycte[0]
    if not dtpycte:
        n = max(1, math.ceil(maxTime / timeStep - 1e-9))
        dtpycte = (np.arange(1, n + 1) * timeStep).tolist()
        if dtpycte[-1] != maxTime:
            if abs(dtpycte[-1] - maxTime) > 1e-9 * abs(maxTime):
                warningManager.info(f"pycte : maxTime = {maxTime} is not a multiple of timeStep = {timeStep} : the last "
                                    f"step lasts {maxTime - (dtpycte[-2] if n > 1 else 0):.6g}")
            dtpycte[-1] = maxTime


    def readInputFile(txtPath, coord, inputHeaders) :
        text = _initialConditionsText(txtPath)
        try:
            dataframe = pd.read_csv(io.StringIO(text), sep=r"\s+", comment="%", dtype=float, header=None)
        except ValueError as err:
            raise ValueError(_initialConditionsError(txtPath, text, err)) from None

        ragged = _raggedLines(text)
        if ragged:
            raise ValueError(_raggedMessage(Path(txtPath).name, ragged))
        values = dataframe.to_numpy()
        if not np.isfinite(values).all():
            row, col = np.argwhere(~np.isfinite(values))[0]
            dataLines = [k for k, line in enumerate(text.splitlines(), start=1) if line.split('%', 1)[0].strip()]
            raise ValueError(f"initial conditions {Path(txtPath).name} : {int((~np.isfinite(values)).sum())} value(s) "
                             f"nan or inf, the first one line {dataLines[row]}, column {col + 1} : give a number")

        header = None
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            if not line.startswith('%'):
                break
            names = [w.strip().lstrip('%').strip() for w in (line.split('\t') if '\t' in line else line.split())]
            names = [w for w in names if w]
            if len(names) == len(dataframe.columns):
                header = names
        coordOf = lambda names: [c.lower() for c in names[:len(coord)]]

        if not inputHeaders:
            if header is None or coordOf(header) != coord:
                raise ValueError(f"{txtPath} : without coupledVariables, the coupled variables are read from the header "
                                 f"of the initial conditions : a line starting with %, then {' '.join(coord)} and one name "
                                 f"per column ({len(dataframe.columns)} columns)")
            inputHeaders = header[len(coord):]
        inputHeaders = list(inputHeaders)
        if len(dataframe.columns) != len(coord + inputHeaders):
            raise ValueError(f"{txtPath} : {len(dataframe.columns)} columns, {len(coord + inputHeaders)} expected "
                             f"({' '.join(coord)} and the {len(inputHeaders)} names of coupledVariables)")
        if header is not None:
            differ = [(k + 1, h, g) for k, (h, g) in enumerate(zip(header, coord + inputHeaders))
                      if h != g and not (k < len(coord) and h.lower() == g)]
            if differ:
                warningManager.warn(f"initial conditions {Path(txtPath).name} : the header differs from coupledVariables "
                                    f"in {len(differ)} column(s) ; the header is ignored, the columns of the file are "
                                    "read in the order of coupledVariables (column : header -> coupledVariables) : "
                                    + ", ".join(f"{k} : {h} -> {g}" for k, h, g in differ[:10])
                                    + (", ..." if len(differ) > 10 else ""))
        dataframe.columns = coord + inputHeaders
        return dataframe, inputHeaders

    chargeGeometryCells = []
    chargeGeometrySpecies = []
    if setting('speciesChargeGeometry', None):
        for (cell, spc) in setting('speciesChargeGeometry', None):
            chargeGeometryCells += [cell]
            chargeGeometrySpecies += [spc]


    from . import outputManager

    dropped = {} if getattr(settings.config, '_exampleOutput', False) else None
    output = outputManager.normalize(setting('output', None), len(dtpycte), dropped)
    if dropped:
        warningManager.warn("pycte : output steps of the example beyond the run (" + str(len(dtpycte)) + " steps) "
                            "left out : " + ", ".join(f"{key} {steps[0]} to {steps[-1]}" for key, steps in dropped.items())
                            + " ; give pycte.output({...}) to choose the output steps")
    if setting('intermediateOutput', None) is not None:
        warningManager.warn("pycte : intermediateOutput is no longer used and is ignored : the outputs are set by "
                            "output = {'stepEnd' | 'speciation' | 'transport': [steps]}")
    comsolTags = list(setting('outputComsol', None) or [])

    outputFormat = outputManager.normalizeFormat(setting('outputFormat', ['txt']))
    if settings.given('comsolVTU'):
        warningManager.warn("pycte : comsolVTU is no longer used and is ignored : the COMSOL VTU export follows "
                            "outputFormat = ['txt', 'vtu']")
    paths = outputManager.folders(pathpycteInput, output, comsolTags, outputFormat)


    osDefined = setting('OSdefined', None)
    osChoice = setting('operatorSplitting', None)
    if osDefined is None and isinstance(osChoice, (list, tuple)):
        osDefined, osChoice = osChoice, None
    chemChoice = (normalize_choice(setting('chemistryModule'), chem_map, 'chemistryModule')
                  if settings.given('chemistryModule') else None)
    trsptChoice = (normalize_choice(setting('transportModule'), trspt_map, 'transportModule')
                   if settings.given('transportModule') else None)


    from . import solverInstances
    declared = solverInstances.parse(setting('solverInstances')) if settings.given('solverInstances') and \
        settings.peek('solverInstances') is not None else []
    declaredRoles = {i.role for i in declared}
    for role, choice, keyword in (('speciation', chemChoice, 'chemistryModule'), ('transport', trsptChoice, 'transportModule')):
        solvers = [i.solver for i in declared if i.role == role]
        if solvers and choice is not None and choice not in solvers:
            raise ValueError(f"{keyword} = {choice} : the {role} solvers are given by solverInstances "
                             f"({', '.join(i.label + ' : ' + i.solver for i in declared if i.role == role)}) : "
                             f"remove {keyword} or declare an instance of {choice}")
    osSequence = None
    if osDefined is not None:
        osSequence = OSschemes.parseDefined(osDefined, chem_map, trspt_map, {i.label: i.role for i in declared})
        chemChoice, trsptChoice = OSschemes.resolveModules(osSequence, chemChoice, trsptChoice, declaredRoles)
        if osChoice is not None:
            warningManager.warn(f"pycte : operatorSplitting = {osChoice!r} is ignored : OSdefined sets the coupling")
        osName = 'OSdefined'
    else:
        osName = normalize_choice(1 if osChoice is None else osChoice, operator_map, 'operatorSplitting')
    instances = solverInstances.build(
        declared,
        chemChoice if chemChoice is not None else normalize_choice(1, chem_map, 'chemistryModule'),
        trsptChoice if trsptChoice is not None else normalize_choice(1, trspt_map, 'transportModule'))


    multiple = solverInstances.several(instances)
    if multiple and osName != 'OSdefined':
        raise ValueError(
            "solverInstances : several " + " and ".join(f"{role} instances ("
                                                        + ", ".join(i.label for i in solverInstances.byRole(instances, role))
                                                        + ")" for role in multiple)
            + f" : only with OSdefined, which calls each instance by its name, e.g. OSdefined = ["
            + ", ".join(f"(1, '{i.label}')" for i in instances if i.solver != 'none')
            + "] ; operatorSplitting " + (f"= {osName!r} " if osChoice is not None else "(default 'SNIA') ")
            + "couples one speciation and one transport solver")
    if osSequence is not None:
        osSequence = OSschemes.bind(osSequence, [(i.label, i.role, i.solver) for i in instances])
        called = {label for _, _, label in osSequence}
        never = [i.label for i in instances if i.label not in called and i.solver != 'none']
        if multiple and never:
            raise ValueError(f"solverInstances : {', '.join(never)} never called by OSdefined : call every instance "
                             "(or remove it from solverInstances)")
    speciationInstances = solverInstances.byRole(instances, 'speciation')
    transportInstances = solverInstances.byRole(instances, 'transport')
    for instance in instances:
        instance.scoped = solverInstances.ScopedSettings(settings, instance)
    if multiple and setting('MultiCompoundTransport', False):
        raise ValueError("MultiCompoundTransport is not available with several instances of a role (solverInstances) : "
                         "the conversion to totals changes the transported species of a single transport")
    couplingInfo = [osName, speciationInstances[0].solver, transportInstances[0].solver]

    trsptSetting = transportInstances[0].scoped.get


    if declared:
        for k, instance in enumerate(instances):
            keywordValidation.checkModules(instance.scoped,
                                           instance.solver if instance.role == 'speciation' else None,
                                           instance.solver if instance.role == 'transport' else None, common=k == 0)
    else:
        keywordValidation.checkModules(settings, couplingInfo[1], couplingInfo[2])


    pflotranTerms = trsptSetting('pflotranReactionTerms', None)
    if pflotranTerms not in (None, False, True, 'sandbox'):
        raise ValueError(f"pflotranReactionTerms must be True or 'sandbox' (got {pflotranTerms!r})")
    if osName == 'Iterative' and not (couplingInfo[2] == 'nativeTransport'
                                      or (couplingInfo[2] == 'COMSOL' and trsptSetting('comsolReactionTerms', False))
                                      or (couplingInfo[2] == 'PFLOTRAN' and pflotranTerms)):
        raise ValueError(f"operatorSplitting = 'Iterative' needs transportModule = 'nativeTransport', 'comsol' with "
                         f"comsolReactionTerms = True and a model reading the reaction source terms, or 'pflotran' "
                         f"with pflotranReactionTerms = True and a reaction sandbox (the reaction source term is not "
                         f"passed to {couplingInfo[2]})")
    splittingLabel = osName
    if osSequence is not None:
        splittingLabel = f"OSdefined [{OSschemes.describe(osSequence, couplingInfo[1], couplingInfo[2])}]"
        for message in OSschemes.checkFractions(osSequence, couplingInfo[1],
                                                [(i.label, i.role, i.solver) for i in instances] if multiple else None):
            warningManager.warn(message)


    centralDict = {
        "warningNbr": 0,
        "inputPath" : pathpycteInput,
        "couplingInfo" : couplingInfo,

        "OSdefined" : list(osSequence) if osSequence else None,

        "iterTol" : setting('iterTol', 1e-4),
        "iterAtol" : setting('iterAtol', 1e-12),
        "iterMaxIter" : setting('iterMaxIter', 50),
        "iterRelax" : setting('iterRelax', 1.0),
        "iterAnderson" : setting('iterAnderson', 3),

        "iterSinkMax" : setting('iterSinkMax', 1e8),


        "iterSinkMode" : setting('iterSinkMode', 'linear'),


        "paths" : paths,
        "outputFormat" : outputFormat,
        "system" : setting('system', 1),


        "consoleDisplay" : display.canonical(setting('consoleDisplay', 'progressBar')),


        "speciationThreads": setting('speciationThreads', 1),
        "transportThreads": setting('transportThreads', 1),
        "coupledVariables" : setting('coupledVariables', None),
        "timeUnit" : setting('timeUnit', 's'),
        "geometry" : setting('geometry', 1),

        "coord" : ['x', 'y', 'z'][:setting('geometry', 1)],
        "chemistryModule" : setting('chemistryModule', 1),
        "transportModule" : setting('transportModule', 1),
        "firstStepEquilibrium" : setting('firstStepEquilibrium', False),
        'nonTrivialDecomposition' : setting('nonTrivialDecomposition', None),
        "preliminaryEquilibrium" : setting('preliminaryEquilibrium', False),
        'extractDBTime' : 0,
        'MultiCompoundTransport' : setting('MultiCompoundTransport', False),
        "initialConditions" : Path(setting('initialConditions', os.path.join(pathpycteInput, 'ic.txt'))),
        "dtpycte" : dtpycte,
        "output" : output,
        }
    timeUnits.secondsPerUnit(centralDict['timeUnit'])


    centralDict["commMtrx"], centralDict['coupledVariables'] = readInputFile(
        centralDict['initialConditions'], centralDict['coord'], centralDict['coupledVariables'])


    crossDep = setting('crossDependencies', None) or {}
    from . import crossDependenciesManager


    centralDict['crossDependencies'] = crossDependenciesManager.crossDep(centralDict, crossDep,
                                                                      centralDict['coupledVariables'])
    cd = centralDict['crossDependencies']

    for kind, solver in (('Speciation', couplingInfo[1]), ('Transport', couplingInfo[2])):
        if cd[f'ignored{kind}']:
            raise ValueError(f"crossDependencies['{kind.lower()}'] : {cd[f'ignored{kind}']} unknown for {solver}, "
                             f"which couples : {', '.join(cd[f'known{kind}'])}")

    missing = [n for n in cd['names'] if n not in centralDict['coupledVariables']]
    if missing:
        raise ValueError(f"crossDependencies {missing} are not in coupledVariables : a crossDependency is a coupled "
                         "variable (a column of the initial conditions) that is not a species")


    signed = {'pe', 'eh', 'e', 'h', 'chargebalance', 'charge_balance', 'charge', 'e-'}
    checked = [c for c in centralDict['coupledVariables']
               if c not in cd['names'] and str(c).lower() not in signed and c in centralDict['commMtrx'].columns]
    values = centralDict['commMtrx'][checked].to_numpy(dtype=float)
    negative = values < -1e-12 * np.maximum(np.abs(values).max(axis=0, initial=0.0), 1e-300)
    if negative.any():
        worst = {checked[j]: float(values[:, j].min()) for j in np.flatnonzero(negative.any(axis=0))}
        warningManager.warn(f"initial conditions {Path(centralDict['initialConditions']).name} : negative value(s) "
                            f"in {len(worst)} column(s) (not physical ; a speciation solver sets them to 0, i.e. creates mass) : "
                            + ", ".join(f"{name} {value:.3g} ({int(negative[:, checked.index(name)].sum())} node(s))"
                                        for name, value in list(worst.items())[:10]))

    for kind, solver in (('speciation', couplingInfo[1]), ('transport', couplingInfo[2])):
        inputs = crossDependenciesManager.byQuantity(cd[kind], 'input')
        for first, second in (('-la("e-")', 'Eh'),):
            if first in inputs and second in inputs:
                warningManager.warn(f"crossDependencies['{kind}'] : {inputs[first]} and {inputs[second]} both given to "
                                    f"{solver}, {inputs[first]} is used and {inputs[second]} is ignored")


    for kind, solver in (('speciation', couplingInfo[1]), ('transport', couplingInfo[2])):
        inputs = crossDependenciesManager.byQuantity(cd[kind], 'input')
        for quantity in ('tk', 'temperature(K)'):
            column = inputs.get(quantity)
            if column is None or column not in centralDict['commMtrx'].columns:
                continue
            values = centralDict['commMtrx'][column].to_numpy(dtype=float)
            if np.nanmin(values) < keywordValidation.MIN_KELVIN:
                raise ValueError(f"crossDependencies['{kind}'] : the column {column!r} is the temperature in K for "
                                 f"{solver}, but it goes down to {np.nanmin(values):g} K : °C values ? Every "
                                 "temperature is in K (298.15 for 25 °C)")

    if couplingInfo[1] == 'PhreeqcRM':
        outputsOnly = [n for n in cd['speciation']['output'] if n not in cd['speciation']['input']
                       and cd['speciation']['quantity'][n] in ('-la("H+")', '-la("e-")', 'Eh')]
        if outputsOnly:
            warningManager.info(f"crossDependencies['speciation'] : {outputsOnly} are outputs of PhreeqcRM only (not "
                                "imposed : the charge balance and the H, O totals fix them)")


    crossNames = cd['names']
    centralDict['systemSpecies'] = [s for s in centralDict['coupledVariables'] if s not in crossNames]
    given = setting('systemSpecies', None)
    if given:
        extra = [s for s in given if s not in centralDict['systemSpecies']]
        absent = [s for s in centralDict['systemSpecies'] if s not in given]
        if extra or absent:
            raise ValueError("systemSpecies is deduced (coupledVariables without the crossDependencies) ; the setting "
                             "given differs : " + " ; ".join(
                                 ([f"{extra} are not species (crossDependencies or not in coupledVariables)"] if extra else [])
                                 + ([f"{absent} are missing"] if absent else []))
                             + ". Remove the setting, or declare the non-species columns in crossDependencies")
        warningManager.warn("systemSpecies is obsolete (deduced from coupledVariables and crossDependencies) : ignored")


    centralDict.update({"anythingButSpecies" : [c for c in list(centralDict["commMtrx"].columns) if c not in centralDict['coupledVariables']]})

    display.configure(centralDict['consoleDisplay'])
    chemNames = ' + '.join(i.label for i in speciationInstances)
    trsptNames = ' + '.join(i.label for i in transportInstances)
    print(f"""
####  #  #  ####  #####  ####     {splittingLabel} splitting :
#  #  #  #  #       #    #        {chemNames}--->
####  ####  #       #    ####            <---{trsptNames}
#        #  #       #    #        {maxTime}{centralDict['timeUnit']} in {len(dtpycte)} steps        
#     ####  ####    #    ####     
       """, flush=True)


    renewalOn = False
    if setting('renewal', None):
        from . import renewal
        centralDict.update(renewal.setup(centralDict, setting('renewal')))
        renewalOn = True


    run = types.SimpleNamespace(inputPath=pathpycteInput, timeStep=timeStep, chargeGeometryCells=chargeGeometryCells,
                                comsolTags=comsolTags, defaultTransported=None)
    speciationName, transportName = centralDict['couplingInfo'][1], centralDict['couplingInfo'][2]


    isolated = set(multiple)


    if any(i.solver == 'xGEMS' for i in speciationInstances) and centralDict['speciationThreads'] > 1:
        warningManager.warm(centralDict['speciationThreads'], pinned=True, group='xGEMS')


    extracted = []
    for instance in speciationInstances:
        solverInstances.setup(centralDict, instance, 'speciation' in isolated,
                              lambda: SPECIATION_SOLVERS[instance.solver](centralDict, instance.scoped, run))
        extracted += [s for s in (solverInstances.value(centralDict, instance, 'transportedSpecies') or [])
                      if s not in extracted]
    defaultTransported = ([s for s in centralDict['systemSpecies'] if s in extracted] if extracted
                          else centralDict['systemSpecies'])
    mobileSpecies = set(extracted) if extracted else None

    run.defaultTransported = defaultTransported
    if 'transport' in isolated:
        for instance in transportInstances:
            if isinstance(instance.scoped.peek('saturation') if instance.scoped.given('saturation') else None, str) \
                    or (instance.scoped.given('gasVolume') and instance.scoped.peek('gasVolume') is not None):
                raise ValueError(f"solverInstances : {instance.label} : saturation = '<column>' and gasVolume (water "
                                 "content written by the chemistry) are not available with several transport instances")
            if instance.scoped.given('areaSchedule') and instance.scoped.peek('areaSchedule') is not None:
                raise ValueError(f"solverInstances : {instance.label} : areaSchedule is not available with several "
                                 "transport instances")
    for instance in transportInstances:
        solverInstances.setup(centralDict, instance, 'transport' in isolated,
                              lambda: TRANSPORT_SOLVERS[instance.solver](centralDict, instance.scoped, run))
    if 'transport' in isolated:
        centralDict['transportedSpecies'] = list(dict.fromkeys(
            s for i in transportInstances for s in solverInstances.value(centralDict, i, 'transportedSpecies')))
    speciationLauncher = {i.label: solverInstances.launcher(i) for i in speciationInstances}
    transportLauncher = {i.label: solverInstances.launcher(i) for i in transportInstances}

    speciationKey, transportKey = speciationInstances[0].label, transportInstances[0].label


    multiCompound = MULTI_COMPOUND.get(speciationName)
    if centralDict['MultiCompoundTransport'] and multiCompound is not None:
        multiCompound(centralDict, trsptSetting)

    for instance in transportInstances:
        if instance.solver != 'nativeTransport':
            continue
        with solverInstances.context(centralDict, instance):
            if (centralDict.get('NernstPlanck')
                    and not (centralDict.get('FickDiffusion') or centralDict.get('advection') or centralDict.get('ADE'))):
                valence = centralDict.get('speciesValence') or {}
                missing = [s for s in centralDict['transportedSpecies'] if s not in valence]
                if missing:
                    raise ValueError(f"{instance.label} : NernstPlanck needs the valence of every transported "
                                     f"species : speciesValence gives none for {missing} (0 for a neutral species)")
            _checkTransportNames(centralDict, None if centralDict['MultiCompoundTransport'] else mobileSpecies)


    if renewalOn:
        centralDict.update(renewal.finalize(centralDict))


    for instance in speciationInstances:
        if instance.solver == 'PhreeqcRM':
            from . import rmphreeqc
            with solverInstances.context(centralDict, instance):
                rmphreeqc.setup(centralDict)

    for label, solver, names in solverInstances.unread(instances):
        warningManager.warn(f"solverInstances : {label} : {', '.join(names)} not read by {solver} (setting of "
                            "another solver, or not used with these settings) : ignored")


    for message in outputManager.prepareFolders(pathpycteInput, centralDict['paths']):
        warningManager.warn(message)


    header = f"pycte : {centralDict['couplingInfo'][0]} {centralDict['couplingInfo'][1]}-{centralDict['couplingInfo'][2]}.\n"
    if declared:
        header += ("pycte : Solver instances : "
                   + ", ".join(f"{i.label} ({i.solver}, {i.role})" for i in instances) + "\n")
        for i in transportInstances:
            header += (f"pycte : {i.label} transports : "
                       + ", ".join(map(str, solverInstances.value(centralDict, i, 'transportedSpecies') or [])) + "\n")
    if osSequence is not None:
        header += f"pycte : OSdefined (fractions of dt) : {OSschemes.describe(osSequence, centralDict['couplingInfo'][1], centralDict['couplingInfo'][2])}\n"
    if setting("description", None): header += f"pycte : Description :\n{setting('description')}\n"

    if centralDict.get('chemPath'): header += f"pycte : Database : {os.path.abspath(os.path.join(pathpycteInput, str(centralDict['chemPath'])))}\n"
    header += f"pycte : Time steps ({centralDict['timeUnit']}) :\n{', '.join(str(dtt) for dtt in dtpycte)}.\n"

    header += settings.header()
    warningManager.start(header, centralDict)


    if centralDict.get('saturationColumn'):
        for label in speciationLauncher:
            speciationLauncher[label] = saturationSpeciation(speciationLauncher[label])

    def writeStepEnd(step=None):
        if outputManager.wanted(centralDict, 'stepEnd', step):
            outputManager.write(centralDict, centralDict["commMtrx"], 'stepEnd', 'StepEnd', step)

    loopStart = time.perf_counter()


    display.start(len(dtpycte), dtpycte[-1], loopStart)


    timeCrossDep = 'time' in centralDict['crossDependencies']['names']
    allLaunchers = {**speciationLauncher, **transportLauncher}
    for l,t in enumerate(dtpycte):
        if l==0: dt = t
        else: dt = t-dtpycte[l-1]

        if timeCrossDep:
            centralDict['commMtrx']['time'] = dt

        centralDict.update({
            "dtStep":dt,
            "tStep":t,
            "lStep":l,
            })

        display.stepPrint(f"#######  step #{l+1}/{len(dtpycte)}, dt = {dt}{centralDict['timeUnit']}  #######")

        if centralDict['preliminaryEquilibrium']:
            centralDict['beforeTrsptMtrx'] = centralDict["commMtrx"].copy()

        if centralDict["firstStepEquilibrium"] and l==0:
            centralDict["dtStep"] = 0
            if timeCrossDep:
                centralDict['commMtrx']['time'] = 0
            centralDict.update(speciationLauncher[speciationKey](centralDict))
            if centralDict['preliminaryEquilibrium']:
                centralDict['beforeTrsptMtrx'] = centralDict["commMtrx"].copy()
            centralDict["firstStepEquilibrium"]=False
            centralDict["dtStep"]=dt
            if timeCrossDep:
                centralDict['commMtrx']['time'] = dt
        if l == 0:
            writeStepEnd(0)
            pd.set_option('display.max_columns', None)


        OSschemes.step(centralDict,
                       transportLauncher[transportKey],
                       speciationLauncher[speciationKey],
                       t, dt, allLaunchers)

        writeStepEnd()


        if renewalOn:
            centralDict.update(renewal.apply(centralDict))

        warningManager.flush(centralDict)


        display.progress(l + 1, t)

    display.finish()

    outputManager.flush()
    warningManager.flush(centralDict)
    with open("warning.log", "a", encoding="utf-8") as f:
        f.write("pycte : Coupling completed\n")
        f.write(f"pycte : {centralDict['warningNbr']} warning(s) have occurred during the coupling\n\n")

    if centralDict['warningNbr']:
        print(f"Oh no, {centralDict['warningNbr']} warnings occurred :( ! See warning.log file.")


    waiting = sum(solverInstances.value(centralDict, i, 'COMSOLWaitingTime', 0) or 0
                  for i in transportInstances if i.solver == 'COMSOL')
    totalTime = time.perf_counter() - pyctestart - waiting

    def timeOf(instance, suffix):
        value = solverInstances.value(centralDict, instance, f"{instance.solver}{suffix}", 0) or 0
        if suffix == 'TotalTime' and instance.solver == 'COMSOL':
            value -= solverInstances.value(centralDict, instance, 'COMSOLWaitingTime', 0) or 0
        return value

    with open("warning.log", "a", encoding="utf-8") as warningLog:
        warningLog.write(f"pycte : Total coupling calculation time : {writeTime(totalTime)}\n")
        for i in instances:
            warningLog.write(f"{i.label} : Total {i.label} time : {writeTime(timeOf(i, 'TotalTime'))}\n")
        warningLog.write(f"pycte : Communication time between {' and '.join(i.label for i in instances)} : "
                         f"{writeTime(totalTime - sum(timeOf(i, 'TotalTime') for i in instances))}\n\n")
        for k, i in enumerate(instances):
            what = 'speciation' if i.role == 'speciation' else 'transport'
            warningLog.write(f"{i.label} : Wall clock time of total {what} calculation : {writeTime(timeOf(i, 'CalcTime_WallClock'))}\n")
            warningLog.write(f"{i.label} : Processor time of total {what} calculation : {writeTime(timeOf(i, 'CalcTime_ProcessorTime'))}\n")
            warningLog.write(f"{i.label} : Wall clock time of interfacing data : {writeTime(timeOf(i, 'InterfTime_WallClock'))}\n")
            if k == 0 and centralDict["extractDBTime"]:
                warningLog.write(f"{i.label} : Database extraction : {writeTime(centralDict['extractDBTime'])}\n")
            warningLog.write(f"{i.label} : Initialisation time : {writeTime(timeOf(i, 'InitTime'))}\n\n")
        for i in transportInstances:
            if i.solver == 'COMSOL':
                warningLog.write(f"{i.label} : Licence waiting time: {writeTime(solverInstances.value(centralDict, i, 'COMSOLWaitingTime', 0))} (this may only apply for shared licences between users)\n")


    if setting("description", None): print(f"Description = {setting('description')}")
    print(f"Total coupling time : {writeTime(totalTime, 2)}")


def _preloadPhreeqC(centralDict, setting):
    try:
        def peek(name):
            return setting.peek(name) if setting.given(name) else None
        knobs, rates = peek('knobs'), peek('kineticRates')
    except AttributeError:
        return
    from . import phreeqc
    count = 1 + (1 if rates else 0)
    threads = centralDict.get('speciationThreads') or 1
    if threads > 1:
        nodes = len(centralDict['commMtrx']) if isinstance(centralDict.get('commMtrx'), pd.DataFrame) else 0
        if nodes:
            chunk = int(np.ceil(nodes / threads))
            count += len(range(0, nodes, chunk))
    elif phreeqc.phreeqc is None:
        count += 1
    phreeqc.preloadIPhreeqc(centralDict['chemPath'], knobs, rates, count)


def _speciationPhreeqC(centralDict, setting, run):
    centralDict['phasesAsPrimary'] = setting('phasesAsPrimary', True)
    centralDict['chemPath'] = Path(setting('chemPath', os.path.join(run.inputPath, 'phreeqc.dat')))
    from . import phreeqc
    from . import extractDB


    centralDict['chemPath'] = phreeqc.prepareDatabase(
        centralDict['chemPath'], run.inputPath,
        {key: setting(key, None) for key in phreeqc.DATABASE_KEYWORDS},
        setting("fixpH", None), setting("fixedPhases", None))
    _preloadPhreeqC(centralDict, setting)
    centralDict.update(extractDB.extract(centralDict))

    speciationLauncher = {'PhreeqC': phreeqc.spct}

    centralDict.update({
    "current" : setting('current', None),
    "SI" : _perPhase(setting, "SI", centralDict['primarySpecies']['phases'], 0),
    "mineralReversibility" : _perPhase(setting, "mineralReversibility", centralDict['primarySpecies']['phases'], ""),
    "cutoffs" : {'solution' : setting('cutoffAq', 1e-20),
                'phases' : setting('cutoffPha', -1e-99),
                'exchange' : setting('cutoffExch', 1e-20),
                'surface' : setting('cutoffSurf', 1e-20)},

    "fixpH": setting("fixpH", None),


    "fixedPhases": setting("fixedPhases", None),

    "knobs": setting("knobs", None),
    "userVarBool": setting("userVarBool", {}),
    "userVarList": setting("userVarList", {}),
    "chargeGeometryCells" : run.chargeGeometryCells,
    "solMod" : setting('solMod', False),
    "step_divide" : setting('step_divide', None),
    "densityPhreeqC" : setting('densityPhreeqC', 1),
    "speciesCharge" : setting("speciesCharge", ['pH']),
    "speciesChargeGeometry" : setting('speciesChargeGeometry', None),
    "speciationCharge" : setting("speciationCharge", False),
    "pHdefault" : setting("pHdefault", 7),
    "tempDefault" : setting("tempDefault", 298.15),
    "electrodeDistance" : setting("electrodeDistance", None),
    "catholyte" : setting("catholyte", None),
    "anolyte" : setting("anolyte", None),
    "solModCharge" : setting("solModCharge", 0),
    "water" : setting('water', False),
    "kinetics" : setting('kinetics', False),

    "kineticRates" : setting('kineticRates', None),
    'supplementarySolution' : setting('supplementarySolution', None),
    "surfaceCounterIons" : setting('surfaceCounterIons', False),
    "beforeTrsptMtrx" : pd.DataFrame(),
    "kineticsSpecies" : setting('kineticsSpecies', None),
    "PhreeqCCalcTime_WallClock": 0,
    "PhreeqCCalcTime_ProcessorTime": 0,
    "PhreeqCInterfTime_WallClock": 0,
    "PhreeqCInitTime" : 0,
    "PhreeqCTotalTime" : 0,
    })


    if centralDict['kinetics'] and centralDict['kineticsSpecies']:
        phreeqc.kineticsRates(phreeqc.kineticsBlocks(centralDict['kinetics']), centralDict['kineticsSpecies'])

        centralDict['kineticsM0'] = centralDict['commMtrx'][[k for k in centralDict['kineticsSpecies']
                                                             if k in centralDict['commMtrx']]].copy()


    if centralDict['speciationCharge']:
        charged = centralDict['speciesCharge'] or []
        candidates = [charged] if isinstance(charged, str) else list(charged)
        for _, spc in centralDict['speciesChargeGeometry'] or []:
            candidates += [spc] if isinstance(spc, str) else list(spc or [])
        unknown = [s for s in candidates if phreeqc.chargeTarget(centralDict, s) is None]
        if unknown:
            raise ValueError(f"speciesCharge / speciesChargeGeometry : {unknown} are neither pH nor a species of the "
                             f"solution in {centralDict['chemPath']} (a master species such as Cl or C(+4), or a "
                             "coupled species such as Cl- or CO3-2) : no charge balance could be put on them")


    if centralDict['kineticRates']:
        checker = phreeqc.takeIPhreeqc(centralDict)
        if checker is not None:
            checker.destroy_iphreeqc()
        else:
            checker = phreeqc.newIPhreeqc()
            try:
                phreeqc.loadDatabase(checker, centralDict)
            finally:
                checker.destroy_iphreeqc()


    centralDict['molesStorage'] = (bool(setting('molesStorage', True))
                                   and (centralDict['solMod'] or centralDict['MultiCompoundTransport']))
    if centralDict['molesStorage']:
        centralDict['cellWaterMass'] = (centralDict['commMtrx']['H2O'].to_numpy(dtype=float) / 55.50868
                                        if 'H2O' in centralDict['commMtrx'] else np.ones(len(centralDict['commMtrx'])))


    centralDict['phreeqcRun'] = time.time_ns()


    if not centralDict['MultiCompoundTransport']:
        phreeqc.checkOutputNames(centralDict)
    return speciationLauncher['PhreeqC']


def _speciationPhreeqcRM(centralDict, setting, run):
    centralDict['phasesAsPrimary'] = setting('phasesAsPrimary', True)
    centralDict['chemPath'] = Path(setting('chemPath', os.path.join(run.inputPath, 'phreeqc.dat')))
    from . import phreeqc
    from . import rmphreeqc
    centralDict['chemPath'] = phreeqc.prepareDatabase(
        centralDict['chemPath'], run.inputPath,
        {key: setting(key, None) for key in phreeqc.DATABASE_KEYWORDS},
        setting("fixpH", None), setting("fixedPhases", None))
    rmphreeqc.extract(centralDict)

    speciationLauncher = {'PhreeqcRM': rmphreeqc.spct}

    centralDict.update({
    "SI" : _perPhase(setting, "SI", centralDict['primarySpecies']['phases'], 0),
    "mineralReversibility" : _perPhase(setting, "mineralReversibility", centralDict['primarySpecies']['phases'], ""),
    "cutoffs" : {'solution' : setting('cutoffAq', 1e-20),
                'phases' : setting('cutoffPha', -1e-99),
                'exchange' : setting('cutoffExch', 1e-20),
                'surface' : setting('cutoffSurf', 1e-20)},
    "fixpH": setting("fixpH", None),
    "fixedPhases": setting("fixedPhases", None),
    "knobs": setting("knobs", None),
    "userVarBool": setting("userVarBool", {}),
    "userVarList": setting("userVarList", {}),
    "solMod" : setting('solMod', False),
    "step_divide" : setting('step_divide', None),
    "speciationCharge" : setting("speciationCharge", False),
    "tempDefault" : setting("tempDefault", 298.15),
    "pHdefault" : setting("pHdefault", 7),
    "water" : setting('water', False),
    "kinetics" : setting('kinetics', False),
    "kineticRates" : setting('kineticRates', None),
    "kineticsSpecies" : setting('kineticsSpecies', None),
    "PhreeqcRMCalcTime_WallClock": 0,
    "PhreeqcRMCalcTime_ProcessorTime": 0,
    "PhreeqcRMInterfTime_WallClock": 0,
    "PhreeqcRMInitTime" : 0,
    "PhreeqcRMTotalTime" : 0,
    })


    if centralDict['kinetics'] and centralDict['kineticsSpecies']:
        phreeqc.kineticsRates(phreeqc.kineticsBlocks(centralDict['kinetics']), centralDict['kineticsSpecies'])
        centralDict['kineticsM0'] = centralDict['commMtrx'][[k for k in centralDict['kineticsSpecies']
                                                             if k in centralDict['commMtrx']]].copy()


    centralDict['molesStorage'] = (bool(setting('molesStorage', True))
                                   and (centralDict['solMod'] or centralDict['MultiCompoundTransport']))
    if centralDict['molesStorage']:
        centralDict['cellWaterMass'] = (centralDict['commMtrx']['H2O'].to_numpy(dtype=float) / 55.50868
                                        if 'H2O' in centralDict['commMtrx'] else np.ones(len(centralDict['commMtrx'])))

    return speciationLauncher['PhreeqcRM']


def _speciationXGEMS(centralDict, setting, run):
    centralDict.update({
    "tempDefault" : setting("tempDefault", 298.15),
    "pressureDefault" : setting("pressureDefault", 101325.0),
    "chemPath" : Path(setting('chemPath', os.path.join(run.inputPath, 'dat.lst'))).resolve(),
    "xGEMSClockTime" : 0,
    "xGEMSPrcsTime" : 0,
    "xGEMSCalcTime_WallClock": 0,
    "xGEMSCalcTime_ProcessorTime": 0,
    "xGEMSInterfTime_WallClock": 0,
    "xGEMSInitTime" : 0,
    "xGEMSTotalTime" : 0,
    "xGEMSModule" : None,
    "xGEMSSolverMode" : (setting("xGEMSSolverMode", None) or '').strip().lower() or None,
    "xGEMSRunId" : uuid.uuid4().hex,})

    from . import extractDB

    centralDict.update(extractDB.extract(centralDict))

    centralDict.update({
    "transportedIC" : [s for s in centralDict['independentComponents'] if s not in ['Zz'] + centralDict['crossDependencies']['speciation']['total']]
    })

    from . import gems

    speciationLauncher = {'xGEMS': gems.spct}


    centralDict['gemsEnginePath'] = gems.workingCopy(centralDict['chemPath'], run.inputPath)

    os.chdir(run.inputPath)
    return speciationLauncher['xGEMS']


def _speciationORCHESTRA(centralDict, setting, run):
    from . import orchestra
    speciationLauncher = {
        'ORCHESTRA': orchestra.spct}

    centralDict.update({
    "firstIC" : setting("firstIC", None),
    "chemPath" : Path(setting('chemPath', os.path.join(run.inputPath, 'chemistry1.inp'))),
    "primarySpecies" : [setting("primarySpeciesAq", []),
                       setting("primarySpeciesPha", []),
                       setting("primarySpeciesSurf", []),
                       setting("primarySpeciesExch", []),
                       setting("primarySpeciesPhantom", ['OH','H']),
                       (setting("primarySpeciesAq", []) + setting("primarySpeciesPha", []) +
                        setting("primarySpeciesSurf", [])+setting("primarySpeciesExch", []))
                       ],
    "phases" : setting("phases", []),
    "waterMass" : setting("waterMass", [1]*len(centralDict['commMtrx'])),
    "primarySpeciesExchSorbed" :  setting("primarySpeciesExchSorbed", {}),
    "couplingFormalism" : setting("couplingFormalism", 'tot'),
    "orchestraCutOff" : setting("orchestraCutOff", None),
    "OrchestraMemory" : setting("OrchestraMemory", True),
    "ORCHESTRACalcTime_WallClock": 0,
    "ORCHESTRACalcTime_ProcessorTime": 0,
    "ORCHESTRAInterfTime_WallClock": 0,
    "ORCHESTRAInitTime" : 0,
    "ORCHESTRATotalTime" : 0,
    "inputVariableOrchestra": setting("inputVariableOrchestra", None),
    'stoichUser' : setting("stoich", None),
    "inputVariableOrchestraSpecies": [
        s
        for s in (setting("inputVariableOrchestra", None) or [])
        if s not in centralDict["crossDependencies"]["speciation"]["total"]
    ],
    'outputVariableOrchestra': setting("outputVariableOrchestra", None)
    })

    from . import extractDB
    centralDict.update(extractDB.extract(centralDict))


    from .parse_reactions import build_stoich_matrix


    stoich = build_stoich_matrix(centralDict['reactions'], centralDict['primary_entities'], centralDict['systemSpecies'])


    cols = [s for s in centralDict['systemSpecies'] if s not in centralDict['phases']]
    notSpecies = [s for s in setting("colAq", cols) if s not in centralDict['systemSpecies']]
    if notSpecies:
        raise ValueError(f"colAq : {notSpecies} are not species (coupledVariables without the crossDependencies)")

    if centralDict['stoichUser']:
        for k in centralDict['stoichUser']:
            stoich.loc[k] = centralDict['stoichUser'][k]


    user = set(centralDict['stoichUser'] or {})
    ic = centralDict['commMtrx']
    unknown = [s for s in centralDict['systemSpecies'] if s in stoich.index and s not in user
               and not stoich.loc[s].to_numpy().any()
               and not (s in ic.columns and not ic[s].to_numpy(dtype=float).any())]
    if unknown:
        raise ValueError(f"ORCHESTRA : {unknown} are not species of {centralDict['chemPath']} (no composition in its "
                         "primary entities) : their mass would be lost at the first step. Give the names of the .inp, "
                         "add these species to it (@species, @logKreaction, ...) or give their composition with "
                         "stoichUser = {species: {primary entity: coefficient}}")


    centralDict.update({


    'stoich': stoich,
    "colAq": setting("colAq", cols),
    })
    return speciationLauncher['ORCHESTRA']


def _speciationNativeKinetics(centralDict, setting, run):
    from . import nativeKinetics
    speciationLauncher = {
        'nativeKinetics': nativeKinetics.spct}

    centralDict.update({"kineticReactions" : setting("kineticReactions", None),

                        "kineticMethod" : setting("kineticMethod", 'LSODA'),
                        "kineticRtol" : setting("kineticRtol", 1e-9),
                        "kineticAtol" : setting("kineticAtol", 1e-14),

                        "kineticChunkSize" : setting("kineticChunkSize", None),

                        "kineticCheckMB" : setting("kineticCheckMB", False),
                        "kineticTolMB" : setting("kineticTolMB", 1e-9),
                        "nativeKineticsInterfTime_WallClock": 0,
                        "nativeKineticsCalcTime_WallClock": 0,
                        "nativeKineticsCalcTime_ProcessorTime": 0,
                        "nativeKineticsTotalTime": 0,
                        "nativeKineticsInitTime": 0,
                        })
    return speciationLauncher['nativeKinetics']


def _speciationMonod(centralDict, setting, run):
    from . import monod
    centralDict.update(monod.setup(centralDict, setting("monodReactions", None)))
    centralDict.update({"monodInterfTime_WallClock": 0, "monodCalcTime_WallClock": 0,
                        "monodCalcTime_ProcessorTime": 0, "monodTotalTime": 0, "monodInitTime": 0})
    return monod.spct


def _speciationNativeSpeciation(centralDict, setting, run):
    from . import call
    speciationLauncher = {
        'nativeSpeciation': call.spct}
    centralDict.update({
        'MultiCompoundTransport' : setting("MultiCompoundTransport", False),
        "chemistry" :  setting("chemistry", None),
        "chemPath" : setting("chemPath", None),
        "nativeSpeciationCalcTime_WallClock": 0,
        "nativeSpeciationCalcTime_ProcessorTime": 0,
        "nativeSpeciationInterfTime_WallClock": 0,
        "nativeSpeciationInitTime" : 0,
        "nativeSpeciationTotalTime" : 0,})


    centralDict['molesStorage'] = (bool(setting('molesStorage', True))
                                   and 'H2O' in centralDict['commMtrx'])
    if centralDict['molesStorage']:
        centralDict['cellWaterMass'] = centralDict['commMtrx']['H2O'].to_numpy(dtype=float) / 55.50868

    if centralDict['chemistry'] is not None:
        call.checkColumns(centralDict)
    return speciationLauncher['nativeSpeciation']


def _speciationNone(centralDict, setting, run):
    speciationLauncher = {'none': lambda cd: {}}
    centralDict.update({f"none{k}": 0 for k in ("CalcTime_WallClock", "CalcTime_ProcessorTime",
                                                "InterfTime_WallClock", "InitTime", "TotalTime")})
    return speciationLauncher['none']


def _transportCOMSOL(centralDict, setting, run):
    from . import comsol

    transportLauncher = {
        "COMSOL": comsol.trspt,
    }

    centralDict.update({
    "trsptPath" : Path(setting('trsptPath', os.path.join(run.inputPath, 'comsol.mph'))),
    "comsolTags" : [setting('comsolComp', 'comp1'),
                   setting('comsolIntFunction', 'int1'),
                   setting("comsolStudy", 'std1'),
                ],
    "outputComsol": [],

    "comsolReactionTerms" : setting('comsolReactionTerms', False),
    "comsolRetry" : setting('comsolRetry', None),
    "transportedSpecies" : setting('transportedSpecies', run.defaultTransported),
    "COMSOLCalcTime_WallClock": 0,
    "transportThreads" : setting('transportThreads', None),
    "COMSOLCalcTime_ProcessorTime": 0,
    "COMSOLInterfTime_WallClock": 0,
    "COMSOLInitTime" : 0,
    "COMSOLTotalTime" : 0,
    "COMSOLWaitingTime" : 0
    })


    centralDict['outputComsol'] = list(run.comsolTags)
    return transportLauncher['COMSOL']


def _transportNativeTransport(centralDict, setting, run):
    from . import nativeTransport

    transportLauncher = {
        "nativeTransport": nativeTransport.trspt,
    }
    bcSchedule = nativeTransport.boundarySchedule(setting('boundaryConditions', ['flux', 'flux']))

    centralDict.update({
        "velocity" : setting('velocity', 0),
        "advection" : setting('advection', None),
        "transportedSpecies" : setting('transportedSpecies', run.defaultTransported),
        "FickDiffusion" : setting('FickDiffusion', None),
        "porousTransport" : setting('porousTransport', None),
        "ADE" : setting('ADE', None),
        'adeSolver' : setting('adeSolver', 'explicit'),
        'adeSubSteps' : setting('adeSubSteps', 1),
        'adeTimeScheme' : setting('adeTimeScheme', 'euler'),
        'dispersionInTransport' : True,
        "dispersivity" : setting('dispersivity', 0),
        "firstBoundary" : setting('firstBoundary', {cle: 0 for cle in centralDict['coupledVariables']}),
        "secondBoundary" : setting('secondBoundary', {cle: 0 for cle in centralDict['coupledVariables']}),


        "boundaryConditions" : [entries[0][1] for entries in bcSchedule],
        "boundarySchedule" : bcSchedule if any(len(entries) > 1 for entries in bcSchedule) else None,

        "boundaryTransferCoeff" : setting('boundaryTransferCoeff', 0.0),


        "activityGradient" : setting('activityGradient', False),
        "activityDatabase" : setting('activityDatabase', None),

        "advectionScheme" : setting('advectionScheme', 'upwind'),
        "diffusionScheme" : 'fick',
        "porosity" : (
                np.array([setting("porosity",1)] * len(centralDict["commMtrx"]))
                if isinstance(setting("porosity", 1), (int, float))
                else np.array(setting("porosity", [1] * len(centralDict["commMtrx"])))
            ),
        "area" : np.array(setting('area', [1]*len(centralDict["commMtrx"]))),
        "nativeTransportCalcTime_WallClock": 0,
        "nativeTransportCalcTime_ProcessorTime": 0,
        "nativeTransportInterfTime_WallClock": 0,
        "nativeTransportTotalTime" : 0,
        'nativeTransportInitTime' : 0,
        'coordinateSystem' : setting('coordinateSystem', 'cartesian'),
        'cylinderHeight' : setting('cylinderHeight', 1),

        'imposedCurrent' : setting('imposedCurrent', None),
        'imposedCurrentDensity' : setting('imposedCurrentDensity', None),
        'imposedVoltage' : setting('imposedVoltage', None),
        'rampPotential' : setting('rampPotential', None),
        'temperature' : setting('temperature', 298.15),

        'electroOsmoticPermeability' : setting('electroOsmoticPermeability', 0),
        'permeability' : setting('permeability', 1e-19),
        'viscosity' : setting('viscosity', 8.9e-4 ),
        'hydraulicBoundary' : setting('hydraulicBoundary', 'open'),
        'boundaryPressure' : setting('boundaryPressure', [0.0, 0.0] ),


        'NernstPlanck' : setting('NernstPlanck', False),
        'speciesValence' : setting('speciesValence', {}),
        'speciesDiffCoeff' : setting('speciesDiffCoeff', {}),
        'speciesPorosity' : setting('speciesPorosity', {}),

        'crossDiffusion' : setting('crossDiffusion', None),
        'cflSafety' : setting('cflSafety', 0.9),
        'maxSubCycling' : setting('maxSubCycling', 100000),
        'electrodeReactions' : setting('electrodeReactions', None),
        'electrodeVolume' : setting('electrodeVolume', None),

        'electrodeNodes' : setting('electrodeNodes', None),
        'electrodeVoltageDrop' : setting('electrodeVoltageDrop', 0.0),


        'voltageDrop' : setting('voltageDrop', False),


        'electrodeResistance' : setting('electrodeResistance', None),


        'targetVoltage' : setting('targetVoltage', None),
        'waterEquilibrium' : setting('waterEquilibrium', None),
        'Kw' : setting('Kw', 1.0e-14),
        'electrodeKinetics' : setting('electrodeKinetics', 'faraday'),
        'electrodeArea' : setting('electrodeArea', None),
        'npSolver' : setting('npSolver', 'explicit'),
        'npImplicitMaxChange' : setting('npImplicitMaxChange', 0.1),
        'npImplicitAtol' : setting('npImplicitAtol', 1e-6),
        'npImplicitMaxIter' : setting('npImplicitMaxIter', 30),


        'nahed' : setting('nahed', None),


        'nahedEpsilon' : setting('nahedEpsilon', 1e-9),


        'donnan' : setting('donnan', None),
        })

    nNodes = len(centralDict["commMtrx"])
    for key in ('speciesDiffCoeff', 'speciesPorosity'):
        perSpecies = centralDict[key] or {}
        if not isinstance(perSpecies, dict):
            raise ValueError(f"{key} must be a dict " + "{species: value}, got a "
                             + type(perSpecies).__name__ + " -> a missing ':' inside the braces makes it a set")
        resolved = {}
        for spc, val in perSpecies.items():
            val = np.asarray(val, dtype=float)
            if val.ndim == 0:
                val = np.full(nNodes, float(val))
            elif len(val) != nNodes:
                raise ValueError(f"{key}['{spc}'] has {len(val)} values, expected {nNodes} (one per node)")
            resolved[spc] = val
        centralDict[key] = resolved

    tempDiffCoeff = setting('diffCoeff', 0)


    for key, value in (('porosity', centralDict['porosity']), ('area', centralDict['area']),
                       ('diffCoeff', tempDiffCoeff)):
        if np.ndim(value) > 0 and np.size(value) != nNodes:
            raise ValueError(f"{key} has {np.size(value)} values, expected {nNodes} (one per node of the initial "
                             "conditions) or a single number")
    x = centralDict["commMtrx"][centralDict['coord']].copy().to_numpy().reshape(-1)
    if len(x) < 2:
        raise ValueError(f"nativeTransport : the initial conditions have {len(x)} node(s) : a 1D column of at least 2 "
                         "nodes is needed (one line per node, x first)")


    f_left = np.zeros(len(centralDict["commMtrx"]))
    f_right = np.zeros(len(centralDict["commMtrx"]))

    f_left[1:]   = x[1:] - x[:-1]
    f_right[:-1] = x[1:] - x[:-1]

    centralDict.update({'f_right' : f_right, 'f_left' : f_left})
    dx = np.diff(x)

    dx_flux = x[1:] - x[:-1]
    nodeSize = np.empty(len(x))
    nodeSize[1:-1] = (x[2:] - x[:-2]) / 2
    nodeSize[0]    = (x[1]  - x[0])
    nodeSize[-1]   = (x[-1] - x[-2])
    centralDict.update({"x": x,
                        "dx" : dx,
                        "dx_flux" : dx_flux,
                        'nodeSize': nodeSize,
                        'centralDictCoord' : centralDict["commMtrx"][centralDict['coord']].copy()})


    dt = timeUnits.toSeconds(run.timeStep, centralDict['timeUnit'])


    n_adv = 1
    npMaxSubStep = np.inf

    if isinstance(tempDiffCoeff, (int,float)):
        centralDict['diffCoeff'] = np.full(len(centralDict["commMtrx"]),tempDiffCoeff)
    else:
        centralDict['diffCoeff'] = tempDiffCoeff


    saturationSetting = setting('saturation', 1)
    centralDict['saturationColumn'] = None
    if isinstance(saturationSetting, str):
        if saturationSetting not in centralDict['commMtrx'].columns:
            raise ValueError(f"saturation = '{saturationSetting}' : no such column in the initial conditions")
        if saturationSetting not in centralDict['crossDependencies']['speciation']['total']:
            raise ValueError(f"saturation = '{saturationSetting}' : the column must be a crossDependency of the speciation "
                             "(crossDependencies = {'speciation': [..., '" + saturationSetting + "']})")
        if saturationSetting in centralDict['transportedSpecies']:
            raise ValueError(f"saturation = '{saturationSetting}' : the column cannot be a transported species")
        centralDict['saturationColumn'] = saturationSetting
        saturationSetting = centralDict['commMtrx'][saturationSetting].to_numpy(dtype=float)
    saturation = np.asarray(saturationSetting, dtype=float)
    if saturation.ndim == 0:
        saturation = np.full(len(centralDict["commMtrx"]), float(saturation))
    elif len(saturation) != len(centralDict["commMtrx"]):
        raise ValueError(f"saturation has {len(saturation)} values, expected {len(centralDict['commMtrx'])} (one per node)")
    if not np.all(np.isfinite(saturation)) or np.any(saturation <= 0) or np.any(saturation > 1):
        raise ValueError("saturation must be in ]0, 1] (liquid saturation S_L, water content = porosity * S_L)")
    centralDict['saturation'] = saturation
    centralDict['saturationPrevious'] = saturation.copy() if centralDict['saturationColumn'] else None


    tortuosity = setting('tortuosity', 1)
    centralDict['tortuosityMode'] = None
    centralDict['diffCoeffWater'] = np.asarray(centralDict['diffCoeff'], dtype=float).copy()
    centralDict['speciesDiffCoeffWater'] = {spc: val.copy() for spc, val in centralDict['speciesDiffCoeff'].items()}
    if isinstance(tortuosity, str):
        centralDict['tortuosityMode'] = 'millington-quirk'
        if tortuosity.replace('_', '-').replace(' ', '-').lower() not in ('millington-quirk', 'millingtonquirk'):
            raise ValueError(f"unknown tortuosity '{tortuosity}' : give a number in ]0, 1], one value per node, "
                             "or 'millington-quirk'")
        porosity0 = np.asarray(centralDict['porosity'], dtype=float)
        if np.any(porosity0 <= 0) or np.any(porosity0 > 1):
            raise ValueError("tortuosity = 'millington-quirk' needs a porosity in ]0, 1]")
        tortuosity = porosity0 ** (1.0 / 3.0) * saturation ** (7.0 / 3.0)
    tortuosity = np.asarray(tortuosity, dtype=float)
    if tortuosity.ndim == 0:
        tortuosity = np.full(len(centralDict["commMtrx"]), float(tortuosity))
    elif len(tortuosity) != len(centralDict["commMtrx"]):
        raise ValueError(f"tortuosity has {len(tortuosity)} values, expected {len(centralDict['commMtrx'])} (one per node)")
    if np.any(tortuosity <= 0) or np.any(tortuosity > 1):
        raise ValueError("tortuosity must be in ]0, 1] (PFLOTRAN convention : De = porosity * tortuosity * Dw)")
    centralDict['tortuosity'] = tortuosity
    centralDict['diffCoeff'] = tortuosity * np.asarray(centralDict['diffCoeff'], dtype=float)
    centralDict['speciesDiffCoeff'] = {spc: tortuosity * val for spc, val in centralDict['speciesDiffCoeff'].items()}


    meshing = setting('meshing', 0)
    if not meshing :
        x = np.asarray(x)


        if np.any(dx <= 0) or not np.allclose(dx, dx[0], rtol=1e-3, atol=0):
            k = int(np.argmax(np.abs(dx - dx[0])))
            raise ValueError(f"without meshing, x must be strictly increasing and uniform (x[1] - x[0] = {dx[0]:.6g}, "
                             f"x[{k+1}] - x[{k}] = {dx[k]:.6g}) : give meshing = [(nb1, width1), (nb2, width2), ...] "
                             "for a non-uniform mesh")
        width = x[1] - x[0]
        zones = [(len(x), width)]
        dxHalfCell = np.concatenate([np.full(nb, width / 2) for nb, width in zones])
    else:
        if any(int(nb) != nb or nb <= 0 or not width > 0 for nb, width in meshing):
            raise ValueError(f"meshing must be a list of (number of cells > 0, cell width > 0) (got {meshing})")
        dxHalfCell = np.concatenate([np.full(int(nb), width/2) for nb, width in meshing])
        if len(dxHalfCell) != len(x):
            raise ValueError(f"meshing has {len(dxHalfCell)} cells, expected {len(x)} (one per node)")
        gap = dxHalfCell[:-1] + dxHalfCell[1:]
        if not np.allclose(dx, gap, rtol=1e-3, atol=0):
            k = int(np.argmax(np.abs(dx - gap) / gap))
            raise ValueError(f"x does not match meshing : x[{k+1}] - x[{k}] = {dx[k]:.6g}, expected {gap[k]:.6g} "
                             "= (width_k + width_k+1) / 2 (nodes at the centre of their cell)")
        centralDict['nodeSize'] = 2 * dxHalfCell

    centralDict.update({'dxHalfCell': dxHalfCell})


    gasVolume = setting('gasVolume', None)
    centralDict['gasVolumeColumn'] = None
    if gasVolume is not None:
        if not centralDict['saturationColumn']:
            raise ValueError("gasVolume needs saturation = '<column>' : the saturation column computed from the gas volume "
                             "(crossDependency of the speciation)")
        if gasVolume not in centralDict['commMtrx'].columns:
            raise ValueError(f"gasVolume = '{gasVolume}' : no such column in the initial conditions")
        if gasVolume in centralDict['transportedSpecies']:
            raise ValueError(f"gasVolume = '{gasVolume}' : the column cannot be a transported species")
        centralDict['gasVolumeColumn'] = gasVolume
        saturation = nativeTransport.saturationFromGas(centralDict)
        centralDict['commMtrx'][centralDict['saturationColumn']] = saturation
        centralDict['saturation'] = saturation
        centralDict['saturationPrevious'] = saturation.copy()


    areaSetting = setting('areaSchedule', None)
    centralDict['areaSchedule'] = None
    if areaSetting is not None:
        coord = str(centralDict.get('coordinateSystem') or 'cartesian').lower()
        if coord != 'cartesian':
            raise ValueError(f"areaSchedule : coordinateSystem = '{coord}' does not use the area (shell surfaces) : "
                             "areaSchedule is available in cartesian coordinates only")
        if centralDict['saturationColumn'] or centralDict['gasVolumeColumn']:
            raise ValueError("areaSchedule is not implemented with a saturation written by the chemistry "
                             "(saturation = '<column>', gasVolume)")
        donnanCfg = centralDict.get('donnan')
        if isinstance(donnanCfg, dict) and str(donnanCfg.get('coupling', 'free')).lower() == 'totals':
            raise ValueError("areaSchedule is not implemented with donnan coupling = 'totals'")
        base = np.array(np.broadcast_to(np.asarray(centralDict['area'], dtype=float), (nNodes,)))
        centralDict.update({'area': base, 'areaBase': base, 'areaActive': base,
                            'areaSchedule': nativeTransport.areaSchedule(areaSetting, base) or None})


    useNernstPlanck = bool(centralDict['NernstPlanck']) and not (
        centralDict['FickDiffusion'] or centralDict['advection'] or centralDict['ADE'])

    if useNernstPlanck and str(centralDict.get('npSolver') or 'explicit').lower() == 'explicit':
        speciesDiffCoeff = centralDict['speciesDiffCoeff'] or {}
        speciesPorosity = centralDict['speciesPorosity'] or {}
        nNodes = len(centralDict["commMtrx"])
        dt_diff = np.inf
        limitingSpecies = None

        for spc in centralDict['transportedSpecies']:
            D_spc = np.asarray(speciesDiffCoeff.get(spc, centralDict['diffCoeff']), dtype=float)
            th_spc = np.asarray(speciesPorosity.get(spc, centralDict['porosity']), dtype=float)
            if D_spc.ndim == 0:
                D_spc = np.full(nNodes, float(D_spc))
            if th_spc.ndim == 0:
                th_spc = np.full(nNodes, float(th_spc))


            dt_spc = np.inf
            for areaNodes in [centralDict['area']] + [a for _, a in centralDict.get('areaSchedule') or ()]:
                cond = th_spc * areaNodes * D_spc
                with np.errstate(divide='ignore', invalid='ignore'):
                    R = dxHalfCell / np.where(cond > 0, cond, 1.0)
                R[cond <= 0] = np.inf
                R_sum = R[:-1] + R[1:]
                T_interface = np.zeros(len(cond) - 1)
                finite_R = np.isfinite(R_sum) & (R_sum > 0)
                T_interface[finite_R] = 1000.0 / R_sum[finite_R]

                T_sum = np.zeros(len(cond))
                T_sum[:-1] += T_interface
                T_sum[1:] += T_interface

                storage = 1000.0 * np.asarray(centralDict['nodeSize'], dtype=float) \
                          * np.asarray(areaNodes, dtype=float) * th_spc
                with np.errstate(divide='ignore', invalid='ignore'):
                    dt_node = np.where(T_sum > 0, storage / np.where(T_sum > 0, T_sum, 1.0), np.inf)
                dt_spc = min(dt_spc, float(np.min(dt_node)))
            if dt_spc < dt_diff:
                dt_diff = dt_spc
                limitingSpecies = spc

        dt_diff *= centralDict['cflSafety']

        if np.isfinite(dt_diff) and dt_diff > 0:
            npMaxSubStep = dt_diff
            if dt > dt_diff:
                n_diff = int(np.ceil(dt / dt_diff))
                print(f"Sub-cycling Nernst-Planck : dt_max={writeTime(dt_diff,4)} (limiting species : "
                      f"{limitingSpecies}), i.e. {n_diff} sub-steps for timeStep ; the number of sub-steps is "
                      "recomputed at every transport call from its actual duration")


    centralDict.update({'npMaxSubStep' : npMaxSubStep,

                        'npCflSafety' : centralDict['cflSafety'],
                        'subCyclingAdv' : n_adv})
    return transportLauncher['nativeTransport']


def _transportPFLOTRAN(centralDict, setting, run):
    from . import pflotran

    transportLauncher = {
        "PFLOTRAN": pflotran.trspt,
    }

    centralDict.update({
        "trsptPath" : Path(setting('trsptPath', os.path.join(run.inputPath, 'pflotran.in'))),
        "PFLOTRANCalcTime_WallClock": 0,
        "PFLOTRANCalcTime_ProcessorTime": 0,
        "PFLOTRANInterfTime_WallClock": 0,
        "PFLOTRANInitTime" : 0,
        "PFLOTRANTotalTime" : 0,})


    centralDict.update({
        "pflotranReactionTerms" : 'sandbox' if setting('pflotranReactionTerms', None) else None,


        "pflotranScale" : setting('pflotranScale', None) or {},
        })
    former = [c for c in ('MX-80', 'hMX-80') if c in centralDict['commMtrx'] and c not in centralDict['pflotranScale']]
    if former:
        warningManager.warn(f"PFLOTRAN : {former} are no longer rescaled by pycte (former built-in factors : MX-80 x "
                            "0.137469997406006, hMX-80 x 0.215) : to keep these factors, give pflotranScale = "
                            "{'MX-80': 0.137469997406006, 'hMX-80': 0.215}")
    centralDict.update({
        "transportedSpecies" : setting('transportedSpecies', None)
            or [s for s in centralDict['systemSpecies'] if s not in pflotran.immobileSpecies(centralDict['trsptPath'])],
        })

    pflotran.executable()


    centralDict['trsptPath'] = pflotran.workingCopy(centralDict['trsptPath'], run.inputPath)
    return transportLauncher['PFLOTRAN']


def _multiCompoundPhreeqC(centralDict, setting):
    from . import phreeqc
    phreeqc.multiCompoundSetup(centralDict)
    if centralDict['couplingInfo'][1] == 'PhreeqC':
        phreeqc.checkOutputNames(centralDict)


def _multiCompoundXGEMS(centralDict, setting):
    from . import gems
    gems.multiCompoundSetup(centralDict, setting('transportedSpecies', None) is not None)


def _multiCompoundNative(centralDict, setting):
    from . import call
    call.multiCompoundSetup(centralDict, setting('transportedSpecies', None) is not None)


SPECIATION_SOLVERS = {'PhreeqC': _speciationPhreeqC, 'PhreeqcRM': _speciationPhreeqcRM, 'xGEMS': _speciationXGEMS, 'ORCHESTRA': _speciationORCHESTRA, 'nativeKinetics': _speciationNativeKinetics, 'monod': _speciationMonod, 'nativeSpeciation': _speciationNativeSpeciation, 'none': _speciationNone}
TRANSPORT_SOLVERS = {'COMSOL': _transportCOMSOL, 'nativeTransport': _transportNativeTransport, 'PFLOTRAN': _transportPFLOTRAN}

MULTI_COMPOUND = {'PhreeqC': _multiCompoundPhreeqC, 'PhreeqcRM': _multiCompoundPhreeqC, 'xGEMS': _multiCompoundXGEMS,
                  'nativeSpeciation': _multiCompoundNative}
