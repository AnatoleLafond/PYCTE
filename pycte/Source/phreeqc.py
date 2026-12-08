"""pycte interface to PhreeqC (IPhreeqc): speciation of commMtrx in blocks of nodes."""
import ctypes
import difflib
import numpy as np
import time
import pandas as pd
import importlib.util
import os
import platform
import re
import sys
import threading
import queue
from pathlib import Path
import concurrent.futures
try:
    from . import outputManager
    from . import timeUnits
    from . import warningManager
    from . import display
    from . import crossDependenciesManager
    from . import frames
except ImportError:
    import outputManager
    import timeUnits
    import warningManager
    import display
    import crossDependenciesManager
    import frames
try:
    from .. import _phreeqcRow
except ImportError:
    _phreeqcRow = None
try:
    from .. import _floatText
except ImportError:
    _floatText = None

phreeqc = None

_EMPTY_FRAME = pd.DataFrame()


def _dtypes(df):
    try:
        return df._mgr.get_dtypes()
    except AttributeError:
        return df.dtypes.to_numpy()


def _selectColumns(df, names):
    return frames.columnsOf(df, names)


def resetPhreeqC(verbose=False):
    global phreeqc, _threads
    _releasePreloaded()
    _stopScriptBuilders()

    for block in _blocks:
        block.release()
    _blocks.clear()
    if _threads is not None:
        _threads.shutdown(wait=True)
        _threads = None
    if phreeqc is None:
        return False
    for meth in ('destroy_iphreeqc', 'destroy', 'DestroyIPhreeqc'):
        f = getattr(phreeqc, meth, None)
        if callable(f):
            try:
                f()
                if verbose: print(f"IPhreeqc released via {meth}() (PID={os.getpid()})")
            except Exception as r:
                warningManager.warn(f"PhreeqC : IPhreeqc not released by {meth}() : {r}")
            break
    phreeqc = None
    return True

def writeTime(tps, arr=2):
    if tps >= 3600 * 24:
        return f"{tps / (3600 * 24):.{arr}f} d"
    elif tps >= 3600:
        return f"{tps / 3600:.{arr}f} h"
    elif tps >= 60:
        return f"{tps / 60:.{arr}f} min"
    elif tps < 1:
        return f"{tps*1000 :.{arr}f} msec"
    else:
        return f"{tps:.{arr}f} sec"

DATABASE_KEYWORDS = {
    'masterSpecies': 'SOLUTION_MASTER_SPECIES',
    'solutionSpecies': 'SOLUTION_SPECIES',
    'phases': 'PHASES',
    'masterExchange': 'EXCHANGE_MASTER_SPECIES',
    'exchangeSpecies': 'EXCHANGE_SPECIES',
    'masterSurface': 'SURFACE_MASTER_SPECIES',
    'surfaceSpecies': 'SURFACE_SPECIES',
}

_DATA_BLOCKS = {
    "SOLUTION_MASTER_SPECIES", "SOLUTION_SPECIES", "PHASES", "EXCHANGE_MASTER_SPECIES", "EXCHANGE_SPECIES",
    "SURFACE_MASTER_SPECIES", "SURFACE_SPECIES", "RATES", "END", "SIT", "PITZER", "LLNL_AQUEOUS_MODEL_PARAMETERS",
    "GAS_BINARY_PARAMETERS", "MEAN_GAMMAS", "NAMED_EXPRESSIONS", "CALCULATE_VALUES", "ISOTOPES", "ISOTOPE_RATIOS",
    "ISOTOPE_ALPHAS", "SOLID_SOLUTIONS", "EQUILIBRIUM_PHASES", "KINETICS", "REACTION", "REACTION_TEMPERATURE",
    "REACTION_PRESSURE", "SOLUTION", "SOLUTION_SPREAD", "EXCHANGE", "SURFACE", "GAS_PHASE", "KNOBS", "USE", "SAVE",
    "SELECTED_OUTPUT", "USER_PUNCH", "USER_PRINT", "USER_GRAPH", "PRINT", "TITLE", "DATABASE", "INCLUDE$", "COPY",
    "DELETE", "DUMP", "MIX", "RUN_CELLS", "TRANSPORT", "ADVECTION", "INVERSE_MODELING", "INCREMENTAL_REACTIONS",
}


def _blockKeyword(line):
    words = line.split('#', 1)[0].split()
    if not words:
        return None
    word = words[0].upper()
    return word if word in _DATA_BLOCKS or word.endswith(('_MODIFY', '_RAW')) else None


FIXED_PHASE_REACTIONS = {'Fix_ph': 'H+ = H+', 'Fix_H+': 'H+ = H+', 'Fix_pe': 'e- = e-'}


def fixedPhaseSpecs(fixedPhases):
    specs = []
    for name, value in (fixedPhases or {}).items():
        if not isinstance(value, (tuple, list)) or len(value) not in (3, 4):
            raise ValueError(f"fixedPhases['{name}'] must be (SI, reactant, amount) or (SI, reactant, amount, "
                             f"reaction), got {value!r}")
        reaction = value[3] if len(value) == 4 else FIXED_PHASE_REACTIONS.get(name)
        if reaction is None:
            raise ValueError(f"fixedPhases['{name}'] : unknown pseudo-phase, give its reaction as 4th item "
                             f"(known : {', '.join(FIXED_PHASE_REACTIONS)})")
        specs.append((name, float(value[0]), value[1], float(value[2]), reaction))
    return specs


def userDatabaseBlocks(values, fixpH=None, fixedPhases=None):
    allowed = set(DATABASE_KEYWORDS.values())
    blocks = []
    for key, header in DATABASE_KEYWORDS.items():
        text = values.get(key)
        if not isinstance(text, str):
            if not text or (key == 'phases' and isinstance(text, (list, tuple))):
                continue
            raise ValueError(f"{key} must be PhreeqC input text (content of a {header} block), got a "
                             f"{type(text).__name__}")
        current = None
        for line in text.splitlines():
            keyword = _blockKeyword(line)
            if keyword is not None:
                if keyword not in allowed:
                    raise ValueError(f"{key} : the keyword {keyword} is not a database block that pycte can add "
                                     f"(allowed : {', '.join(sorted(allowed))})")
                current = [keyword, []]
                blocks.append(current)
                continue
            if current is None:
                if not line.split('#', 1)[0].strip():
                    continue
                current = [header, []]
                blocks.append(current)
            current[1].append(line)
    specs = fixedPhaseSpecs(fixedPhases)
    if fixpH and 'Fix_ph' not in [s[0] for s in specs]:
        blocks.append(['PHASES', ['Fix_ph', '    H+ = H+', '    log_k 0']])
    for name, _, _, _, reaction in specs:
        blocks.append(['PHASES', [name, f'    {reaction}', '    log_k 0']])
    return [(keyword, lines) for keyword, lines in blocks]


def mergeDatabase(text, blocks):
    lines = text.splitlines(keepends=True)
    newline = '\r\n' if lines and lines[0].endswith('\r\n') else '\n'
    keywords = [_blockKeyword(line) for line in lines]
    continued, created = {}, {}
    for keyword, content in blocks:
        added = [line + newline for line in content]
        start = next((i for i, k in enumerate(keywords) if k == keyword), None)
        if start is None:
            at = next((i for i, k in enumerate(keywords) if k == 'END'), len(lines))
            created.setdefault(at, {}).setdefault(keyword, []).extend(added)
        else:
            at = next((i for i in range(start + 1, len(lines)) if keywords[i] is not None), len(lines))
            continued.setdefault(at, []).extend(added)
    out = []
    for i in range(len(lines) + 1):
        if i in continued or i in created:
            if out and not out[-1].endswith(('\n', '\r')):
                out[-1] += newline
            out += continued.get(i, [])
            for keyword, added in created.get(i, {}).items():
                out += [keyword + newline] + added
        if i < len(lines):
            out.append(lines[i])
    return ''.join(out)


def prepareDatabase(chemPath, runFolder, values, fixpH=None, fixedPhases=None):
    from pathlib import Path
    blocks = userDatabaseBlocks(values, fixpH, fixedPhases)
    if not blocks:
        return Path(chemPath)
    from charset_normalizer import from_path
    chemPath = Path(chemPath)
    best = from_path(chemPath).best()
    encoding = best.encoding if best else 'utf-8'
    with open(chemPath, 'r', encoding=encoding, newline='') as f:
        text = f.read()
    merged = Path(runFolder) / f"{chemPath.stem}_pycte{chemPath.suffix}"
    with open(merged, 'w', encoding=encoding, newline='') as f:
        f.write(mergeDatabase(text, blocks))
    return merged


def knobsText(knobs):
    if not knobs:
        return ''
    if isinstance(knobs, dict):
        lines = [f"-{key.lstrip('-')} {value}" for key, value in knobs.items()]
    else:
        lines = [line for line in str(knobs).strip().splitlines() if line.strip()]
        if lines and lines[0].split()[0].upper() == 'KNOBS':
            lines = lines[1:]
    return "KNOBS\n" + "".join(f"\t{line.strip()}\n" for line in lines) + "END\n"


def selectedOutputNames(centralDict):
    phasesPrim = centralDict['primarySpecies']['phases']
    mctTotals = centralDict.get('mctTotals') if centralDict.get('MultiCompoundTransport') else None
    molalities = [spc for spc in centralDict['systemSpecies'] if spc not in phasesPrim]
    totals = []
    if mctTotals:
        totals = [t for t in mctTotals if t not in ('H', 'O')]
        molalities = [spc for spc in molalities if spc not in mctTotals]
    return totals, molalities, list(phasesPrim)


_libraryPath = []


def _iphreeqcLibrary():
    if not _libraryPath:
        _libraryPath.append(_findIphreeqcLibrary())
    return _libraryPath[0]


def _findIphreeqcLibrary():
    import phreeqpy.iphreeqc.phreeqc_dll as phreeqc_mod
    if sys.platform == 'win32':
        name = 'IPhreeqc-3.7.3.dll'
        path = os.path.join(os.path.dirname(phreeqc_mod.__file__), 'phreeqc3', name)
        return path if os.path.isfile(path) else None
    machine = platform.machine().lower()
    if sys.platform.startswith('linux'):
        name = {'x86_64': 'libiphreeqc-3.7.3.so', 'aarch64': 'linux_arm_libiphreeqc-3.7.3.so',
                'arm64': 'linux_arm_libiphreeqc-3.7.3.so'}.get(machine)
    elif sys.platform == 'darwin':
        name = {'x86_64': 'libiphreeqc-3.7.3.dylib', 'arm64': 'libiphreeqc-3.7.3-m1.dylib'}.get(machine)
    else:
        name = None
    path = os.path.join(os.path.dirname(phreeqc_mod.__file__), 'phreeqc3', name) if name else None
    return path if path and os.path.isfile(path) else None


WATER_MOLES_PER_KG = 55.50868

_warningReader = {}
_warningsSeen = {'run': None, 'kinds': set()}


def _warningFunction():
    if 'function' not in _warningReader:
        library = _iphreeqcLibrary()
        function = None
        if library:
            function = ctypes.cdll.LoadLibrary(library).GetWarningString
            function.argtypes, function.restype = [ctypes.c_int], ctypes.c_char_p
        _warningReader['function'] = function
    return _warningReader['function']


def warningText(solver):
    function = _warningFunction()
    return (function(solver.id_) or b'').decode('utf-8', 'replace').strip() if function else ''


_afterReader = getattr(_phreeqcRow, 'after', None)

_afterColumns = _afterReader if getattr(_phreeqcRow, 'VERSION', 1) >= 2 else None

_primarySums = getattr(_phreeqcRow, 'primary', None)


def _readColumns(header, needed):
    if needed is None or _afterColumns is None:
        return None
    if not all(type(name) is str for name in header) or len(set(header)) != len(header):
        return None
    positions = [j for j, name in enumerate(header) if name in needed]
    if not positions or len(positions) == len(header):
        return None
    array = np.array(positions, dtype=np.intc)
    return array, array.ctypes.data, len(positions), [header[j] for j in positions]


def _afterAddresses(solver):
    found = getattr(solver, '_pycteAfter', None)
    if found is None:
        warning = _warningFunction()
        address = lambda f: ctypes.cast(f, ctypes.c_void_p).value
        varType = type(solver.var)
        found = (address(warning) if warning is not None else 0, address(solver._get_selected_output_row_count),
                 address(solver._get_selected_output_column_count), _valueReader(solver)[3],
                 varType.type.offset, varType.value.offset)
        solver._pycteAfter = found
    return found


def _afterRun(solver, header, block, filled, blockAddress, columns=None):
    warning, rows, cols, value, typeOffset, valueOffset = _afterAddresses(solver)
    expected, buffer, size, dest = -1, 0, 0, 0
    if (header is not None and block is not None and filled < len(block)
            and block.shape[1] == (len(header) if columns is None else columns[2])):
        expected = len(header)
        buffers = _rowBuffers(solver, expected)
        buffer, size = buffers[6], buffers[7]
        dest = blockAddress + filled * block.strides[0]
    if columns is not None and _afterColumns is not None:
        text, nrows, ncols, status = _afterColumns(warning, rows, cols, value, solver.id_, expected, buffer, size,
                                                   typeOffset, valueOffset, dest, columns[1], columns[2])
    else:
        text, nrows, ncols, status = _afterReader(warning, rows, cols, value, solver.id_, expected, buffer, size,
                                                  typeOffset, valueOffset, dest)
    return (text.decode('utf-8', 'replace').strip() if text else ''), nrows, ncols, status


def newWarnings(text, run, seen=None):
    state = _warningsSeen if seen is None else seen
    if state['run'] != run:
        state.update(run=run, kinds=set())
    new = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        kind = re.sub(r'[-+]?\d+(\.\d*)?([eE][-+]?\d+)?', '#', line)
        if kind not in state['kinds']:
            state['kinds'].add(kind)
            new.append(line)
    return new


def newIPhreeqc():
    try:
        import phreeqpy.iphreeqc.phreeqc_dll as phreeqc_mod
    except ImportError as err:
        raise ImportError("chemistryModule = 'PhreeqC' : the phreeqpy package is not installed (it comes with pycte) : "
                          "pip install phreeqpy") from err
    try:
        return phreeqc_mod.IPhreeqc(_iphreeqcLibrary())
    except (OSError, NotImplementedError) as err:
        raise RuntimeError(f"PhreeqC : the IPhreeqc library of phreeqpy cannot be loaded on this machine ({err}) : "
                           "reinstall phreeqpy (pip install --force-reinstall phreeqpy), or check that this platform "
                           "is one phreeqpy supports (Windows, Linux x86_64 / aarch64, macOS)") from err


_preloaded = []
_preloaders = []
_preloadLock = threading.Lock()


_PRELOAD_MIN_TEXT = 200_000


def _databaseSettings(centralDict):
    path = os.path.abspath(str(centralDict['chemPath']))
    stat = os.stat(path)
    return (path, stat.st_mtime_ns, stat.st_size, centralDict.get('knobs'), centralDict.get('kineticRates'))


def _sameSettings(a, b):
    try:
        return bool(a == b)
    except Exception:
        return False


def _loadInto(solver, text, knobs, rates):
    try:
        solver.load_database_string(text)
        if solver.phc_database_error_count:
            raise ValueError("PhreeqC could not read the database")
        if knobs:
            solver.run_string(knobs)
        if rates is not None:
            solver.run_string(rates)
    except BaseException:
        try:
            solver.destroy_iphreeqc()
        except Exception:
            pass
        raise
    return solver


def preloadIPhreeqc(chemPath, knobs, kineticRates, count):
    settings = {'chemPath': chemPath, 'knobs': knobs, 'kineticRates': kineticRates}
    try:
        if count <= 0 or _iphreeqcLibrary() is None:
            return
        key = _databaseSettings(settings)

        text = _databaseText(key[0])
        if len(text) < _PRELOAD_MIN_TEXT or 'INCLUDE$' in text.upper():
            return
        knobsScript = knobsText(knobs)
        ratesScript = _ratesScript(kineticRates) if kineticRates else None
    except Exception:
        return
    with _preloadLock:
        missing = count - sum(1 for known, _ in _preloaded if _sameSettings(known, key))
        if missing <= 0:
            return


        solvers = []
        for _ in range(missing):
            try:
                solvers.append(newIPhreeqc())
            except Exception:
                break
        if not solvers:
            return
        loader = concurrent.futures.ThreadPoolExecutor(max_workers=len(solvers), thread_name_prefix='pycte-iphreeqc')
        _preloaders.append(loader)
        for solver in solvers:
            _preloaded.append((key, loader.submit(_loadInto, solver, text, knobsScript, ratesScript)))


def takeIPhreeqc(centralDict):
    if not _preloaded:
        return None
    try:
        key = _databaseSettings(centralDict)
    except Exception:
        return None
    with _preloadLock:
        found = next((k for k, (known, _) in enumerate(_preloaded) if _sameSettings(known, key)), None)
        if found is None:
            return None
        _, future = _preloaded.pop(found)
    if future.exception() is not None:
        return None
    return future.result()


def _releasePreloaded():
    with _preloadLock:
        pending = [future for _, future in _preloaded]
        _preloaded.clear()
        loaders = _preloaders[:]
        _preloaders.clear()
    for future in pending:
        try:
            solver = future.result()
        except Exception:
            continue
        try:
            solver.destroy_iphreeqc()
        except Exception as r:
            warningManager.warn(f"PhreeqC : IPhreeqc not released by destroy_iphreeqc() : {r}")
    for loader in loaders:
        loader.shutdown(wait=True)


def checkOutputNames(centralDict):
    totals, molalities, phases = selectedOutputNames(centralDict)

    solver = takeIPhreeqc(centralDict)
    loaded = solver is not None
    if not loaded:
        solver = newIPhreeqc()
        if _iphreeqcLibrary() is None:
            solver.destroy_iphreeqc()
            warningManager.warn("PhreeqC : IPhreeqc library of phreeqpy not found, the names of the coupled variables "
                                "are not checked against the database (an unknown name would be set to 0)")
            return
    try:
        if not loaded:
            loadDatabase(solver, centralDict)
        text = "SELECTED_OUTPUT\n-reset false\n"
        if totals: text += "-totals" + "".join(f"\t{t}" for t in totals) + "\n"
        if molalities: text += "-molalities" + "".join(f"\t{s}" for s in molalities) + "\n"
        if phases: text += "-equilibrium_phases" + "".join(f"\t{p}" for p in phases) + "\n"
        solver.run_string(text + "END\n")
        warnings = warningText(solver)
    finally:
        solver.destroy_iphreeqc()

    asked = {'species': molalities, 'master species': totals, 'phase': phases}
    unknown = {}
    for kind, name in re.findall(r"Did not find (master species|species|phase), (.+?)\.?\s*$", warnings, re.M):
        if name in asked[kind] and name not in unknown.get(kind, []):
            unknown.setdefault(kind, []).append(name)
    if not unknown:
        return

    try:
        from . import extractDB
    except ImportError:
        import extractDB
    try:
        db = extractDB.extract_master_species(centralDict['chemPath'])
        known = {'species': sorted(extractDB.extract_solution_species(centralDict['chemPath']))
                 + db['EXCHANGE_SPECIES'] + db['SURFACE_SPECIES'] + db['SURFACE_MASTER_SPECIES'],
                 'master species': db['SOLUTION_MASTER_ELEMENT'], 'phase': db['PHASES']}
    except Exception:
        known = {}

    def hint(kind, name):
        swapped = re.match(r'^(.*\D)(\d)([+-])$', name)
        same = [c for c in dict.fromkeys([extractDB._canonical_charge(name)]
                                         + ([f"{swapped[1]}{swapped[3]}{swapped[2]}"] if swapped else []))
                if c != name and c in known.get(kind, [])]
        close = same + [c for c in difflib.get_close_matches(name, known.get(kind, []), n=3, cutoff=0.6) if c not in same]
        return f"{name} (did you mean {' or '.join(close[:3])} ?)" if close else name

    what = {'species': "species (SOLUTION_SPECIES, EXCHANGE_SPECIES or SURFACE_SPECIES, read with -molalities)",
            'master species': "totals (SOLUTION_MASTER_SPECIES, read with -totals)",
            'phase': "phases (PHASES, read with -equilibrium_phases)"}
    raise ValueError(f"PhreeqC does not know these coupled variables in {Path(centralDict['chemPath']).name} : it "
                     "would set them to 0 at every step\n"
                     + "\n".join(f"  {what[kind]} : {', '.join(hint(kind, n) for n in names)}"
                                 for kind, names in unknown.items())
                     + "\nGive the names of the database : the charge after the formula (Ca+2, not Ca2+ or Ca++), "
                     "a species and not an element (Cl-, not Cl), the case of the database.")


_databaseTexts = {}


def _databaseText(path):
    try:
        from . import extractDB
    except ImportError:
        import extractDB
    key = (path, os.path.getmtime(path))
    if key not in _databaseTexts:
        with open(path, 'r', encoding=extractDB.databaseEncoding(path), errors='replace') as f:
            _databaseTexts[key] = f.read()
    return _databaseTexts[key]


def _loadDatabaseFile(solver, chemPath):
    try:
        from . import extractDB
    except ImportError:
        import extractDB
    path = os.path.abspath(str(chemPath))
    text = _databaseText(path)
    if 'INCLUDE$' in text.upper():
        solver.load_database(extractDB.asciiPath(path))
    else:
        solver.load_database_string(text)
    if solver.phc_database_error_count:
        raise ValueError(f"PhreeqC could not read the database {path} ({solver.phc_database_error_count} error(s)) :\n"
                         + solver.get_error_string().strip())


def loadDatabase(solver, centralDict):
    _loadDatabaseFile(solver, centralDict['chemPath'])
    knobs = knobsText(centralDict.get('knobs'))
    if knobs:
        try:
            solver.run_string(knobs)
        except Exception as e:
            raise ValueError(f"knobs : PhreeqC could not read the KNOBS block :\n{knobs}\n{e}") from None
    rates = centralDict.get('kineticRates')
    if not rates:
        return
    try:
        solver.run_string(_ratesScript(rates))
    except Exception as e:
        raise ValueError(f"kineticRates : PhreeqC could not read the RATES block :\n{e}") from None


def _ratesScript(rates):
    text = str(rates).strip('\n')
    words = text.split()
    if not words or words[0].upper() != 'RATES':
        text = "RATES\n" + text
    return text + "\nEND\n"


_KINETICS_OPTIONS = {'formula', 'm', 'm0', 'parms', 'tol', 'steps', 'step_divide', 'runge_kutta', 'bad_step_max',
                     'cvode', 'cvode_steps', 'cvode_order'}


def kineticsBlocks(text):
    blocks = [[None, []]]
    for physical in str(text).split('\n'):
        for line in physical.split('#', 1)[0].split(';'):
            words = line.split()
            if words and not words[0].startswith('-') and words[0].lower() not in _KINETICS_OPTIONS:
                blocks.append([words[0], [line]])
            else:
                blocks[-1][1].append(line)
    return blocks


def kineticsRates(blocks, species):
    names = [name for name, _ in blocks if name is not None]
    rates, missing = {}, []
    for spc in species:
        if spc in names:
            rates[spc] = spc
            continue
        same = [name for name in names if name.lower() == spc.lower()]
        if len(same) == 1:
            rates[spc] = same[0]
        else:
            missing.append(spc)
    if missing:
        raise ValueError(f"kineticsSpecies {missing} : no rate of that name in the kinetics text (rates : {names}) ; "
                         "each kinetics species must be the name of a rate block, which receives its -m0")
    return rates


def kineticsText(blocks, amounts, initial=None):
    lines = []
    for name, body in blocks:
        lines += body
        if name in amounts:
            m0 = (initial or {}).get(name)
            if m0 is not None and m0 > 0:
                lines += [f"-m0 {m0}", f"-m {amounts[name]}"]
            else:
                lines.append(f"-m0 {amounts[name]}")
    return "\n".join(lines)


def speciesToNode(v, ranges, labels):
    ranges = np.asarray(ranges, dtype=float)

    results = []

    mask = (v >= ranges[:, 0]) & (v <= ranges[:, 1])

    if np.any(mask):
        idx = np.where(mask)[0][0]
        matched_label =  labels[idx]
    else:
        matched_label = None

    results.append(matched_label)

    return results


def chargeCandidates(label):
    candidates = label[0] if label else None
    if candidates is None:
        return []
    return [candidates] if isinstance(candidates, str) else list(candidates)


def chargeSpecies(*candidates):
    for candidate in candidates:
        if isinstance(candidate, str):
            return candidate
        if candidate:
            return candidate[0]
    return None


def chargeTarget(centralDict, spc):
    if spc is None:
        return None
    if spc in ('ph', 'pH', 'H', 'H+'):
        return 'pH'
    solution = centralDict['primarySpecies']['solution']
    if spc in solution:
        return spc
    masters = [p for p in centralDict['primToSecSpecies'].get(spc, {}) if p not in ('H', 'O', 'H2O')]
    return masters[0] if len(masters) == 1 and masters[0] in solution else None


def stoichMatrix(centralDict, species):
    prims = centralDict['primarySpecies']['total']
    cached = centralDict.get('stoichPhreeqC')
    if (cached is not None and cached.index.tolist() == frames.labels(species)
            and cached.columns.tolist() == frames.labels(prims)):
        return cached
    phantom = centralDict['primarySpecies']['primarySpeciesPhantom']
    stoich = pd.DataFrame(0.0, index=list(species), columns=list(prims))
    for comp in species:
        for prim, coeff in centralDict['primToSecSpecies'][comp].items():
            if prim in phantom and prim not in stoich.columns:
                continue
            if prim not in stoich.columns:
                raise ValueError(f"PhreeqC : {comp} decomposes into {prim}, which is not a primary species "
                                 f"({centralDict['primToSecSpecies'][comp]})")
            stoich.loc[comp, prim] = coeff
    centralDict['stoichPhreeqC'] = stoich
    return stoich


def toPrimarySpecies(tab, stoich):
    return pd.DataFrame(primaryColumns(tab, stoich), index=tab.index)


def primaryColumns(tab, stoich):
    values = tab.to_numpy()
    coeffs = stoich.to_numpy()
    fast = _primaryColumnsFast(tab, stoich, values, coeffs)
    if fast is not None:
        return fast
    out = np.zeros((coeffs.shape[1], len(tab)))
    for j, comp in enumerate(stoich.index):
        conc = values[:, tab.columns.get_loc(comp)]
        for k in np.flatnonzero(coeffs[j]):
            out[k] += coeffs[j, k] * conc
    touched = coeffs.any(axis=0)
    return {prim: out[k] if touched[k] else np.zeros(len(tab), dtype=np.int64)
            for k, prim in enumerate(stoich.columns.tolist())}


def primaryColumnsOf(frame, names, stoich):
    if (frame.columns.is_unique and frames.allFloat64(frame) and stoich.index.tolist() == frames.labels(names)
            and np.all(frames.indexer(frame.columns, names) >= 0)):
        found = _primaryColumnsFast(frame, stoich, frame.to_numpy(), stoich.to_numpy())
        if found is not None:
            return found
    return primaryColumns(frame[names], stoich)


def _primaryColumnsFast(tab, stoich, values, coeffs):
    if not (values.dtype == np.float64 and coeffs.dtype == np.float64 and values.ndim == 2 and coeffs.ndim == 2
            and tab.columns.is_unique and frames.allFloat64(tab)):
        return None
    positions = frames.indexer(tab.columns, stoich.index)
    if not np.all(positions >= 0):
        return None
    n = len(tab)
    if _primarySums is not None and n and coeffs.shape[0] and coeffs.shape[1]:
        sums = np.zeros((coeffs.shape[1], n))
        try:
            touched = _primarySums(values, np.asarray(positions, dtype=np.int64), coeffs, sums)
        except (TypeError, ValueError, BufferError):
            touched = None
        if touched is not None:
            return {prim: sums[k] if touched[k] else np.zeros(n, dtype=np.int64)
                    for k, prim in enumerate(stoich.columns.tolist())}
    prims, species = np.nonzero(coeffs.T)
    products = coeffs[species, prims][:, None] * values[:, positions[species]].T
    lengths = np.bincount(prims, minlength=coeffs.shape[1])
    starts = np.zeros(len(lengths), dtype=np.intp)
    np.cumsum(lengths[:-1], out=starts[1:])
    order = np.argsort(-lengths, kind='stable')
    sortedLengths = lengths[order]
    count = int(np.count_nonzero(sortedLengths))
    sums = np.zeros((count, n))
    first = starts[order[:count]]
    for step in range(int(sortedLengths[0]) if count else 0):
        rows = int(np.count_nonzero(sortedLengths > step))
        sums[:rows] += products[first[:rows] + step]
    row = {k: i for i, k in enumerate(order[:count].tolist())}
    out = {}
    for k, prim in enumerate(stoich.columns.tolist()):
        i = row.get(k)
        out[prim] = sums[i] if i is not None else np.zeros(n, dtype=np.int64)
    return out


def selectedOutputFrame(results, block=None):
    header = results[0][0]
    if block is not None and all(h is header and type(row) is int for h, row in results):
        values = block[:len(results)]
        if [row for _, row in results] == list(range(len(results))) and not np.isnan(values).any():
            return pd.DataFrame(values, columns=frames.columnIndex(header))
    if block is not None:
        results = [(h, block[row].tolist() if type(row) is int else row) for h, row in results]
    if all(h is header for h, _ in results):
        rows = [row for _, row in results]
        if all(type(value) is float for row in rows for value in row):
            values = np.array(rows, dtype=float)
            if not np.isnan(values).any():
                return pd.DataFrame(values, columns=frames.columnIndex(header))
        table = pd.DataFrame(rows, columns=header)
        if not table.isna().to_numpy().any():
            return table
    return pd.concat([pd.DataFrame([row], columns=h) for h, row in results], ignore_index=True)


def _floatFrame(df):
    return df.columns.is_unique and frames.allFloat64(df)


def _cellValues(array):
    if isinstance(array, np.ndarray) and array.ndim == 1 and array.dtype in (np.float64, np.int64):
        return array.tolist()
    return array


class _LazyColumns(dict):
    def __init__(self, arrays):
        super().__init__()
        self._arrays = arrays

    def __missing__(self, column):
        values = self[column] = _cellValues(self._arrays[column])
        return values

    def get(self, column, default=None):
        return self[column] if column in self._arrays else default

    def __contains__(self, column):
        return column in self._arrays


class _Cells:
    def __init__(self, df, columns=None):
        self.cache = {}
        self.rows = {label: i for i, label in enumerate(df.index)}
        self.length = len(df.index)
        if columns is not None:
            arrays = columns
        else:
            dtypes = set(_dtypes(df))
            if len(dtypes) == 1 and isinstance(next(iter(dtypes)), np.dtype) and df.columns.is_unique:
                values = df.to_numpy()
                arrays = {c: values[:, j] for j, c in enumerate(df.columns.tolist())}
            else:
                arrays = {c: df[c].to_numpy() for c in df.columns.tolist()}
        self.values = _LazyColumns(arrays)

        self.arrays = {c: v for c, v in arrays.items()
                       if isinstance(v, np.ndarray) and v.ndim == 1 and v.dtype == np.float64}

    def texts(self, column):
        array = self.arrays.get(column) if _floatText is not None else None
        return _floatText.texts(array) if array is not None else None

    def __contains__(self, column):
        return column in self.values

    def __getitem__(self, key):
        index, column = key
        return self.values[column][self.rows[index]]


def _nodeLines(cells, key, names, pieces):
    found = cells.cache.get(key)
    if found is None:
        found = cells.cache[key] = [(name, cells.values.get(name), cells.texts(name)) + tuple(pieces(name))
                                    for name in names]
    return found


def _nodeBlocks(cells, key, names, pieces, cut, skipMissing=False):
    found = cells.cache.get(('blocks', key), False)
    if found is not False:
        return found
    columns = []
    for name, column, texts, head, end in _nodeLines(cells, key, names, pieces):
        if column is None and skipMissing:
            continue
        if column is None or texts is None or head is None or end is None or type(column) is not list:
            columns = None
            break
        columns.append([head + text + end if amount > cut else '' for amount, text in zip(column, texts)])
    if columns is None:
        blocks = None
    elif columns:
        blocks = [''.join(parts) for parts in zip(*columns)]
    else:
        blocks = [''] * cells.length
    cells.cache[('blocks', key)] = blocks
    return blocks


def _sectionBlocks(direct, cells, key, names, pieces, cut, skipMissing=False):
    return None if direct else _nodeBlocks(cells, key, names, pieces, cut, skipMissing)


def _sectionLines(direct, cells, key, names, pieces):
    if not direct:
        return _nodeLines(cells, key, names, pieces)
    return [(name, cells.values.get(name), None) + tuple(pieces(name)) for name in names]


def _valueReader(phreeqc):
    reader = getattr(phreeqc, '_pycteValueReader', None)
    if reader is None:
        getValue = phreeqc._get_value
        address = ctypes.cast(getValue, ctypes.c_void_p).value
        reader = (type(getValue)(address), phreeqc.var, ctypes.byref(phreeqc.var), address)
        phreeqc._pycteValueReader = reader
    return reader


def runNode(phreeqc, script, tail, body=False):
    if body:
        text = script + "\nEND\n" if getattr(phreeqc, '_pycteTail', None) == tail else script + tail
    elif getattr(phreeqc, '_pycteTail', None) == tail and script.endswith(tail):
        text = script[:len(script) - len(tail)] + "\nEND\n"
    else:
        text = script
    phreeqc._pycteTail = None
    phreeqc.run_string(text)
    phreeqc._pycteTail = tail


def _rowBuffers(phreeqc, ncols):
    buffers = getattr(phreeqc, '_pycteRowBuffers', None)
    if buffers is None or buffers[0] != ncols:
        varType = type(phreeqc.var)
        size = ctypes.sizeof(varType)
        array = (varType * ncols)()
        pointers = [ctypes.byref(array, k * size) for k in range(ncols)]
        layout = np.dtype({'names': ['type', 'value'], 'formats': [np.intc, np.float64],
                           'offsets': [varType.type.offset, varType.value.offset], 'itemsize': size})
        view = np.frombuffer(memoryview(array).cast('B'), dtype=layout)
        allDoubles = np.full(ncols, 3, dtype=np.intc).tobytes()
        buffers = (ncols, array, list(enumerate(pointers)), view['type'], view['value'], allDoubles,
                   ctypes.addressof(array), size)
        phreeqc._pycteRowBuffers = buffers
    return buffers


def selectedOutputRow(phreeqc, row, ncols, out=None):
    reader = _valueReader(phreeqc)
    _, _, pointers, types, values, allDoubles, address, size = _rowBuffers(phreeqc, ncols)
    id_ = phreeqc.id_
    if _phreeqcRow is not None:
        if _phreeqcRow.read(reader[3], id_, row, ncols, address, size):
            return selectedOutputValues(phreeqc, row, ncols)
    else:
        getValue = reader[0]
        for col, pointer in pointers:
            if getValue(id_, row, col, pointer):
                return selectedOutputValues(phreeqc, row, ncols)
    if types.tobytes() == allDoubles:
        if out is not None:
            out[...] = values
            return None
        return values.tolist()
    return selectedOutputValues(phreeqc, row, ncols)


def selectedOutputValues(phreeqc, row, ncols):
    getValue, var, pointer, _ = _valueReader(phreeqc)
    id_, value = phreeqc.id_, var.value
    out = []
    for col in range(ncols):
        error_code = getValue(id_, row, col, pointer)
        if error_code != 0:
            phreeqc.raise_ipq_error(error_code)
        type_ = var.type
        if type_ == 3:
            val = value.double_value
        elif type_ == 2:
            val = value.long_value
        elif type_ == 4:
            val = value.string_value.decode('utf-8')
        elif type_ == 0:
            val = None
        if type_ == 1:
            phreeqc.raise_error(value.error_code)
        out.append(val)
    return out


class _ScriptBuilder:
    def __init__(self):
        self._jobs, self._done = queue.SimpleQueue(), queue.SimpleQueue()
        self.thread = threading.Thread(target=self._loop, name='pycte-phreeqc-scripts', daemon=True)
        self.thread.start()

    def _loop(self):
        while True:
            job = self._jobs.get()
            if job is None:
                return
            try:
                self._done.put((True, job()))
            except BaseException as error:
                self._done.put((False, error))

    def submit(self, job):
        self._jobs.put(job)

    def result(self):
        while True:
            try:
                return self._done.get(timeout=1.0)
            except queue.Empty:
                if not self.thread.is_alive():
                    return False, None

    def stop(self):
        self._jobs.put(None)


_builders = {}
_buildersLock = threading.Lock()
_AHEAD_NODES = 8


def _scriptBuilder():
    key = threading.get_ident()
    with _buildersLock:
        builder = _builders.get(key)
        if builder is None or not builder.thread.is_alive():
            builder = _builders[key] = _ScriptBuilder()
    return builder


def _stopScriptBuilders():
    with _buildersLock:
        for builder in _builders.values():
            builder.stop()
        _builders.clear()


def _kineticsSettings(centralDict):
    kineticPhases = ([s for s in (centralDict['kineticsSpecies'] or []) if s in centralDict['primarySpecies']['phases']]
                     if centralDict['kinetics'] else [])
    kinBlocks = kineticsBlocks(centralDict['kinetics']) if centralDict['kinetics'] and centralDict['kineticsSpecies'] else None
    kinRates = kineticsRates(kinBlocks, centralDict['kineticsSpecies']) if kinBlocks else {}
    return kineticPhases, kinBlocks, kinRates


def _solutionSettings(primary):
    excludedSolution = set(primary['primarySpeciesPhantom'] + ['H', 'O', 'H2O'])
    solutionPrim = [s for s in primary['solution'] if s not in excludedSolution]
    return solutionPrim, set(solutionPrim)


def _equilibriumSettings(centralDict, phasesPrim, kineticPhases):
    fixed = fixedPhaseSpecs(centralDict.get('fixedPhases'))
    equilibriumHeader = None
    if centralDict['fixpH'] or fixed or phasesPrim:
        equilibriumHeader = "\nEQUILIBRIUM_PHASES 1\n"
        if centralDict['fixpH'] and 'Fix_ph' not in [f[0] for f in fixed]:
            equilibriumHeader += f"Fix_ph {centralDict['fixpH']}\n"


        for name, si, reactant, amount, _ in fixed:
            equilibriumHeader += f"{name} {si} {reactant + ' ' if reactant else ''}{amount}\n"
    equilibriumPhases = [p for p in phasesPrim if p not in kineticPhases]
    return equilibriumHeader, equilibriumPhases


def _tailText(centralDict, crossSpc, mctTotals, phasesPrim, kineticPhases, kineticsRan):
    tail = ""
    if crossSpc:
        punchNames = list(crossSpc['output'])
        punchCmds = [crossDependenciesManager.PUNCH.get(crossSpc['quantity'][n], crossSpc['quantity'][n]) for n in punchNames]
        if mctTotals:
            punchNames += ['H(mol/kgw)', 'O(mol/kgw)']
            punchCmds += ['TOT("H")', 'TOT("O")']
        tail += "\nUSER_PUNCH\n\t-headings"
        for val in punchNames:
            tail += f"\t{val}"
        tail += '\n'
        for it, val in enumerate(punchCmds, start = 1):
            tail += f'\t{it} PUNCH {val} \n'

    tail += "\nSELECTED_OUTPUT\n-reset false\n"
    totals, molalities, _ = selectedOutputNames(centralDict)
    if centralDict.get('molesStorage') and not centralDict['userVarBool'].get('water'):
        tail += "-water true\n"
    if mctTotals:
        tail += "-totals" + "".join(f"\t{t}" for t in totals)
        if molalities: tail += "\n-molalities" + "".join(f"\t{spc}" for spc in molalities)
    else:
        tail += "-molalities" + "".join(f"\t{spc}" for spc in molalities)

    if phasesPrim:
        tail += "\n-equilibrium_phases"
        for phase in phasesPrim: tail +=f"\t{phase}"
    tail += "\n"
    kineticOutput = [s for s in kineticPhases if s not in (centralDict['userVarList'].get('kinetic_reactants') or [])]
    if kineticsRan and kineticOutput:
        tail += "-kinetic_reactants" + "".join(f"\t{s}" for s in kineticOutput) + "\n"
    for val in centralDict['userVarBool'].keys():
        if centralDict['userVarBool'][val]:
            tail += f"-{val} True\n"
    for val in centralDict['userVarList'].keys():
        if centralDict['userVarList'][val]:
            tail += f"\n-{val}"
            for lst in centralDict['userVarList'][val]:
                tail += f"\t{lst}"
    tail += "\nEND\n"
    return tail


def speciationPhreeqC(centralDict, commMtrxPart, beforeTrsptMtrx, block=None):
    global phreeqc
    ref = time.perf_counter()


    if block is None:
        if phreeqc is None:
            phreeqc = takeIPhreeqc(centralDict)
            if phreeqc is None:
                phreeqc = newIPhreeqc()
                loadDatabase(phreeqc, centralDict)
        solver, seen = phreeqc, None
    else:
        if block.solver is None:
            block.solver = takeIPhreeqc(centralDict)
            if block.solver is None:
                block.solver = newIPhreeqc()
                loadDatabase(block.solver, centralDict)
        solver, seen = block.solver, block.seen

    initWorker = time.perf_counter() - ref

    mctTotals = centralDict.get('mctTotals') if centralDict.get('MultiCompoundTransport') else None

    kineticPhases, kinBlocks, kinRates = frames.constant(
        'phreeqcKinetics', (centralDict['kinetics'], centralDict['kineticsSpecies'],
                            centralDict['primarySpecies']['phases']), lambda: _kineticsSettings(centralDict))
    kineticsRan = bool(centralDict['kinetics']) and centralDict['dtStep'] > 0


    kinInitial = centralDict.get('kineticsM0')

    def kineticsScript(amountCells):
        if not kinBlocks:
            return f"{centralDict['kinetics']}\n"
        initial = ({kinRates[k]: kinInitial.at[index, k] for k in centralDict['kineticsSpecies'] if k in kinInitial}
                   if kinInitial is not None and index in kinInitial.index else None)
        return kineticsText(kinBlocks, {kinRates[k]: amountCells[index, k] for k in centralDict['kineticsSpecies']},
                            initial) + "\n"

    crossSpc = centralDict['crossDependencies']['speciation']
    if not crossSpc['total']:
        crossSpc = None
    speciationBlock = centralDict['crossDependencies']['speciation']
    cmdToNameInput = frames.constant('phreeqcInputNames', (speciationBlock,),
                                     lambda: crossDependenciesManager.byQuantity(speciationBlock, 'input'))
    hasDebye = "DebyeLength" in cmdToNameInput
    peName = cmdToNameInput.get('-la("e-")')
    ehName = cmdToNameInput.get('Eh')
    hasPe = bool(peName or ehName)
    phName = cmdToNameInput.get('-la("H+")')
    hasPH = bool(phName)
    cbName = cmdToNameInput.get('CHARGE_BALANCE')
    hasCB = bool(cbName)
    tkName = cmdToNameInput.get('tk')
    pressureName = cmdToNameInput.get('pressure')

    def temperature(cells):
        if tkName:
            return cells[index, tkName] - 273.15
        return centralDict['tempDefault'] - 273.15

    def pe(cells):
        if peName:
            return cells[index, peName]
        return cells[index, ehName] / (crossDependenciesManager.EH_PER_PE_K * (temperature(cells) + 273.15))

    def cellText(cells, name):
        texts = cells.cache.get(('text', name), False)
        if texts is False:
            texts = cells.cache[('text', name)] = cells.texts(name)
        row = cells.rows.get(index) if texts is not None else None
        return texts[row] if row is not None else cells[index, name]

    def peText(cells):
        return cellText(cells, peName) if peName else pe(cells)

    def pressure(cells):
        return f"-pressure {cells[index, pressureName] / crossDependenciesManager.ATM}\n" if pressureName else ""

    primary = centralDict['primarySpecies']
    phasesPrim, surfacesPrim, exchangesPrim = primary['phases'], primary['surface'], primary['exchange']
    solutionPrim, solutionSet = frames.constant(
        'phreeqcSolution', (primary['primarySpeciesPhantom'], primary['solution']), lambda: _solutionSettings(primary))
    cutoffs = centralDict['cutoffs']
    cutSolution, cutPhases, cutSurface, cutExchange = (cutoffs['solution'], cutoffs['phases'], cutoffs['surface'],
                                                       cutoffs['exchange'])
    preliminary = centralDict['preliminaryEquilibrium']


    surfaceColumns = {}
    if centralDict['solMod'] and hasCB and surfacesPrim:
        try:
            from . import rmphreeqc
        except ImportError:
            import rmphreeqc
        surfaceColumns = rmphreeqc._surfaceColumns(centralDict, centralDict['systemSpecies'])[1]

    def surfaceCharge(cells, primCells):
        charge = 0.0
        for s, (sites, z, siteZ) in surfaceColumns.items():
            amount = cells[index, s]
            charge += amount * z - (amount * siteZ if all(primCells[index, m] > cutSurface for m in sites) else 0.0)
        return charge
    molesWater = centralDict.get('molesStorage') and centralDict.get('cellWaterMass') is not None

    waterCoupled = 'H2O' in commMtrxPart.columns or {'H', 'O'} <= set(commMtrxPart.columns)


    kineticsBefore = (bool(centralDict['kinetics']) and not centralDict['solMod'] and not preliminary
                      and centralDict['dtStep'] > 0)
    kineticsAfter = bool(centralDict['kinetics']) and centralDict['dtStep'] > 0
    stepText = ""
    if kineticsAfter:
        stepText = f'\n-step {timeUnits.toSeconds(centralDict["dtStep"], centralDict["timeUnit"])}\n'
        if centralDict['step_divide']:
            stepText += f"-step_divide {centralDict['step_divide']}\n"

    equilibriumHeader, equilibriumPhases = frames.constant(
        'phreeqcEquilibrium', (centralDict['fixpH'], centralDict.get('fixedPhases'), phasesPrim, kineticPhases),
        lambda: _equilibriumSettings(centralDict, phasesPrim, kineticPhases))
    SI, reversibility = centralDict['SI'], centralDict['mineralReversibility']


    def phasePieces(phase):
        try:
            if type(SI) is dict and type(reversibility) is dict and phase in SI and phase in reversibility:
                return f"\t{phase} {SI[phase]} ", f"  {reversibility[phase]}\n"
        except TypeError:
            pass
        return None, None

    def surfacePieces(surface):
        return f"\t{surface} ", " 100 1 \n"

    def linePieces(name):
        return f"\t{name} ", "\n"


    useText = ""
    if equilibriumHeader is not None: useText += "use equilibrium_phases 1\n"
    if surfacesPrim: useText += "use surface 1\n"
    if exchangesPrim: useText += "use exchange 1\n"

    tail = frames.constant(
        'phreeqcTail', (crossSpc, mctTotals, centralDict.get('MultiCompoundTransport'), centralDict['systemSpecies'],
                        phasesPrim, centralDict.get('molesStorage'), centralDict['userVarBool'],
                        centralDict['userVarList'], kineticPhases, kineticsRan),
        lambda: _tailText(centralDict, crossSpc, mctTotals, phasesPrim, kineticPhases, kineticsRan))

    def nodeSpeciation(commMtrxPart,commMtrx_primSpecies,spcChargeDefaut,spcChargeGeom,speciationCharge,solMod,currentPrimSpecies,
                       withTail=True, direct=False):


        chargeSpc = chargeTarget(centralDict, chargeSpecies(spcChargeGeom, spcChargeDefaut))
        chargeOnPH = speciationCharge and chargeSpc == 'pH'

        def pHText(cells):
            if hasPH:
                return f"\tpH {cellText(cells, phName)}" + ("\tcharge\n" if chargeOnPH else "\n")
            return f"\tpH {centralDict['pHdefault']}\tcharge\n" if chargeOnPH else ""
        scriptMain =f"# node #{index}\n"


        if molesWater:
            water = centralDict['cellWaterMass'][index]
        elif centralDict['water']:
            water = centralDict['water'][index]
        else: water = 1

        if kineticsBefore:
            scriptMain += "\nKINETICS 1\n"
            scriptMain += kineticsScript(commMtrx_primSpecies)
            scriptMain += stepText


        primRow = commMtrx_primSpecies.rows.get(index)
        if equilibriumHeader is not None:
            scriptMain += equilibriumHeader
            blocks = (_sectionBlocks(direct, commMtrx_primSpecies, 'phases', equilibriumPhases, phasePieces, cutPhases)
                      if primRow is not None else None)
            if blocks is not None:
                scriptMain += blocks[primRow]
            else:
                for phase, column, texts, head, end in _sectionLines(direct, commMtrx_primSpecies, 'phases', equilibriumPhases,
                                                                  phasePieces):
                    if column is not None and primRow is not None:
                        amount = column[primRow]
                        text = texts[primRow] if texts is not None else amount
                    else:
                        amount = text = commMtrx_primSpecies[index,phase]
                    if amount > cutPhases:
                        scriptMain += (f"{head}{text}{end}" if head is not None else
                                       f"\t{phase} {SI[phase]} {amount}  {reversibility[phase]}\n")

        if surfacesPrim:
            scriptMain +="\nSURFACE 1\n"
            if preliminary: scriptMain += "equilibrate with solution 1\n"
            blocks = (_sectionBlocks(direct, commMtrx_primSpecies, 'surface', surfacesPrim, surfacePieces, cutSurface)
                      if primRow is not None else None)
            if blocks is not None:
                scriptMain += blocks[primRow]
                edl = blocks[primRow] != ''
            else:
                edl = False
                for surface, column, texts, head, end in _sectionLines(direct, commMtrx_primSpecies, 'surface', surfacesPrim,
                                                                    surfacePieces):
                    if column is not None and primRow is not None:
                        amount = column[primRow]
                        text = texts[primRow] if texts is not None else amount
                    else:
                        amount = text = commMtrx_primSpecies[index,surface]
                    if amount > cutSurface :
                        scriptMain += f"{head}{text}{end}"
                        edl = True
            if edl and hasDebye and commMtrxPart[index,cmdToNameInput["DebyeLength"]] > 0:
                scriptMain +=f"-diffuse_layer {commMtrxPart[index,cmdToNameInput['DebyeLength']]}\n"
            else: scriptMain += "-no_edl\n"
            if centralDict['surfaceCounterIons']: scriptMain += "-only_counter_ions true\n"

        if exchangesPrim:
            scriptMain +="\nEXCHANGE 1\n"
            if preliminary: scriptMain += "equilibrate with solution 1\n"


            blocks = (_sectionBlocks(direct, commMtrx_primSpecies, 'exchange', exchangesPrim, linePieces, cutExchange, True)
                      if primRow is not None else None)
            if blocks is not None:
                scriptMain += blocks[primRow]
            else:
                for exchange, column, texts, head, end in _sectionLines(direct, commMtrx_primSpecies, 'exchange', exchangesPrim,
                                                                     linePieces):
                    if column is None:
                        continue
                    if primRow is not None:
                        amount = column[primRow]
                        text = texts[primRow] if texts is not None else amount
                    else:
                        amount = text = commMtrx_primSpecies[index,exchange]
                    if amount > cutExchange:
                            scriptMain += f"{head}{text}{end}"

        if solMod:
            if preliminary:
                scriptMain +=f"\nSOLUTION 1 #node #{index}\n-units mol/kgw\ntemp {temperature(beforeCells)}\n{pressure(beforeCells)}"
                if 'H2O' in commMtrx_primSpecies:
                    scriptMain += f"-water {beforeCells[index,'H2O']*18.015/1000}\n"
                else:
                    scriptMain += "-water 1\n"

                if crossSpc:
                    if hasPe:
                        scriptMain += f"\tpe {peText(beforeCells)}\n"
                    if hasPH:
                        scriptMain += f"\tpH {cellText(beforeCells, phName)}\n"

                else:
                    scriptMain += f"\tpH {centralDict['pHdefault']}"

                scriptMain += "\n"
                perKgw = (beforeCells[index,'H2O']*18.015/1000 if centralDict.get('molesStorage') and 'H2O' in commMtrx_primSpecies else 1)
                for species in solutionPrim:
                    if commMtrx_primSpecies[index,species] > cutSolution:
                        scriptMain += f"\n\t{species} {commMtrx_primSpecies[index,species] / perKgw}"

                scriptMain += "\n"

                if centralDict['supplementarySolution'] : scriptMain += centralDict['supplementarySolution'] + '\n'


                scriptMain += f"\nend\nSOLUTION 1\n-units mmol/kgw\n-water {water}\nEND\n"
            else:
                currentPrimSpecies = commMtrx_primSpecies
                firstLine, rest = scriptMain.split("\n", 1)
                scriptMain = firstLine + f"""
    SOLUTION 1
    -units mmol/kgw
    # Na 1
    # Cl 1
    -water {water}
    END
        """ + rest

            if kineticsAfter:
                scriptMain += "\nKINETICS 1\n"
                scriptMain += kineticsScript(commMtrx_primSpecies)
                scriptMain += stepText

            scriptMain += "\nSOLUTION_MODIFY 1\n"


            if hasPH:
                scriptMain += f"\npH {cellText(commMtrxPart, phName)}"
            if hasPe:
                scriptMain += f"\npe {peText(commMtrxPart)}"
            if hasPH or hasPe:
                scriptMain += "\n"


            scriptMain += f"-temp {temperature(commMtrxPart)}\n{pressure(commMtrxPart)}"


            waterMoles = currentPrimSpecies[index,'H2O'] if waterCoupled else water * WATER_MOLES_PER_KG
            scriptMain += f"-total_h {waterMoles*2 + currentPrimSpecies[index,'H'] }\n"
            scriptMain += f"-total_o {waterMoles + currentPrimSpecies[index,'O'] }\n"

            if hasCB:
                if surfaceColumns:
                    cb = commMtrxPart[index,cbName]
                    cb += surfaceCharge(commMtrxPart, commMtrx_primSpecies)
                else:
                    cb = cellText(commMtrxPart, cbName)
                scriptMain += f"-cb {cb}\n-totals\n"
            else:
                scriptMain += "-cb 0\n-totals\n"

            currentRow = currentPrimSpecies.rows.get(index)
            blocks = (_sectionBlocks(direct, currentPrimSpecies, 'solution', solutionPrim, linePieces, cutSolution)
                      if currentRow is not None else None)
            if blocks is not None:
                scriptMain += blocks[currentRow]
            else:
                for species, column, texts, head, end in _sectionLines(direct, currentPrimSpecies, 'solution', solutionPrim,
                                                                    linePieces):
                    if column is not None and currentRow is not None:
                        amount = column[currentRow]
                        text = texts[currentRow] if texts is not None else amount
                    else:
                        amount = text = currentPrimSpecies[index,species]
                    if amount > cutSolution:
                        scriptMain += f"{head}{text}{end}"


            scriptMain +="\nRUN_CELLS\n-cells 1\n"

        else:
            scriptMain +=f"""\nSOLUTION 1 #node #{index}
-units mol/kgw
-water {water}
-temp {temperature(beforeCells) if preliminary else temperature(commMtrxPart)}
{pressure(beforeCells) if preliminary else pressure(commMtrxPart)}"""
            if centralDict['densityPhreeqC']: scriptMain += f"-density {centralDict['densityPhreeqC']}\n"

            cells = beforeCells if preliminary else commMtrxPart
            if hasPe:
                scriptMain += f"\tpe {peText(cells)}\n"
            scriptMain += pHText(cells)
            scriptMain += "\n"

            chargeLine = bool(speciationCharge) and chargeSpc in solutionSet
            blocks = (_sectionBlocks(direct, commMtrx_primSpecies, 'solution', solutionPrim, linePieces, cutSolution)
                      if primRow is not None and not chargeLine else None)
            if blocks is not None:
                scriptMain += blocks[primRow]
            else:
                for species, column, texts, head, _ in _sectionLines(direct, commMtrx_primSpecies, 'solution', solutionPrim,
                                                                  linePieces):
                    if column is not None and primRow is not None:
                        amount = column[primRow]
                        text = texts[primRow] if texts is not None else amount
                    else:
                        amount = text = commMtrx_primSpecies[index,species]
                    if amount > cutSolution:
                        scriptMain += f"{head}{text}"
                        scriptMain += "\tcharge\n" if speciationCharge and chargeSpc == species else "\n"

            if centralDict['supplementarySolution'] : scriptMain += centralDict['supplementarySolution'] + '\n'
            if preliminary:
                scriptMain += f"end\nSOLUTION 2\n-units mol/kgw\n-temp {temperature(commMtrxPart)}\n{pressure(commMtrxPart)}"
                scriptMain += pHText(commMtrxPart)
                if hasPe:
                    scriptMain += f"\tpe {peText(commMtrxPart)}\n"
                scriptMain += '\n'
                currentRow = currentPrimSpecies.rows.get(index)
                blocks = (_sectionBlocks(direct, currentPrimSpecies, 'solution', solutionPrim, linePieces, cutSolution)
                          if currentRow is not None and not chargeLine else None)
                if blocks is not None:
                    scriptMain += blocks[currentRow]
                else:
                    for species, column, texts, head, _ in _sectionLines(direct, currentPrimSpecies, 'solution', solutionPrim,
                                                                      linePieces):
                        if column is not None and currentRow is not None:
                            amount = column[currentRow]
                            text = texts[currentRow] if texts is not None else amount
                        else:
                            amount = text = currentPrimSpecies[index,species]
                        if amount > cutSolution:
                            scriptMain += f"{head}{text}"
                            scriptMain += "\tcharge\n" if speciationCharge and chargeSpc == species else "\n"

                scriptMain += useText
                if kineticsAfter:
                    scriptMain += "\nKINETICS 1\n"
                    scriptMain += kineticsScript(commMtrx_primSpecies)
                    scriptMain += stepText


        return scriptMain + tail if withTail else scriptMain

    warnings = 0
    scriptWarnings =""


    excluded = centralDict['crossDependencies']['speciation']['total']


    stoich = stoichMatrix(centralDict, [c for c in commMtrxPart.columns.tolist() if c not in excluded])

    if not beforeTrsptMtrx.empty :
        primSource, primColumns = beforeTrsptMtrx, primaryColumns(beforeTrsptMtrx, stoich)
        currentCells = _Cells(commMtrxPart, primaryColumns(commMtrxPart, stoich))
    else:
        currentCells = _Cells(_EMPTY_FRAME)
        primSource, primColumns = commMtrxPart, primaryColumns(commMtrxPart, stoich)
    primCells = _Cells(primSource, primColumns)
    speciationOut = outputManager.wanted(centralDict, 'speciation')
    commMtrx_primSpecies = pd.DataFrame(primColumns, index=primSource.index) if speciationOut else _EMPTY_FRAME

    pd.set_option('display.max_columns', None)
    partCells = _Cells(commMtrxPart)
    beforeCells = _Cells(beforeTrsptMtrx)
    calcTime = 0
    abort = False
    phreeqcOutput = _EMPTY_FRAME
    results = []
    header = None
    block, filled, blockAddress = None, 0, 0


    speciationColumns  = []
    phasesSet, excludedSet = set(centralDict['primarySpecies']['phases']), set(excluded)
    if mctTotals:
        totalsSet = set(mctTotals)
        speciationColumns += [spc if spc in phasesSet else f"{spc}(mol/kgw)" if spc in totalsSet else f"m_{spc}(mol/kgw)" for spc in centralDict['systemSpecies'] if spc not in excludedSet]
    elif centralDict['primarySpecies']['phases']: speciationColumns += [spc if spc in phasesSet else f"m_{spc}(mol/kgw)" for spc in centralDict['systemSpecies'] if spc not in excludedSet]
    else: speciationColumns += [f"m_{spc}(mol/kgw)" for spc in centralDict['systemSpecies'] if spc not in excludedSet]
    crossOut = centralDict['crossDependencies']['speciation']['output']
    needed = None
    if not speciationOut:
        needed = set(crossOut) | set(speciationColumns) | {f"k_{c}" for c in kineticPhases}
        if centralDict.get('molesStorage'):
            needed.add('mass_H2O')
    columns, rowNames, fullRow = None, None, None

    geometrySpecies = [spc for _, spc in centralDict['speciesChargeGeometry'] or []]


    nodes = list(commMtrxPart.index)

    def nextScripts(first, last):
        nonlocal index
        written = {}
        for position in range(first, last):
            index = nodes[position]
            try:
                if centralDict['chargeGeometryCells']: candidates = chargeCandidates(speciesToNode(index, centralDict['chargeGeometryCells'], geometrySpecies))
                else: candidates = []
                written[position] = nodeSpeciation(partCells, primCells, centralDict['speciesCharge'], candidates,
                                                   centralDict['speciationCharge'], centralDict['solMod'], currentCells,
                                                   withTail=False)
            except Exception:
                break
        return written

    builder = _scriptBuilder() if _AHEAD_NODES > 0 and len(nodes) > 1 else None
    ahead = {}
    for position, index in enumerate(nodes):
        if abort : break

        if centralDict['chargeGeometryCells']: cellChargeCandidates = chargeCandidates(speciesToNode(index, centralDict['chargeGeometryCells'], geometrySpecies))
        else: cellChargeCandidates = []

        try:
            script = ahead.pop(position, None)
            if script is None:
                script = nodeSpeciation(partCells, primCells, centralDict['speciesCharge'],cellChargeCandidates, centralDict['speciationCharge'],centralDict['solMod'],currentCells,
                                        withTail=False, direct=builder is not None and position == 0)
            building = builder is not None and position + 1 < len(nodes) and position + 1 not in ahead
            if building:
                builder.submit(lambda first=position + 1, last=min(position + 1 + _AHEAD_NODES, len(nodes)):
                               nextScripts(first, last))

            ref = time.perf_counter()
            try:
                runNode(solver, script, tail, body=True)
            finally:
                elapsed = time.perf_counter() - ref
                if building:
                    done, written = builder.result()
                    index = nodes[position]
                    if done:
                        ahead.update(written)
            calcTime += elapsed
        except Exception as e:
            where = f"PhreeqC : node #{index}, time step #{centralDict['lStep']+1}, t={centralDict['tStep']}{centralDict['timeUnit']}, PID={os.getpid()} :"

            candidates = ((cellChargeCandidates or list(centralDict['speciesCharge'] or []))
                          if centralDict['speciationCharge'] else [])
            kind = "geometrical dependent counter-balance" if cellChargeCandidates else "counter-balance"
            if candidates:
                scriptWarnings += f"{where} assuming {candidates[0]} as counter-charge species :\n {e}\n"
            else:
                scriptWarnings += f"{where} assuming no counter-charge species :\n {e}\n"

            solved, tried = False, None
            for spc in candidates[1:]:
                warnings += 1
                tried = spc
                scriptWarnings += f"{where} testing {spc} as {kind} species ...\n"
                retry = nodeSpeciation(partCells, primCells, None, spc, True, centralDict['solMod'], currentCells)
                if "\tcharge" not in retry:
                    scriptWarnings += f"{where} {spc} is absent from the solution of this node : speciation without charge balance\n"
                try:
                    ref = time.perf_counter()
                    solver.run_string(retry)
                    calcTime += time.perf_counter() - ref
                    scriptWarnings += f"{where} success !\n"
                    solved = True
                    break
                except Exception as r:
                    scriptWarnings += f"{where} {r}\n"


            if not solved:
                if tried is None:
                    warnings += 1
                scriptWarnings += f"{where} Fatal PhreeqC error. Aborted PhreeqC batch :\n"
                scriptWarnings += (nodeSpeciation(partCells, primCells, None, tried, True, centralDict['solMod'], currentCells)
                                   if tried is not None else
                                   nodeSpeciation(partCells, primCells, centralDict['speciesCharge'], cellChargeCandidates,
                                                  centralDict['speciationCharge'], centralDict['solMod'], currentCells))
                print('\nSpeciation batch aborted. See warning.log file.', end = '')
                abort = True


        status = None
        if not abort and _afterReader is not None:
            text, nrows, ncols, status = _afterRun(solver, header, block, filled, blockAddress, columns)


        if not abort and (status is None or text):
            for line in newWarnings(text if status is not None else warningText(solver), centralDict.get('phreeqcRun'),
                                    seen):
                warnings += 1
                scriptWarnings += (f"PhreeqC : node #{index}, time step #{centralDict['lStep']+1}, t={centralDict['tStep']}"
                                   f"{centralDict['timeUnit']}, PID={os.getpid()} : {line} (warning of this kind written "
                                   "once per run)\n")

        if status is None:
            nrows = solver.row_count
        if nrows and not abort and status == 0:
            results.append((rowNames, filled))
            filled += 1
        elif nrows and not abort:
            if status is None:
                ncols = solver.column_count
            if header is None or ncols != len(header):
                known = getattr(solver, '_pycteHeader', None)
                if (known is not None and known[0] == tail and known[1] == ncols
                        and getattr(solver, '_pycteTail', None) == tail):
                    header = known[2]
                else:
                    header = selectedOutputRow(solver, 0, ncols)
                    if getattr(solver, '_pycteTail', None) == tail:
                        solver._pycteHeader = (tail, ncols, header)
                columns = _readColumns(header, needed)
                rowNames = header if columns is None else columns[3]

            width = len(rowNames)
            if block is None:
                block = np.empty((len(commMtrxPart.index), width))
                blockAddress = block.ctypes.data
            target = block[filled] if block.shape[1] == width and filled < len(block) else None
            if status in (2, 3):
                row = selectedOutputValues(solver, nrows - 1, ncols)
            elif columns is None:
                row = selectedOutputRow(solver, nrows - 1, ncols, target)
            else:
                if fullRow is None or len(fullRow) != ncols:
                    fullRow = np.empty(ncols)
                row = selectedOutputRow(solver, nrows - 1, ncols, fullRow if target is not None else None)
                if row is None:
                    target[...] = fullRow[columns[0]]
            if row is not None and columns is not None:
                row = [row[j] for j in columns[0].tolist()]
            if row is None:
                results.append((rowNames, filled))
                filled += 1
            else:
                results.append((rowNames, row))
        elif not nrows:
            warnings += 1
            scriptWarnings +=f"PhreeqC : node #{index}, time step #{centralDict['lStep']+1}, t={centralDict['tStep']}{centralDict['timeUnit']}, PID={os.getpid()} : no PhreeqC ouput ...\n"
            scriptWarnings +=f"PhreeqC : node #{index}, time step #{centralDict['lStep']+1}, t={centralDict['tStep']}{centralDict['timeUnit']}, PID={os.getpid()} : aborted PhreeqC batch :\n"
            scriptWarnings += nodeSpeciation(partCells, primCells, None, None, centralDict['speciationCharge'], centralDict['solMod'],currentCells)
            abort = True

    if abort:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), warnings, scriptWarnings, abort, calcTime, initWorker
    else:
        phreeqcOutput = selectedOutputFrame(results, block)
        phreeqcOutput.index = commMtrxPart.index


        crossIn = centralDict['crossDependencies']['speciation']['input']
        crossTrspt = centralDict['crossDependencies']['transport']['total']
        comm = centralDict['commMtrx']
        coupledVariables = list(centralDict['coupledVariables'])


        sameNodes = comm.index.equals(phreeqcOutput.index)
        rows = None
        if not sameNodes and comm.index.is_unique and phreeqcOutput.index.is_unique:
            rows = comm.index.get_indexer(phreeqcOutput.index)
            if not np.all(rows >= 0):
                rows = None
        if (_floatFrame(phreeqcOutput) and _floatFrame(comm) and _floatFrame(commMtrxPart)
                and (sameNodes or rows is not None) and len(set(coupledVariables)) == len(coupledVariables)):
            outputValues = phreeqcOutput.to_numpy()
            outputPos = {name: j for j, name in enumerate(phreeqcOutput.columns.tolist())}
            water = outputValues[:, outputPos['mass_H2O']] if centralDict.get('molesStorage') else None
            speciesCols = iter(speciationColumns)
            values = np.empty((len(coupledVariables), len(phreeqcOutput)))


            plainRows, plainCols, waterRows, waterCols = [], [], [], []
            for j, c in enumerate(coupledVariables):
                if c in crossOut:
                    plainRows.append(j); plainCols.append(outputPos[c])
                elif c in crossIn or c in crossTrspt:
                    values[j] = comm[c].to_numpy() if rows is None else comm[c].to_numpy()[rows]
                elif c in kineticPhases:
                    next(speciesCols)
                    if kineticsRan:
                        plainRows.append(j); plainCols.append(outputPos[f"k_{c}"])
                    else:
                        values[j] = commMtrxPart[c].to_numpy()
                else:
                    col = next(speciesCols)
                    if water is not None and col.endswith('(mol/kgw)'):
                        waterRows.append(j); waterCols.append(outputPos[col])
                    else:
                        plainRows.append(j); plainCols.append(outputPos[col])
            if next(speciesCols, None) is not None:
                raise ValueError("PhreeqC output : more species columns than coupledVariables entries (check systemSpecies)")
            if plainRows:
                values[plainRows] = outputValues[:, plainCols].T
            if waterRows:
                values[waterRows] = (outputValues[:, waterCols] * water[:, None]).T
            commMtrxSpct = pd.DataFrame(values.T, index=phreeqcOutput.index, columns=frames.columnIndex(coupledVariables))
        else:
            waterKg = phreeqcOutput['mass_H2O'] if centralDict.get('molesStorage') else None
            speciesCols = iter(speciationColumns)
            columns = {}
            for c in centralDict['coupledVariables']:
                if c in crossOut:
                    columns[c] = phreeqcOutput[c]
                elif c in crossIn or c in crossTrspt:
                    columns[c] = centralDict['commMtrx'][c]
                elif c in kineticPhases:
                    next(speciesCols)
                    columns[c] = phreeqcOutput[f"k_{c}"] if kineticsRan else commMtrxPart[c]
                else:
                    col = next(speciesCols)
                    columns[c] = phreeqcOutput[col] * waterKg if waterKg is not None and col.endswith('(mol/kgw)') else phreeqcOutput[col]
            if next(speciesCols, None) is not None:
                raise ValueError("PhreeqC output : more species columns than coupledVariables entries (check systemSpecies)")
            commMtrxSpct = pd.DataFrame(columns, index=phreeqcOutput.index)

        return commMtrxSpct, commMtrx_primSpecies, phreeqcOutput, warnings, scriptWarnings, abort, calcTime, initWorker


_workerDatabase = None


def workerSpeciationPhreeqC(centralDict, commMtrxPart, beforeTrsptMtrx):
    global _workerDatabase
    database = (str(centralDict['chemPath']), centralDict.get('knobs'), centralDict.get('kineticRates'))
    if database != _workerDatabase:
        resetPhreeqC()
        _workerDatabase = database
    return speciationPhreeqC(centralDict, commMtrxPart, beforeTrsptMtrx)


class _Block:
    def __init__(self):
        self.solver = None
        self.database = None
        self.seen = {'run': None, 'kinds': set()}

    def release(self):
        if self.solver is not None:
            try:
                self.solver.destroy_iphreeqc()
            except Exception as r:
                warningManager.warn(f"PhreeqC : IPhreeqc not released by destroy_iphreeqc() : {r}")
            self.solver = None


_blocks = []
_threads = None


def blockSpeciationPhreeqC(block, centralDict, commMtrxPart, beforeTrsptMtrx):
    database = (str(centralDict['chemPath']), centralDict.get('knobs'), centralDict.get('kineticRates'))
    if database != block.database:
        block.release()
        block.database = database
    return speciationPhreeqC(centralDict, commMtrxPart, beforeTrsptMtrx, block)


def _blockThreads(n):
    global _threads
    while len(_blocks) < n:
        _blocks.append(_Block())
    if _threads is None or _threads._max_workers < n:
        if _threads is not None:
            _threads.shutdown(wait=True)
        from concurrent.futures import ThreadPoolExecutor
        _threads = ThreadPoolExecutor(max_workers=n, thread_name_prefix='pycte-phreeqc')
    return _blocks[:n], _threads


WORKER_KEYS = frozenset({
    'MultiCompoundTransport', 'SI', 'cellWaterMass', 'chargeGeometryCells', 'chemPath', 'commMtrx', 'coupledVariables',
    'crossDependencies', 'cutoffs', 'densityPhreeqC', 'dtStep', 'firstStepEquilibrium', 'fixedPhases', 'fixpH',
    'kineticRates', 'kinetics', 'kineticsM0', 'kineticsSpecies', 'knobs', 'lStep', 'mctTotals',
    'mineralReversibility', 'molesStorage', 'output', 'pHdefault', 'paths', 'phreeqcRun', 'preliminaryEquilibrium',
    'primToSecSpecies', 'primarySpecies', 'solMod', 'speciationCharge', 'speciesCharge', 'speciesChargeGeometry',
    'step_divide', 'stoichPhreeqC', 'supplementarySolution', 'surfaceCounterIons', 'systemSpecies', 'tStep',
    'tempDefault', 'timeUnit', 'userVarBool', 'userVarList', 'water',
})


def _workerDict(centralDict):
    light = {k: v for k, v in centralDict.items() if k in WORKER_KEYS}
    comm = light.get('commMtrx')
    try:
        crossDep = centralDict['crossDependencies']
        read = set(crossDep['speciation']['input']) | set(crossDep['transport']['total'])
    except (KeyError, TypeError):
        read = None
    if read is not None and isinstance(comm, pd.DataFrame) and comm.columns.is_unique:
        light['commMtrx'] = comm[[c for c in comm.columns.tolist() if c in read]]
    output = light.get('output')
    if isinstance(output, dict):
        light['output'] = {k: v for k, v in output.items() if k == 'speciation'}
    return light


def multiCompoundSetup(centralDict):
    from . import extractDB
    cd = centralDict

    def fail(message):
        raise ValueError(f"MultiCompoundTransport : {message}")

    def warn(message):
        warningManager.warn(f"MultiCompoundTransport : {message}")

    crossSpc = cd['crossDependencies']['speciation']
    cbName = crossDependenciesManager.byQuantity(crossSpc, 'input').get('CHARGE_BALANCE')
    if not cbName:
        fail("the charge balance must be coupled : add 'chargebalance' to coupledVariables, to the initial conditions "
             "and to crossDependencies = {'speciation' : ['chargebalance', ..]}")
    for key in ('preliminaryEquilibrium', 'NernstPlanck', 'donnan', 'activityGradient'):
        if cd.get(key):
            fail(f"{key} is not available (it needs the species)")
    if not cd['solMod']:
        cd['solMod'] = True
        warn("solMod forced to True (SOLUTION_MODIFY with the totals, -total_h, -total_o and -cb)")

    db = extractDB.extract_master_species(cd['chemPath'])
    masters = db['SOLUTION_MASTER_SPECIES']
    masterOf = dict(zip(masters, db['SOLUTION_MASTER_ELEMENT']))
    redox = {el: states for el, states in extractDB.group_redox_states(masters).items() if el not in ('H', 'O')}
    primaryState = {el: next((s for s in states if masterOf.get(s) == masterOf.get(el)), None) for el, states in redox.items()}
    element = lambda s: s.split('(')[0]
    present = {element(s) for s in cd['primarySpecies']['solution'] if s not in ('H', 'O', 'H2O')}
    totals = list(dict.fromkeys(s for s in masters if element(s) in present and element(s) not in ('H', 'O')
                                and (s in redox[element(s)] if element(s) in redox else s == element(s))))
    totals += ['H', 'O']

    crossNames = list(crossSpc['total']) + list(cd['crossDependencies']['transport']['total'])
    surfaceSpecies = [s for s in db['SURFACE_SPECIES'] if s not in db['SOLUTION_MASTER_ELEMENT']]
    immobile = set(db['SURFACE_MASTER_SPECIES'] + surfaceSpecies + db['EXCHANGE_SPECIES'] + db['PHASES']
                   + list(cd['kineticsSpecies'] or []))
    cmdToName = crossDependenciesManager.byQuantity(crossSpc, 'total')
    pHName, peName, ehName = cmdToName.get('-la("H+")'), cmdToName.get('-la("e-")'), cmdToName.get('Eh')
    tkName = cmdToName.get('tk')

    def composition(name):
        if name == 'H2O':
            return {'H': 2, 'O': 1}
        if name in totals:
            return {name: 1}
        if name in redox and primaryState[name]:
            return {primaryState[name]: 1}
        return cd['primToSecSpecies'].get(name)

    def linear(tab):
        position = {t: k for k, t in enumerate(totals)}
        out = np.zeros((len(tab), len(totals)))
        touched = set()
        for col in tab.columns:
            comp = composition(col)
            if comp is None:
                fail(f"'{col}' is neither a species of {cd['chemPath'].name} nor a total")
            values = None
            for prim, coeff in comp.items():
                if prim not in totals:
                    fail(f"'{col}' decomposes into '{prim}', which is not a transported total")
                if values is None:
                    values = tab[col].astype(float).to_numpy()
                out[:, position[prim]] += coeff * values
                touched.add(prim)
        kept = [t for t in totals if t in touched]
        return pd.DataFrame(out[:, [position[t] for t in kept]], index=tab.index, columns=kept)

    def initialSolution(tab, pH, pe, temp):
        solver = newIPhreeqc()
        loadDatabase(solver, cd)
        punch = ("SELECTED_OUTPUT\n-reset false\n-totals" + "".join(f"\t{t}" for t in totals if t not in ('H', 'O'))
                 + '\nUSER_PUNCH\n-headings\tH\tO\tchargebalance\n10 PUNCH TOT("H"), TOT("O"), CHARGE_BALANCE\nEND\n')
        rows = []
        for k, index in enumerate(tab.index):
            given = {}
            for col in tab.columns:
                if col in masters:
                    comp = {col: 1}
                else:
                    comp = composition(col)
                    if comp is None:
                        fail(f"'{col}' is neither a species of {cd['chemPath'].name} nor a total")
                for prim, coeff in comp.items():
                    if prim not in ('H', 'O'):
                        given[prim] = given.get(prim, 0.0) + coeff * float(tab.at[index, col])
            script = (f"SOLUTION 1\n-units mol/kgw\n-water 1\n-temp {temp[k]}\n"
                      f"pH {pH[k]}\npe {pe[k]}\n")
            script += "".join(f"\t{name} {value}\n" for name, value in given.items() if value > cd['cutoffs']['solution'])
            try:
                solver.run_string(script + punch)
            except Exception as e:
                fail(f"PhreeqC initial solution failed (node {index}) :\n{e}\n{script}")
            out = solver.get_selected_output_array()
            res = dict(zip(out[0], out[-1]))
            rows.append({**{t: res[f"{t}(mol/kgw)"] for t in totals if t not in ('H', 'O')},
                         'H': res['H'], 'O': res['O'], cbName: res['chargebalance']})
        return pd.DataFrame(rows, index=tab.index)

    def convert(tab, what):
        cols = [c for c in tab.columns if c not in crossNames and c not in immobile and c not in cd['coord']]
        if 'H2O' in cols or {'H', 'O'} <= set(cols):
            return linear(tab[cols]), "species / totals decomposition"
        if 'H' in cols or 'O' in cols:
            fail(f"{what} : give both H and O totals (water included), or H2O")
        pH = tab[pHName].to_numpy() if pHName in tab else [cd['pHdefault']] * len(tab)

        temp = (tab[tkName].to_numpy() if tkName in tab else np.full(len(tab), float(cd['tempDefault']))) - 273.15
        pe = (tab[peName].to_numpy() if peName in tab
              else tab[ehName].to_numpy() / (crossDependenciesManager.EH_PER_PE_K * (np.asarray(temp, dtype=float) + 273.15))
              if ehName in tab else [4] * len(tab))
        return initialSolution(tab[cols], pH, pe, temp), "PhreeqC initial solution (pH, pe, totals)"

    ci = cd['commMtrx']
    tot, how = convert(ci, 'initial conditions')
    missing = [t for t in totals if t not in tot.columns]
    for t in missing:
        tot[t] = 0.0
    crossCols = [s for s in cd['coupledVariables'] if s in crossNames]
    kept = [s for s in cd['coupledVariables'] if s not in crossNames and s in immobile]
    comm = pd.concat([ci[cd['coord'] + crossCols], tot[totals], ci[kept]], axis=1)
    if cbName in tot:
        comm[cbName] = tot[cbName]

    speciation = crossCols + totals + kept
    ps = cd['primarySpecies']
    ps['solution'] = totals + ['H2O']
    ps['total'] = ps['solution'] + ps['exchange'] + ps['surface'] + ps['phases']
    cd['primToSecSpecies'].update({t: {t: 1} for t in totals})
    cd.update({
        'commMtrx': comm[cd['coord'] + speciation].copy(),
        'coupledVariables': speciation,
        'systemSpecies': [s for s in speciation if s not in crossNames],
        'mctTotals': totals,
        'transportedSpecies': totals + [cbName],
        })
    cd['anythingButSpecies'] = [c for c in cd['commMtrx'].columns if c not in speciation]

    for key in ('firstBoundary', 'secondBoundary'):
        values = cd.get(key)
        if not values:
            continue
        unknown = [k for k in values if k not in crossNames and k not in immobile and composition(k) is None and k not in masters]
        if unknown:
            fail(f"{key} : {unknown} are neither totals nor species of the initial conditions (give the boundary "
                 f"with the same names as the initial conditions, or as totals)")
        tab = pd.DataFrame([{k: float(v) for k, v in values.items()}])
        if not [c for c in tab.columns if c not in crossNames and c not in immobile and c not in cd['coord']]:
            continue
        btot, _ = convert(tab, key)
        converted = {t: float(btot[t].iloc[0]) for t in btot.columns if t in totals}
        if cbName in btot:
            converted[cbName] = float(btot[cbName].iloc[0])
        elif cbName in values:
            converted[cbName] = float(values[cbName])
        else:
            warn(f"{key} has no chargebalance : Neumann condition for the charge balance on this side")
        cd[key] = converted

    for k, group in enumerate(cd.get('renewal') or []):
        values = group['concentration']
        if not values:
            continue
        where = f"renewal, group {k}"
        unknown = [c for c in values if c not in crossNames and c not in immobile and composition(c) is None and c not in masters]
        if unknown:
            fail(f"{where} : {unknown} are neither totals nor species of the initial conditions")
        kept = {c: float(v) for c, v in values.items() if c in immobile or (c in crossNames and c != cbName)}
        tab = pd.DataFrame([{c: float(v) for c, v in values.items()}])
        converted = {}
        if [c for c in tab.columns if c not in crossNames and c not in immobile and c not in cd['coord']]:
            btot, _ = convert(tab, where)
            converted = {t: float(btot[t].iloc[0]) for t in btot.columns if t in totals}
            if cbName in btot:
                converted[cbName] = float(btot[cbName].iloc[0])
        if cbName not in converted:
            if cbName not in values:
                warn(f"{where} has no chargebalance : 0 is used for the renewed cells")
            converted[cbName] = float(values.get(cbName, 0.0))
        group['concentration'] = {**converted, **kept}

    for key in ('speciesDiffCoeff', 'speciesPorosity'):
        stale = [s for s in (cd.get(key) or {}) if s not in cd['transportedSpecies']]
        if stale:
            warn(f"{key} : {stale} are not transported totals (ignored)")

    print(f"MultiCompoundTransport : initial conditions -> totals ({how}), "
          f"transported : {', '.join(totals)}, {cbName}")
    if missing:
        warn(f"totals not given in the initial conditions, set to 0 : {', '.join(missing)}")
    return centralDict


def debyeWarning(centralDict):
    if centralDict.get('debyeWarned'):
        return
    name = crossDependenciesManager.byQuantity(centralDict['crossDependencies']['speciation'], 'input').get('DebyeLength')
    if not name or centralDict.get('debyeWarned'):
        return
    centralDict['debyeWarned'] = True
    if not centralDict['primarySpecies']['surface']:
        warningManager.warn(f"crossDependencies : {name} (DebyeLength) not used, the system has no SURFACE")
        return
    values = centralDict['commMtrx'][name].to_numpy(dtype=float)
    notPositive = np.flatnonzero(~(values > 0))
    if notPositive.size:
        warningManager.warn(f"crossDependencies : {name} (DebyeLength) <= 0 at {notPositive.size} node(s) "
                            f"(first : {centralDict['commMtrx'].index[notPositive[0]]}) : no diffuse layer there (-no_edl)")


def _inputColumns(centralDict):
    excluded = centralDict['crossDependencies']['speciation']['total']
    transportOnly = [c for c in centralDict['crossDependencies']['transport']['total'] if c not in excluded]
    phreeqcInput = [c for c in centralDict['coupledVariables'] if c not in transportOnly]
    return phreeqcInput, [s for s in phreeqcInput if s not in excluded]


def spct(centralDict):
    startPhreeqC = time.perf_counter()
    display.stepPrint("PhreeqC", end=" ", flush=True)

    excluded = centralDict['crossDependencies']['speciation']['total']


    phreeqcInput, phreeqcSpecies = frames.constant(
        'phreeqcInput', (excluded, centralDict['crossDependencies']['transport']['total'], centralDict['coupledVariables']),
        lambda: _inputColumns(centralDict))
    stoichMatrix(centralDict, phreeqcSpecies)
    debyeWarning(centralDict)

    if centralDict['speciationThreads'] > 1:
        chunk_size = int(np.ceil(len(centralDict['commMtrx']) / centralDict['speciationThreads']))
        commMtrxInput = _selectColumns(centralDict['commMtrx'], phreeqcInput)
        commMtrxSplit = [commMtrxInput.iloc[i:i + chunk_size] for i in range(0, len(commMtrxInput), chunk_size)]


        if centralDict['preliminaryEquilibrium']:
            assert len(centralDict['commMtrx'][phreeqcInput]) == len(centralDict["beforeTrsptMtrx"][phreeqcInput])

            beforeTrsptMtrx = centralDict["beforeTrsptMtrx"][phreeqcInput].copy()
            commMtrxSplitbeforeTrspt = [beforeTrsptMtrx[phreeqcInput].iloc[i:i + chunk_size] for i in range(0, len(centralDict['commMtrx'][phreeqcInput]), chunk_size)]
        else:
            commMtrxSplitbeforeTrspt = [_EMPTY_FRAME] * len(commMtrxSplit)


        blocks, threads = _blockThreads(len(commMtrxSplit))
        light = _workerDict(centralDict)
        futures = {}
        for i,chunk in enumerate(commMtrxSplit):
            fut = threads.submit(blockSpeciationPhreeqC, blocks[i], dict(light), chunk.copy(),
                                 commMtrxSplitbeforeTrspt[i].copy())
            futures[fut] = i

        results = [None] * len(commMtrxSplit)
        for future, i in futures.items():
            try:
                results[i] = future.result()
            except Exception:
                import traceback
                traceback.print_exc()
                raise


        df1, df3, df4, intgr, strg, Bool, calc, initWorker = zip(*results)

        commMtrxSpct = pd.concat(df1, ignore_index=True)

        commMtrx_primSpecies = pd.concat(df3, ignore_index=True)
        phreeqcOutput = pd.concat(df4, ignore_index=True)
        totalWarnings = sum(intgr)
        calcPrcsTime = sum(calc)
        calcWallClock = max(calc)
        abort = any(Bool)
        init = max(initWorker)
        totalScriptWarnings = "".join(strg)

    else:
        if centralDict['preliminaryEquilibrium']:
            beforeTrspt = centralDict["beforeTrsptMtrx"][phreeqcInput].copy()
        else:
            beforeTrspt = _EMPTY_FRAME

        commMtrxSpct, commMtrx_primSpecies, phreeqcOutput, totalWarnings, totalScriptWarnings, abort, calcWallClock, init = speciationPhreeqC(centralDict,
                                                        _selectColumns(centralDict['commMtrx'], phreeqcInput),beforeTrspt )
        calcPrcsTime = calcWallClock

    if totalWarnings or abort:
        warningManager.block(f"PhreeqC, time = {centralDict['tStep']}{centralDict['timeUnit']}, time step #{centralDict['lStep']+1} : the {totalWarnings} following warnings occurred ...\n"
                             f"{totalScriptWarnings}\n", totalWarnings)
    if abort:
        raise RuntimeError(f"PhreeqC : fatal error at time step #{centralDict['lStep']+1}, the speciation batch was "
                           "aborted (PhreeqC messages and script of the node above in warning.log)")


    comm = centralDict['commMtrx']
    coord = list(centralDict['coord'])
    computed = commMtrxSpct.columns.tolist()
    if (_floatFrame(comm) and _floatFrame(commMtrxSpct) and commMtrxSpct.index.equals(comm.index)
            and len(set(coord)) == len(coord) and not set(coord) & set(computed)
            and set(comm.columns.tolist()) <= set(coord) | set(computed)):
        spctValues = commMtrxSpct.to_numpy()
        spctPos = {c: j for j, c in enumerate(computed)}
        full = np.empty((len(comm.columns), len(comm)))

        fromSpct, spctCols = [], []
        for j, c in enumerate(comm.columns.tolist()):
            if c in coord:
                full[j] = comm[c].to_numpy()
            else:
                fromSpct.append(j); spctCols.append(spctPos[c])
        if fromSpct:
            full[fromSpct] = spctValues[:, spctCols].T
        commMtrxSpct = pd.DataFrame(full.T, index=comm.index, columns=comm.columns)
    else:
        commMtrxSpct = pd.concat([comm[coord],commMtrxSpct], axis=1)
        commMtrxSpct = commMtrxSpct[comm.columns]
    if centralDict.get('molesStorage'):
        waterMass = (phreeqcOutput['mass_H2O'] if phreeqcOutput.index.equals(comm.index)
                     else pd.concat([comm[coord],phreeqcOutput], axis=1)['mass_H2O'])
        centralDict['cellWaterMass'] = waterMass.to_numpy(dtype=float)

    centralDict.update({
        "commMtrx": commMtrxSpct,
        "PhreeqCCalcTime_WallClock": centralDict['PhreeqCCalcTime_WallClock']  + calcWallClock,
        "PhreeqCCalcTime_ProcessorTime": centralDict["PhreeqCCalcTime_ProcessorTime"] + calcPrcsTime,
        "PhreeqCInterfTime_WallClock": centralDict['PhreeqCInterfTime_WallClock'] + time.perf_counter() - startPhreeqC - calcWallClock - init,
        "PhreeqCInitTime" : centralDict["PhreeqCInitTime"] + init,
        "PhreeqCTotalTime" : centralDict['PhreeqCTotalTime'] + time.perf_counter() - startPhreeqC,
        })


    if outputManager.wanted(centralDict, 'speciation'):
        coords = frames.columnsOf(comm, coord)
        commMtrx_primSpecies = pd.concat([coords,commMtrx_primSpecies], axis=1)
        phreeqcOutput = pd.concat([coords,phreeqcOutput], axis=1)
        outputManager.write(centralDict, commMtrx_primSpecies, 'primarySpecies', 'PrimarySpecies')
        outputManager.write(centralDict, phreeqcOutput, 'speciation', 'PhreeqC')

    display.stepPrint(f"({writeTime((time.perf_counter() - startPhreeqC))})")
    return centralDict
