import time
from pathlib import Path

import numpy as np

try:
    from . import display
    from . import outputManager
    from . import timeUnits
except ImportError:
    import display
    import outputManager
    import timeUnits

OUTPUT_FILE = "monod.txt"
MAX_TERMS = 2
REACTION_KEYS = ('name', 'muMax', 'biomass', 'terms', 'stoichiometry', 'cells', 'growth', 'maxFraction', 'logCell')
TERM_KEYS = ('species', 'K')


def _error(message):
    raise ValueError(f"monodReactions : {message}")


def _number(value):
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool) and np.isfinite(float(value))


def check(value):
    reactions = [value] if isinstance(value, dict) else value
    if not isinstance(reactions, (list, tuple)) or not reactions:
        raise ValueError("expected a reaction or a non-empty list of reactions {'muMax': ..., 'biomass': ..., "
                         "'terms': [...], 'stoichiometry': {...}}")
    for i, rx in enumerate(reactions):
        name = f"reaction {i}"
        if not isinstance(rx, dict):
            raise ValueError(f"{name} : expected a dict")
        unknown = [k for k in rx if k not in REACTION_KEYS]
        if unknown:
            raise ValueError(f"{name} : unknown key(s) {unknown}, allowed : {', '.join(REACTION_KEYS)}")
        for key in ('muMax', 'biomass', 'terms', 'stoichiometry'):
            if key not in rx:
                raise ValueError(f"{name} : '{key}' is required")
        for key in ('muMax', 'biomass'):
            if not _number(rx[key]) or rx[key] < 0:
                raise ValueError(f"{name} : '{key}' must be a number >= 0")
        terms = rx['terms']
        if isinstance(terms, dict):
            terms = [terms]
        if not isinstance(terms, (list, tuple)) or not 1 <= len(terms) <= MAX_TERMS:
            raise ValueError(f"{name} : 'terms' is a list of 1 or {MAX_TERMS} Monod terms {{'species': {{...}}, 'K': ...}}")
        for j, term in enumerate(terms):
            if not isinstance(term, dict) or set(term) - set(TERM_KEYS) or not set(TERM_KEYS) <= set(term):
                raise ValueError(f"{name}, term {j} : expected {{'species': {{column: coefficient}}, 'K': half-saturation}}")
            if not _number(term['K']) or term['K'] <= 0:
                raise ValueError(f"{name}, term {j} : 'K' must be a number > 0")
            species = term['species']
            if isinstance(species, str):
                species = {species: 1.0}
            if not isinstance(species, dict) or not species or not all(_number(v) for v in species.values()):
                raise ValueError(f"{name}, term {j} : 'species' is a column name or a dict {{column: coefficient}}")
        stoich = rx['stoichiometry']
        if not isinstance(stoich, dict) or not stoich or not all(_number(v) for v in stoich.values()):
            raise ValueError(f"{name} : 'stoichiometry' is a dict {{column: coefficient}} (< 0 consumed, > 0 produced)")
        if not any(v < 0 for v in stoich.values()):
            raise ValueError(f"{name} : 'stoichiometry' consumes nothing (no negative coefficient)")
        if 'maxFraction' in rx and (not _number(rx['maxFraction']) or not 0 < rx['maxFraction'] <= 1):
            raise ValueError(f"{name} : 'maxFraction' must be in ]0, 1]")
        if 'growth' in rx and not isinstance(rx['growth'], (bool, np.bool_)):
            raise ValueError(f"{name} : 'growth' is True (X = X0 + extent) or False (X = X0)")


def _cells(value, nNodes, name):
    if value is None:
        return np.arange(nNodes)
    array = np.asarray(value)
    if array.dtype == bool:
        if array.shape != (nNodes,):
            _error(f"{name} : boolean 'cells' must have one value per node ({nNodes}), got {array.shape}")
        if not array.any():
            _error(f"{name} : 'cells' selects no node")
        return np.flatnonzero(array)
    array = np.atleast_1d(array)
    if array.size == 0 or array.dtype.kind not in 'iu' or array.min() < -nNodes or array.max() >= nNodes:
        _error(f"{name} : 'cells' are node indices in [-{nNodes}, {nNodes - 1}] or a boolean mask")
    cells = array.astype(int) % nNodes
    if len(np.unique(cells)) != len(cells):
        _error(f"{name} : a cell is listed twice")
    return cells


def _normalize(rx, i, nNodes):
    name = f"reaction {i}" + (f" ({rx['name']})" if rx.get('name') else "")
    terms = rx['terms'] if isinstance(rx['terms'], (list, tuple)) else [rx['terms']]
    terms = [{'species': ({t['species']: 1.0} if isinstance(t['species'], str)
                          else {s: float(c) for s, c in t['species'].items()}),
              'K': float(t['K'])} for t in terms]
    cells = _cells(rx.get('cells'), nNodes, name)
    logCell = rx.get('logCell')
    if logCell is None:
        logPos = 0
    else:
        where = np.flatnonzero(cells == int(logCell) % nNodes)
        if not len(where):
            _error(f"{name} : logCell {logCell} is not one of its cells")
        logPos = int(where[0])
    return {'name': name, 'label': rx.get('name') or f"reaction{i}",
            'muMax': float(rx['muMax']), 'biomass': float(rx['biomass']), 'terms': terms,
            'stoichiometry': {s: float(c) for s, c in rx['stoichiometry'].items()},
            'cells': cells, 'growth': bool(rx.get('growth', True)),
            'maxFraction': float(rx.get('maxFraction', 0.5)), 'logPos': logPos}


def columnsOf(reactions):
    names = []
    for rx in reactions:
        for term in rx['terms']:
            names += list(term['species'])
        names += list(rx['stoichiometry'])
    return list(dict.fromkeys(names))


def _checkColumns(reactions, columns, coords=()):
    columns = set(columns) - set(coords)
    for rx in reactions:
        missing = [c for c in columnsOf([rx]) if c not in columns]
        if missing:
            _error(f"{rx['name']} : {missing} are not columns of the coupled variables")


def setup(centralDict, value):
    check(value)
    comm = centralDict['commMtrx']
    reactions = [_normalize(rx, i, len(comm)) for i, rx in enumerate([value] if isinstance(value, dict) else value)]

    if not centralDict.get('MultiCompoundTransport'):
        _checkColumns(reactions, comm.columns, centralDict.get('coord') or [])
    folder = Path(centralDict['inputPath']) / "monod"
    centralDict['paths']['monod'] = str(folder)
    return {'monodReactions': reactions,
            'monodExtent': {rx['label'] + f"#{i}": np.zeros(len(rx['cells'])) for i, rx in enumerate(reactions)},
            'monodFile': str(folder / OUTPUT_FILE),
            'monodChecked': not centralDict.get('MultiCompoundTransport')}


def _water(centralDict, rows):
    water = centralDict.get('cellWaterMass') if centralDict.get('molesStorage') else None
    if water is None:
        return np.ones(len(rows))
    return np.asarray(water, dtype=float)[rows]


def rate(rx, comm, extent, water=None):
    rows = rx['cells']
    water = np.ones(len(rows)) if water is None else water
    values = []
    r = rx['muMax'] * (rx['biomass'] + (extent if rx['growth'] else 0.0))
    for term in rx['terms']:
        s = np.zeros(len(rows))
        for column, coefficient in term['species'].items():
            s += coefficient * comm[column].to_numpy(dtype=float)[rows]
        s = np.maximum(s / water, 0.0)
        values.append(s)
        r = r * s / (term['K'] + s)
    return r, values


def apply(centralDict, dtSeconds):
    comm = centralDict['commMtrx']
    if not centralDict.get('monodChecked'):
        _checkColumns(centralDict['monodReactions'], comm.columns, centralDict.get('coord') or [])
        centralDict['monodChecked'] = True
    lines = []
    for i, rx in enumerate(centralDict['monodReactions']):
        key = rx['label'] + f"#{i}"
        extent = centralDict['monodExtent'][key]
        rows = rx['cells']
        water = _water(centralDict, rows)
        r, s = rate(rx, comm, extent, water)
        xi = r * dtSeconds
        for column, coefficient in rx['stoichiometry'].items():
            if coefficient < 0:
                available = np.maximum(comm[column].to_numpy(dtype=float)[rows] / water, 0.0)
                xi = np.minimum(xi, rx['maxFraction'] * available / -coefficient)
        xi = np.maximum(xi, 0.0)
        for column, coefficient in rx['stoichiometry'].items():
            position = comm.columns.get_loc(column)
            comm.iloc[rows, position] = comm.iloc[rows, position].to_numpy(dtype=float) + coefficient * xi * water
        limited = int(np.count_nonzero(xi < r * dtSeconds * (1 - 1e-12)))
        extent = extent + xi
        centralDict['monodExtent'][key] = extent
        k = rx['logPos']
        lines.append([centralDict.get('tStep', 0), rx['label'], r[k], xi[k], extent[k]]
                     + [v[k] for v in s] + [np.nan] * (MAX_TERMS - len(s)) + [float(xi.sum()), limited])
    return lines


def _log(path, lines):
    path = Path(path)
    new = not path.exists()
    with open(path, 'a', encoding='utf-8') as f:
        if new:
            f.write('t\treaction\trate_per_s\textent_step\textent_total\tS1\tS2\textent_step_all_cells\t'
                    'cells_limited\n')
        for line in lines:
            f.write(f"{line[0]}\t{line[1]}\t" + '\t'.join(f"{v:.6e}" for v in line[2:-1]) + f"\t{line[-1]}\n")


def spct(centralDict):
    start = time.perf_counter()
    display.stepPrint("monod", end=" ", flush=True)
    dt = float(centralDict.get('dtStep', 0.0))
    calc = 0.0
    if dt > 0:
        ref = time.perf_counter()
        lines = apply(centralDict, timeUnits.toSeconds(dt, centralDict['timeUnit']))
        calc = time.perf_counter() - ref
        _log(centralDict['monodFile'], lines)
        if outputManager.wanted(centralDict, 'speciation'):
            outputManager.write(centralDict, centralDict['commMtrx'], 'speciation', 'monod')
    elapsed = time.perf_counter() - start
    centralDict.update({
        'monodCalcTime_WallClock': centralDict.get('monodCalcTime_WallClock', 0.0) + calc,
        'monodCalcTime_ProcessorTime': centralDict.get('monodCalcTime_ProcessorTime', 0.0) + calc,
        'monodInterfTime_WallClock': centralDict.get('monodInterfTime_WallClock', 0.0) + elapsed - calc,
        'monodTotalTime': centralDict.get('monodTotalTime', 0.0) + elapsed,
    })
    display.stepPrint(f"({elapsed * 1000:.2f} msec)")
    return centralDict
