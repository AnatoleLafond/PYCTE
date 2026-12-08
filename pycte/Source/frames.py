"""Small helpers on the DataFrames exchanged at each step (commMtrx and the frames built from it)."""
import numpy as np
import pandas as pd

try:
    from pandas._libs.lib import maybe_indices_to_slice as _indicesToSlice
except ImportError:
    _indicesToSlice = None


_PANDAS3 = (int(pd.__version__.split('.')[0]) >= 3 and _indicesToSlice is not None
            and callable(getattr(pd.DataFrame, '_slice', None)))

_indexers = {}
_columnIndexes = {}


def columnIndex(names):
    names = labels(names)
    if not all(type(name) is str for name in names):
        return pd.Index(names, tupleize_cols=False)
    key = tuple(names)
    found = _columnIndexes.get(key)
    if found is None:
        if len(_columnIndexes) >= 256:
            _columnIndexes.clear()
        found = _columnIndexes[key] = pd.Index(names, tupleize_cols=False)
    return found


def takeArray(df, names):
    blocks = getattr(getattr(df, '_mgr', None), 'blocks', None)
    if (blocks is None or len(blocks) != 1 or blocks[0].dtype != np.float64 or blocks[0].values.ndim != 2
            or not df.columns.is_unique or len(set(names)) != len(names)):
        return None
    positions = indexer(df.columns, names)
    if not np.all(positions >= 0):
        return None
    values = df.to_numpy()
    if blocks[0].values.flags.f_contiguous:
        return np.take(values, positions, axis=1)
    return values.T[positions].T


def columnsOf(df, names):
    names = list(names)
    columns = df.columns
    if _PANDAS3:
        if names and columns.name is None and all(type(name) is str for name in names):
            found = _columnsOf3(df, names)
            if found is not None:
                return found
        return df[names]
    if names and columns.dtype == object and columns.name is None and all(type(name) is str for name in names):
        taken = takeArray(df, names)
        if taken is not None:
            return pd.DataFrame(taken, index=df.index, columns=columnIndex(names))
    return df[names]


def _columnsOf3(df, names):
    columns = df.columns
    blocks = getattr(getattr(df, '_mgr', None), 'blocks', None)
    if (type(columns) is not pd.Index or df.attrs or not df.flags.allows_duplicate_labels or blocks is None
            or len(blocks) != 1 or blocks[0].dtype != np.float64 or blocks[0].values.ndim != 2
            or not columns.is_unique or len(set(names)) != len(names)):
        return None
    locs = blocks[0].mgr_locs
    if not (locs.is_slice_like and locs.indexer == slice(0, len(columns), 1)):
        return None
    index = columnIndex(names)
    if index.dtype != columns.dtype:
        return None
    positions = indexer(columns, names)
    if not np.all(positions >= 0):
        return None
    taker = positions.astype(np.intp, copy=False)
    found = _indicesToSlice(taker, max(len(taker), int(taker.max()) + 1))
    if isinstance(found, slice):
        result = df._slice(found, axis=1)
        result.columns = index
        return result
    block = _takeRows(blocks[0].values, taker)
    return pd.DataFrame(block.T, index=df.index, columns=index, copy=False)


def _takeRows(values, taker):
    arr, axis = values, 0
    flip = arr.flags.f_contiguous
    if flip:
        arr, axis = arr.T, 1
    shape = list(arr.shape)
    shape[axis] = len(taker)
    out = np.empty(shape, dtype=arr.dtype, order='F' if arr.flags.f_contiguous and axis == 1 else 'C')
    np.take(arr, taker, axis=axis, out=out, mode='clip')
    return out.T if flip else out


def labels(values):
    return values.tolist() if isinstance(values, pd.Index) else list(values)


def allFloat64(df):
    blocks = getattr(getattr(df, '_mgr', None), 'blocks', None)
    if blocks is None:
        return all(dt == np.float64 for dt in df.dtypes)
    return all(block.dtype == np.float64 for block in blocks if len(block.mgr_locs))


def indexer(columns, names):
    names = labels(names)
    key = (id(columns), tuple(names))
    found = _indexers.get(key)
    if found is not None and found[0] is columns:
        return found[1]
    positions = columns.get_indexer(names)
    positions.flags.writeable = False
    if len(_indexers) >= 256:
        _indexers.clear()
    _indexers[key] = (columns, positions)
    return positions


_constants = {}


def constant(name, sources, build, cache=None, size=256):
    store = _constants if cache is None else cache
    key = (name, *map(id, sources))
    found = store.get(key)
    if found is not None:
        return found[1]
    value = build()
    if len(store) >= size:
        store.clear()
    store[key] = (tuple(sources), value)
    return value
