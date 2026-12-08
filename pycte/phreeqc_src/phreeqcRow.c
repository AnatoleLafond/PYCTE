#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>

typedef int (*GetValue)(int id, int row, int col, void *var);

static PyObject *readRow(PyObject *self, PyObject *args)
{
    unsigned long long function, vars;
    int id, row, ncols, col, code = 0;
    Py_ssize_t stride;
    GetValue get;
    char *base;

    (void)self;
    if (!PyArg_ParseTuple(args, "KiiiKn", &function, &id, &row, &ncols, &vars, &stride))
        return NULL;
    if (!function || !vars || stride <= 0 || ncols < 0) {
        PyErr_SetString(PyExc_ValueError, "_phreeqcRow.read : null function or buffer, or negative size");
        return NULL;
    }
    get = (GetValue)(uintptr_t)function;
    base = (char *)(uintptr_t)vars;

    Py_BEGIN_ALLOW_THREADS
    for (col = 0; col < ncols; ++col) {
        code = get(id, row, col, base + (Py_ssize_t)col * stride);
        if (code != 0)
            break;
    }
    Py_END_ALLOW_THREADS
    return PyLong_FromLong(code);
}

typedef const char *(*GetWarning)(int id);
typedef int (*GetCount)(int id);

static PyObject *afterRun(PyObject *self, PyObject *args)
{
    unsigned long long warningFn, rowsFn, colsFn, valueFn, vars, dest, columns = 0;
    int id, expected, nrows, ncols = 0, col, code = 0, status = 1;
    Py_ssize_t stride, typeOffset, valueOffset, count = -1, i, n;
    const char *warning = NULL;
    const int *picked;
    PyObject *text;

    (void)self;
    if (!PyArg_ParseTuple(args, "KKKKiiKnnnK|Kn", &warningFn, &rowsFn, &colsFn, &valueFn, &id, &expected, &vars,
                          &stride, &typeOffset, &valueOffset, &dest, &columns, &count))
        return NULL;
    if (columns && count < 0) {
        PyErr_SetString(PyExc_ValueError, "_phreeqcRow.after : columns given without their count");
        return NULL;
    }
    if (!rowsFn || !colsFn || !valueFn) {
        PyErr_SetString(PyExc_ValueError, "_phreeqcRow.after : null function");
        return NULL;
    }
    if (warningFn)
        warning = ((GetWarning)(uintptr_t)warningFn)(id);
    if (warning && warning[0]) {
        text = PyBytes_FromString(warning);
        if (!text)
            return NULL;
    } else {
        text = Py_None;
        Py_INCREF(text);
    }
    nrows = ((GetCount)(uintptr_t)rowsFn)(id);
    if (nrows)
        ncols = ((GetCount)(uintptr_t)colsFn)(id);
    picked = (const int *)(uintptr_t)columns;
    n = picked ? count : ncols;
    if (nrows > 0 && expected >= 0 && ncols == expected && vars && dest && stride > 0 && typeOffset >= 0
            && valueOffset >= 0) {
        char *base = (char *)(uintptr_t)vars;
        char *out = (char *)(uintptr_t)dest;
        GetValue get = (GetValue)(uintptr_t)valueFn;
        int type, inside = 1;
        if (picked)
            for (i = 0; i < n; ++i)
                if (picked[i] < 0 || picked[i] >= ncols) {
                    inside = 0;
                    break;
                }
        if (inside) {

            Py_BEGIN_ALLOW_THREADS
            for (i = 0; i < n; ++i) {
                col = picked ? picked[i] : (int)i;
                code = get(id, nrows - 1, col, base + i * stride);
                if (code != 0)
                    break;
            }
            if (code != 0) {
                status = 3;
            } else {
                status = 0;
                for (i = 0; i < n; ++i) {
                    memcpy(&type, base + i * stride + typeOffset, sizeof(int));
                    if (type != 3) {
                        status = 2;
                        break;
                    }
                }
                if (status == 0)
                    for (i = 0; i < n; ++i)
                        memcpy(out + i * (Py_ssize_t)sizeof(double), base + i * stride + valueOffset, sizeof(double));
            }
            Py_END_ALLOW_THREADS
        }
    }
    return Py_BuildValue("(Niii)", text, nrows, ncols, status);
}

static int buffer(PyObject *obj, Py_buffer *view, int ndim, int writable, const char *what)
{
    int flags = PyBUF_STRIDES | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0);
    if (PyObject_GetBuffer(obj, view, flags) < 0)
        return -1;
    if (view->ndim != ndim || view->itemsize != 8 || !view->format || view->format[1] != '\0') {
        PyBuffer_Release(view);
        PyErr_Format(PyExc_TypeError, "_phreeqcRow.primary : %s has the wrong type or shape", what);
        return -1;
    }
    return 0;
}

static PyObject *primary(PyObject *self, PyObject *args)
{
    PyObject *valuesObj, *positionsObj, *coeffsObj, *outObj, *touched = NULL;
    Py_buffer values, positions, coeffs, out;
    Py_ssize_t nodes, nspecies, nprim, ncols, i, j, k;
    int bad = 0;
    char *flags;

    (void)self;
    if (!PyArg_ParseTuple(args, "OOOO", &valuesObj, &positionsObj, &coeffsObj, &outObj))
        return NULL;
    if (buffer(valuesObj, &values, 2, 0, "values") < 0)
        return NULL;
    if (buffer(positionsObj, &positions, 1, 0, "positions") < 0) {
        PyBuffer_Release(&values);
        return NULL;
    }
    if (buffer(coeffsObj, &coeffs, 2, 0, "coeffs") < 0) {
        PyBuffer_Release(&values);
        PyBuffer_Release(&positions);
        return NULL;
    }
    if (buffer(outObj, &out, 2, 1, "out") < 0) {
        PyBuffer_Release(&values);
        PyBuffer_Release(&positions);
        PyBuffer_Release(&coeffs);
        return NULL;
    }
    nodes = values.shape[0];
    ncols = values.shape[1];
    nspecies = coeffs.shape[0];
    nprim = coeffs.shape[1];
    if (values.format[0] != 'd' || coeffs.format[0] != 'd' || out.format[0] != 'd'
            || strchr("qlnQLN", positions.format[0]) == NULL || positions.shape[0] != nspecies
            || out.shape[0] != nprim || out.shape[1] != nodes || out.strides[1] != 8
            || out.strides[0] != nodes * 8)
        bad = 1;
    for (j = 0; j < nspecies && !bad; ++j) {
        int64_t p;
        memcpy(&p, (const char *)positions.buf + j * positions.strides[0], sizeof p);
        if (p < 0 || p >= ncols)
            bad = 1;
    }
    if (bad) {
        PyErr_SetString(PyExc_ValueError, "_phreeqcRow.primary : arrays of inconsistent types or shapes");
        goto done;
    }
    touched = PyBytes_FromStringAndSize(NULL, nprim);
    if (!touched)
        goto done;
    flags = PyBytes_AS_STRING(touched);
    Py_BEGIN_ALLOW_THREADS
    for (k = 0; k < nprim; ++k) {
        double *sum = (double *)((char *)out.buf + k * out.strides[0]);
        flags[k] = 0;
        for (j = 0; j < nspecies; ++j) {
            double c;
            int64_t p;
            const char *column;
            memcpy(&c, (const char *)coeffs.buf + j * coeffs.strides[0] + k * coeffs.strides[1], sizeof c);
            if (!(c != 0.0))
                continue;
            flags[k] = 1;
            memcpy(&p, (const char *)positions.buf + j * positions.strides[0], sizeof p);
            column = (const char *)values.buf + p * values.strides[1];
            for (i = 0; i < nodes; ++i) {
                double v;
                volatile double product;
                memcpy(&v, column + i * values.strides[0], sizeof v);
                product = c * v;
                sum[i] = sum[i] + product;
            }
        }
    }
    Py_END_ALLOW_THREADS
done:
    PyBuffer_Release(&values);
    PyBuffer_Release(&positions);
    PyBuffer_Release(&coeffs);
    PyBuffer_Release(&out);
    return touched;
}

static PyMethodDef methods[] = {
    {"read", readRow, METH_VARARGS,
     "read(function, id, row, ncols, vars, stride) -> 0, or the first non-zero code of GetSelectedOutputValue"},
    {"primary", primary, METH_VARARGS,
     "primary(values, positions, coeffs, out) -> touched: the sums of phreeqc.primaryColumns, the same operations"},
    {"after", afterRun, METH_VARARGS,
     "after(warning, rows, cols, function, id, expected, vars, stride, typeOffset, valueOffset, dest[, columns, count])"
     " -> (warning text or None, nrows, ncols, status): what follows the run of a node, in one call"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_phreeqcRow",
    "One row of the IPhreeqc selected output in a single call (pycte.Source.phreeqc.selectedOutputRow).",
    -1, methods
};

PyMODINIT_FUNC PyInit__phreeqcRow(void)
{
    PyObject *m = PyModule_Create(&module);
    if (m && PyModule_AddIntConstant(m, "VERSION", 2) < 0) {
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
