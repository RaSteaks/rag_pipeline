#include "core.h"
#include <string.h>

typedef struct {
    Py_ssize_t parent;
    float best;
    int fixed;
} Node;

typedef struct {
    Py_ssize_t child, parent;
} Edge;

/* PEP 3118 does not guarantee native alignment, even for a contiguous view. */
static float score(const char *data, Py_ssize_t index) {
    float value;
    memcpy(&value, data + index * sizeof(float), sizeof(float));
    return value;
}

static void grow(const char *data, Py_ssize_t n, Py_ssize_t width, double threshold,
                 Node *nodes, Edge *order) {
    for (Py_ssize_t i = 0; i < n; ++i) {
        nodes[i].best = -1.0f;
        for (Py_ssize_t j = n; j < width; ++j) {
            float value = score(data, i * width + j);
            if (value > nodes[i].best) {
                nodes[i].best = value;
                nodes[i].parent = j;
            }
        }
    }
    for (Py_ssize_t step = 0; step < n; ++step) {
        /* Strict improvement keeps content-order tie breaks. A disconnected
         * region starts at the first remaining document, even if it has no edge. */
        Py_ssize_t first = -1, child = -1;
        for (Py_ssize_t i = 0; i < n; ++i) {
            if (nodes[i].fixed) continue;
            if (first < 0) first = i;
            if (child < 0 || nodes[i].best > nodes[child].best) child = i;
        }
        if (nodes[child].best < threshold) {
            child = first;
            order[step].parent = -1;
        } else {
            order[step].parent = nodes[child].parent;
        }
        order[step].child = child;
        nodes[child].fixed = 1;
        for (Py_ssize_t j = 0; j < n; ++j) {
            if (nodes[j].fixed) continue;
            float value = score(data, child * width + j);
            if (value > nodes[j].best) {
                nodes[j].best = value;
                nodes[j].parent = child;
            }
        }
    }
}

PyObject *rag_attachments(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *matrix;
    double threshold;
    if (!PyArg_ParseTuple(args, "Od:attachments", &matrix, &threshold)) return NULL;
    Py_buffer view;
    if (PyObject_GetBuffer(matrix, &view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0) return NULL;
    PyObject *result = NULL;
    Node *nodes = NULL;
    Edge *order = NULL;
    if (view.ndim != 2 || strcmp(view.format, "f") || view.itemsize != sizeof(float) ||
        view.shape[0] < 0 || view.shape[1] < view.shape[0] ||
        (view.shape[0] && view.shape[1] > view.len / view.itemsize / view.shape[0]) ||
        !(threshold > 0 && threshold <= 1)) {
        PyErr_SetString(PyExc_ValueError, "expected a pending-by-total float32 similarity matrix");
        goto done;
    }
    Py_ssize_t n = view.shape[0];
    nodes = PyMem_Calloc(n, sizeof(Node));
    order = PyMem_Calloc(n, sizeof(Edge));
    if (!nodes || !order) {
        PyErr_NoMemory();
        goto done;
    }
    Py_BEGIN_ALLOW_THREADS
    grow(view.buf, n, view.shape[1], threshold, nodes, order);
    Py_END_ALLOW_THREADS
    result = PyList_New(n);
    if (!result) goto done;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *edge = Py_BuildValue("(nn)", order[i].child, order[i].parent);
        if (!edge) {
            Py_CLEAR(result);
            goto done;
        }
        PyList_SET_ITEM(result, i, edge);
    }
done:
    PyMem_Free(nodes);
    PyMem_Free(order);
    PyBuffer_Release(&view);
    return result;
}
