#include "core.h"

static PyMethodDef methods[] = {
    {"identifiers", rag_identifiers, METH_O, "Find complete model and version identifiers."},
    {"terms", rag_terms, METH_O, "Ordered words and extra FTS identifiers."},
    {"units", rag_units, METH_VARARGS, "Distinct words and adjacent Han pairs."},
    {"cut", rag_cut, METH_VARARGS, "Preferred Unicode boundary within a fitting slice."},
    {"fuse", rag_fuse, METH_VARARGS, "Weighted reciprocal ranks with stable exact-hit priority."},
    {"select", rag_select, METH_VARARGS, "Greedy diversity and facet coverage under document caps."},
    {"resolve", rag_resolve, METH_VARARGS, "Resolve applicable facts at the highest approved authority."},
    {"decision", rag_decision, METH_VARARGS, "Choose the next step and enforce prefill constraints."},
    {"attachments", rag_attachments, METH_VARARGS, "Grow a maximum-similarity tree from fixed nodes."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_rag_native_v1", "RAG computation core.", 0, methods,
    NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit__rag_native_v1(void) {
    return PyModule_Create(&module);
}
