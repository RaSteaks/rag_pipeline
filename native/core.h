#ifndef RAG_CORE_H
#define RAG_CORE_H

#define PY_SSIZE_T_CLEAN
#include <Python.h>

PyObject *rag_identifiers(PyObject *, PyObject *);
PyObject *rag_terms(PyObject *, PyObject *);
PyObject *rag_units(PyObject *, PyObject *);
PyObject *rag_cut(PyObject *, PyObject *);
PyObject *rag_fuse(PyObject *, PyObject *);
PyObject *rag_select(PyObject *, PyObject *);
PyObject *rag_resolve(PyObject *, PyObject *);
PyObject *rag_decision(PyObject *, PyObject *);
PyObject *rag_attachments(PyObject *, PyObject *);

#endif
