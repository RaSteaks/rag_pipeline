#include "core.h"
#include <string.h>

/* Claims are internal records from knowledge.collect. Reuse field names across
 * the whole batch and return the original witnesses, including their citations. */
enum Field { PROPERTY, SCOPE, PROJECT, SUBJECT, VERIFIED, AUTHORITY, POLARITY, VALUE };

static PyObject *field(PyObject *row, PyObject *names, enum Field which) {
    PyObject *name = PyTuple_GET_ITEM(names, which);
    PyObject *value = PyDict_GetItemWithError(row, name);
    if (!value && !PyErr_Occurred()) PyErr_SetObject(PyExc_KeyError, name);
    return value;
}

static int distinct(PyObject **first, PyObject *value) {
    if (!value) return -1;
    int present = PyObject_IsTrue(value);
    if (present <= 0) return present;
    if (!*first) {
        *first = value;
        return 0;
    }
    return PyObject_RichCompareBool(*first, value, Py_NE);
}

/* Resolve polarities only within the winning tier. In particular, a negative
 * statement about a different value does not contradict a positive one. */
static const char *verdict(PyObject *selected, PyObject *names, int approved) {
    PyObject *asserted = NULL, *denied = NULL;
    int unknown = 0, conditional = 0;
    const char *status = NULL;
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(selected); ++i) {
        PyObject *row = PyList_GET_ITEM(selected, i);
        PyObject *polarity = field(row, names, POLARITY);
        if (!polarity) goto done;
        const char *kind = PyUnicode_AsUTF8(polarity);
        if (!kind) goto done;
        if (!strcmp(kind, "explicitly_unknown")) {
            unknown = 1;
        } else if (!strcmp(kind, "conditional")) {
            conditional = 1;
        } else {
            PyObject *value = field(row, names, VALUE);
            if (!value) goto done;
            if (!strcmp(kind, "negative")) {
                if (!denied) denied = PySet_New(NULL);
                if (!denied || PySet_Add(denied, value) < 0) goto done;
            } else if (!strcmp(kind, "asserted")) {
                if (asserted) {
                    int different = PyObject_RichCompareBool(asserted, value, Py_NE);
                    if (different < 0) goto done;
                    if (different) {
                        status = "conflicting";
                        goto done;
                    }
                }
                asserted = value;
            } else {
                PyErr_SetString(PyExc_ValueError, "unknown claim polarity");
                goto done;
            }
        }
    }
    int contradicted = asserted && denied ? PySet_Contains(denied, asserted) : 0;
    if (contradicted < 0) goto done;
    if (contradicted || (unknown && asserted)) status = "conflicting";
    else if (unknown) status = "explicitly_unknown";
    else if (!asserted) status = denied ? "contradicted" : "unverified";
    else status = approved && !conditional ? "supported" : "unverified";
done:
    Py_XDECREF(denied);
    return status;
}

PyObject *rag_resolve(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *entries, *name;
    if (!PyArg_ParseTuple(args, "O!U:resolve", &PyList_Type, &entries, &name)) return NULL;
    PyObject *names = Py_BuildValue("(ssssssss)", "property", "scope", "project", "subject",
                                    "verified", "authority", "polarity", "value");
    if (!names) return NULL;
    PyObject *usable = PyList_New(0), *approved = NULL, *result = NULL;
    if (!usable) goto done;
    PyObject *project = NULL, *subject = NULL;
    int mixed = 0, unverified = 0, outdated = 0, outside = 0;
    long best = -1;
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(entries); ++i) {
        PyObject *row = PyList_GET_ITEM(entries, i);
        if (!PyDict_Check(row)) {
            PyErr_SetString(PyExc_TypeError, "expected claim records");
            goto done;
        }
        PyObject *property = field(row, names, PROPERTY);
        if (!property) goto done;
        int matches = PyObject_RichCompareBool(property, name, Py_EQ);
        if (matches < 0) goto done;
        if (!matches) continue;
        PyObject *scope = field(row, names, SCOPE);
        if (!scope) goto done;
        const char *state = PyUnicode_AsUTF8(scope);
        if (!state) goto done;
        if (strcmp(state, "applicable")) {
            if (!strcmp(state, "unverified")) unverified = 1;
            else if (!strcmp(state, "outdated")) outdated = 1;
            else if (!strcmp(state, "out_of_scope")) outside = 1;
            continue;
        }
        if (PyList_Append(usable, row) < 0) goto done;
        /* Authority cannot override ambiguity about project or deliverable. */
        if (mixed) continue;
        int p = distinct(&project, field(row, names, PROJECT));
        if (p < 0) goto done;
        int s = distinct(&subject, field(row, names, SUBJECT));
        if (s < 0) goto done;
        if (p || s) {
            mixed = 1;
            continue;
        }
        PyObject *verified = field(row, names, VERIFIED);
        if (!verified) goto done;
        if (verified != Py_True) continue;
        PyObject *authority = field(row, names, AUTHORITY);
        if (!authority) goto done;
        long rank = PyLong_AsLong(authority);
        if (rank == -1 && PyErr_Occurred()) goto done;
        if (rank < best) continue;
        if (!approved || rank > best) {
            Py_XDECREF(approved);
            approved = PyList_New(0);
            if (!approved) goto done;
            best = rank;
        }
        if (PyList_Append(approved, row) < 0) goto done;
    }
    PyObject *selected = approved && !mixed ? approved : usable;
    const char *status;
    if (!PyList_GET_SIZE(usable)) {
        if (unverified) status = "unverified";
        else if (outdated) status = "outdated";
        else status = outside ? "out_of_scope" : "missing";
    } else if (mixed) status = "partial";
    else status = verdict(selected, names, approved != NULL);
    if (status) result = Py_BuildValue("(sO)", status, selected);
done:
    Py_XDECREF(approved);
    Py_XDECREF(usable);
    Py_DECREF(names);
    return result;
}

PyObject *rag_decision(PyObject *Py_UNUSED(self), PyObject *args) {
    const char *purpose, *route;
    int verified, missing, counter, incomplete;
    if (!PyArg_ParseTuple(args, "sspppp:decision", &purpose, &route, &verified, &missing,
                          &counter, &incomplete)) return NULL;
    int execute = !strcmp(purpose, "execute");
    int fill = verified && !missing && !counter && !incomplete &&
               (!strcmp(route, "facts") || !strcmp(route, "keyword") || !strcmp(route, "hybrid"));
    const char *next = "answer";
    if (!strcmp(route, "live")) next = "live_tool";
    else if (!strcmp(route, "skip")) next = "use_input";
    else if (missing || counter || (strcmp(purpose, "answer") && !fill)) next = "review";
    else if (execute) next = "verify_action";
    else if (!strcmp(purpose, "configure")) next = "prefill";
    /* A verified parameter is never permission to execute an action. */
    return Py_BuildValue("{s:O,s:O,s:s}", "can_prefill", fill ? Py_True : Py_False,
                         "requires_approval", execute ? Py_True : Py_False, "next", next);
}
