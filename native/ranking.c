#include "core.h"
#include <math.h>
#include <stdlib.h>

typedef struct {
    PyObject *key;  /* owned by the local index until results are built */
    Py_ssize_t first, matches;
    double weight, score, coverage;
    int phrase, semantic;
} Hit;

static int compare_hits(const void *left, const void *right) {
    const Hit *a = left, *b = right;
    if (a->matches != b->matches) return a->matches > b->matches ? -1 : 1;
    if (a->score != b->score) return a->score > b->score ? -1 : 1;
    /* Channel encounter order, never SQLite row order or the chunk ID. */
    return (a->first > b->first) - (a->first < b->first);
}

PyObject *rag_fuse(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *votes, *features;
    double k;
    int short_query;
    if (!PyArg_ParseTuple(args, "O!O!dp:fuse", &PyList_Type, &votes, &PyDict_Type, &features,
                          &k, &short_query)) return NULL;
    if (k < 1 || !isfinite(k)) {
        PyErr_SetString(PyExc_ValueError, "invalid reciprocal rank constant");
        return NULL;
    }
    Py_ssize_t capacity = PyDict_Size(features), count = 0;
    Hit *hits = PyMem_Calloc(capacity, sizeof(Hit));
    if (!hits) return PyErr_NoMemory();
    PyObject *index = PyDict_New(), *ranked = NULL, *result = NULL, *ids = NULL;
    if (!index) goto done;
    int has_phrase = 0;
    for (Py_ssize_t c = 0; c < PyList_GET_SIZE(votes); ++c) {
        double weight;
        PyObject *channel = PyList_GET_ITEM(votes, c), *keys;
        if (!PyArg_ParseTuple(channel, "dO:channel", &weight, &keys)) goto done;
        ids = PySequence_Tuple(keys);
        if (!ids) goto done;
        for (Py_ssize_t r = 0; r < PyTuple_GET_SIZE(ids); ++r) {
            PyObject *key = PyTuple_GET_ITEM(ids, r);
            PyObject *pos = PyDict_GetItemWithError(index, key);
            Hit *hit;
            if (pos) {
                hit = &hits[PyLong_AsSsize_t(pos)];
            } else {
                if (PyErr_Occurred()) goto done;
                PyObject *row = PyDict_GetItemWithError(features, key);
                if (!row) {
                    if (PyErr_Occurred()) goto done;
                    /* Excluded/stale IDs leave a gap in the channel rank. */
                    continue;
                }
                if (count == capacity) {
                    PyErr_SetString(PyExc_ValueError, "candidate mapping changed during fusion");
                    goto done;
                }
                hit = &hits[count];
                if (!PyArg_ParseTuple(row, "dndpp:features", &hit->weight, &hit->matches,
                                      &hit->coverage, &hit->phrase, &hit->semantic)) goto done;
                hit->key = key;
                hit->first = count;
                has_phrase |= hit->phrase;
                pos = PyLong_FromSsize_t(count++);
                if (!pos) goto done;
                int rc = PyDict_SetItem(index, key, pos);
                Py_DECREF(pos);
                if (rc < 0) goto done;
            }
            hit->score += weight * hit->weight / (k + (double)(r + 1));
        }
        Py_CLEAR(ids);
    }
    /* Reuse the private position map for the scores, including filtered hits. */
    for (Py_ssize_t i = 0; i < count; ++i) {
        Hit *h = &hits[i];
        h->score *= 1.0 + 0.4 * h->coverage + 0.6 * h->phrase;
        if (!isfinite(h->score)) {
            PyErr_SetString(PyExc_ValueError, "non-finite fusion score");
            goto done;
        }
        PyObject *score = PyFloat_FromDouble(h->score);
        if (!score) goto done;
        int rc = PyDict_SetItem(index, h->key, score);
        Py_DECREF(score);
        if (rc < 0) goto done;
    }
    Py_BEGIN_ALLOW_THREADS
    qsort(hits, count, sizeof(Hit), compare_hits);
    Py_END_ALLOW_THREADS
    ranked = PyList_New(0);
    if (!ranked) goto done;
    for (Py_ssize_t i = 0; i < count; ++i) {
        Hit *h = &hits[i];
        if (short_query && has_phrase && !h->semantic && !h->matches &&
            h->coverage < 0.5 && !h->phrase) continue;
        if (PyList_Append(ranked, h->key) < 0) goto done;
    }
    result = PyTuple_Pack(2, ranked, index);
done:
    Py_XDECREF(ids);
    Py_XDECREF(index);
    Py_XDECREF(ranked);
    PyMem_Free(hits);
    return result;
}

typedef struct {
    Py_ssize_t doc, matches, facets, checked;
    PyObject *body, *units;
    double relevance, similarity;
    int selected;
} Candidate;

static int ensure_units(Candidate *item, PyObject *tokenize) {
    if (item->units) return 0;
    item->units = PyObject_CallOneArg(tokenize, item->body);
    if (!item->units) return -1;
    if (!PyAnySet_CheckExact(item->units)) {
        PyErr_SetString(PyExc_TypeError, "tokenizer must return a set");
        return -1;
    }
    return 0;
}

static int update_similarity(Candidate *item, Candidate *other, PyObject *tokenize) {
    if (ensure_units(item, tokenize) || ensure_units(other, tokenize)) return -1;
    PyObject *common = PyNumber_And(item->units, other->units);
    if (!common) return -1;
    Py_ssize_t overlap = PySet_GET_SIZE(common);
    Py_DECREF(common);
    if (overlap) {
        double total = (double)PySet_GET_SIZE(item->units) + PySet_GET_SIZE(other->units) - overlap;
        double similarity = overlap / total;
        if (similarity > item->similarity) item->similarity = similarity;
    }
    return 0;
}

static int better(const Candidate *item, const Candidate *best, Py_ssize_t covered, double diversity) {
    if (!best) return 1;
    if (item->matches != best->matches) return item->matches > best->matches;
    int adds = (item->facets & ~covered) != 0;
    int best_adds = (best->facets & ~covered) != 0;
    if (adds != best_adds) return adds;
    return item->relevance - diversity * item->similarity >
           best->relevance - diversity * best->similarity;
}

PyObject *rag_select(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *rows, *tokenize;
    Py_ssize_t limit, cap, window;
    double diversity;
    if (!PyArg_ParseTuple(args, "O!nnndO:select", &PyTuple_Type, &rows, &limit, &cap,
                          &window, &diversity, &tokenize)) return NULL;
    Py_ssize_t size = PyTuple_GET_SIZE(rows);
    if (limit < 0 || cap <= 0 || window < 0 || window > size ||
        !isfinite(diversity) || diversity < 0 || diversity > 1) {
        PyErr_SetString(PyExc_ValueError, "invalid selection parameters");
        return NULL;
    }
    if (limit > size) limit = size;
    Candidate *items = PyMem_Calloc(size, sizeof(Candidate));
    Py_ssize_t *counts = PyMem_Calloc(size, sizeof(Py_ssize_t));
    Py_ssize_t *order = PyMem_Calloc(limit, sizeof(Py_ssize_t));
    PyObject *result = NULL;
    if (!items || !counts || !order) {
        PyErr_NoMemory();
        goto done;
    }
    for (Py_ssize_t i = 0; i < size; ++i) {
        Candidate *item = &items[i];
        if (!PyArg_ParseTuple(PyTuple_GET_ITEM(rows, i), "nnnU:candidate", &item->doc,
                              &item->matches, &item->facets, &item->body)) goto done;
        if (item->doc < 0 || item->doc >= size || item->matches < 0 || item->facets < 0) {
            PyErr_SetString(PyExc_ValueError, "invalid selection candidate");
            goto done;
        }
        item->relevance = 1.0 / (1.0 + i * 0.15);
    }
    Py_ssize_t used = 0, covered = 0;
    while (used < limit && used < window) {
        Candidate *best = NULL;
        for (Py_ssize_t i = 0; i < window; ++i) {
            Candidate *item = &items[i];
            if (item->selected || counts[item->doc] >= cap) continue;
            /* Maximum similarity can only increase. The old priority is an
             * upper bound, so a losing candidate needs no tokenization or
             * intersections. Recheck skipped comparisons if it competes later. */
            while (better(item, best, covered, diversity)) {
                if (item->checked == used) {
                    best = item;
                    break;
                }
                Candidate *other = &items[order[item->checked++]];
                if (update_similarity(item, other, tokenize) < 0) goto done;
            }
        }
        if (!best) break;
        best->selected = 1;
        counts[best->doc]++;
        covered |= best->facets;
        order[used++] = best - items;
    }
    for (Py_ssize_t i = window; i < size && used < limit; ++i) {
        if (counts[items[i].doc] >= cap) continue;
        counts[items[i].doc]++;
        order[used++] = i;
    }
    result = PyList_New(used);
    if (!result) goto done;
    for (Py_ssize_t i = 0; i < used; ++i) {
        PyObject *pos = PyLong_FromSsize_t(order[i]);
        if (!pos) {
            Py_CLEAR(result);
            goto done;
        }
        PyList_SET_ITEM(result, i, pos);
    }
done:
    if (items) {
        for (Py_ssize_t i = 0; i < size; ++i) Py_XDECREF(items[i].units);
    }
    PyMem_Free(items);
    PyMem_Free(counts);
    PyMem_Free(order);
    return result;
}
