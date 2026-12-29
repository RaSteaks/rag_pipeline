#include "core.h"

/* Offsets throughout the service count Python characters, including astral
 * characters. Read the immutable PEP 393 storage without a UTF-8 round trip. */
typedef struct {
    const void *data;
    Py_ssize_t size;
    int kind;
} Text;

static int read_text(PyObject *value, Text *text) {
    if (!PyUnicode_Check(value)) {
        PyErr_SetString(PyExc_TypeError, "expected a Unicode string");
        return -1;
    }
#if PY_VERSION_HEX < 0x030C0000
    if (PyUnicode_READY(value) < 0) return -1;
#endif
    text->data = PyUnicode_DATA(value);
    text->size = PyUnicode_GET_LENGTH(value);
    text->kind = PyUnicode_KIND(value);
    return 0;
}

static Py_UCS4 at(Text text, Py_ssize_t i) {
    return PyUnicode_READ(text.kind, text.data, i);
}

static int han(Py_UCS4 c) {
    return c >= 0x3400 && c <= 0x9fff;
}

static int ascii_word(Py_UCS4 c) {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
}

/* Same boundaries as queries.IDENTIFIER on NFKC case-folded input. A trailing
 * underscore invalidates the entire run. Before "->" a complete identifier can
 * still end even if the following component eventually fails its right boundary. */
static PyObject *identifiers(PyObject *value, Text text) {
    PyObject *result = PySet_New(NULL);
    if (!result) return NULL;
    for (Py_ssize_t i = 0; i < text.size;) {
        Py_UCS4 c = at(text, i);
        if (!ascii_word(c)) {
            ++i;
            continue;
        }
        Py_ssize_t start = i;
        int digit = 0;
        while (i < text.size && ascii_word(at(text, i))) {
            if (at(text, i) <= '9') digit = 1;
            ++i;
        }
        if (start && (at(text, start - 1) == '_' || at(text, start - 1) == '.')) continue;
        int valid = c >= 'a' && digit;
        Py_ssize_t end = start;
        while (i < text.size) {
            Py_UCS4 sep = at(text, i);
            if (sep != '.' && sep != '_' && sep != '-') break;
            int arrow = sep == '-' && i + 1 < text.size && at(text, i + 1) == '>';
            if (arrow && valid) end = i;
            Py_ssize_t next = i + 1 + arrow;
            if (next == text.size || !ascii_word(at(text, next))) break;
            i = next;
            while (i < text.size && ascii_word(at(text, i))) ++i;
            valid = 1;
        }
        if (valid && (i == text.size || at(text, i) != '_')) end = i;
        if (end > start) {
            PyObject *item = PyUnicode_Substring(value, start, end);
            if (!item || PySet_Add(result, item) < 0) {
                Py_XDECREF(item);
                Py_DECREF(result);
                return NULL;
            }
            Py_DECREF(item);
            i = end;
        }
    }
    return result;
}

PyObject *rag_identifiers(PyObject *Py_UNUSED(self), PyObject *value) {
    Text text;
    if (read_text(value, &text) < 0) return NULL;
    return identifiers(value, text);
}

/* Word tokens use Python's Unicode alphanumeric classification. Han characters
 * are separate FTS tokens, but only adjacent pairs count as evidence units. */
static Py_ssize_t word_end(Text text, Py_ssize_t i) {
    while (i < text.size && !han(at(text, i)) && Py_UNICODE_ISALNUM(at(text, i))) ++i;
    return i;
}

PyObject *rag_terms(PyObject *Py_UNUSED(self), PyObject *value) {
    Text text;
    if (read_text(value, &text) < 0) return NULL;
    PyObject *extra = identifiers(value, text);
    if (!extra) return NULL;
    PyObject *words = PyList_New(0);
    if (!words) goto error;
    for (Py_ssize_t i = 0; i < text.size;) {
        Py_ssize_t start = i;
        Py_UCS4 c = at(text, i++);
        if (!han(c)) {
            if (!Py_UNICODE_ISALNUM(c)) continue;
            i = word_end(text, i);
        }
        PyObject *word = PyUnicode_Substring(value, start, i);
        if (!word) goto error;
        int failed = PyList_Append(words, word) < 0 ||
                     (!han(c) && PySet_GET_SIZE(extra) && PySet_Discard(extra, word) < 0);
        Py_DECREF(word);
        if (failed) goto error;
    }
    if (PySet_GET_SIZE(extra)) {
        PyObject *sorted = PySequence_List(extra);
        if (!sorted) goto error;
        Py_ssize_t n = PyList_GET_SIZE(words);
        int failed = PyList_Sort(sorted) < 0 || PyList_SetSlice(words, n, n, sorted) < 0;
        Py_DECREF(sorted);
        if (failed) goto error;
    }
    Py_DECREF(extra);
    return words;
error:
    Py_DECREF(extra);
    Py_XDECREF(words);
    return NULL;
}

PyObject *rag_units(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *value, *common, *wanted = NULL;
    Text text;
    if (!PyArg_ParseTuple(args, "OO|O:units", &value, &common, &wanted) ||
        read_text(value, &text) < 0) return NULL;
    if (!PyAnySet_Check(common) || (wanted && !PyAnySet_Check(wanted))) {
        PyErr_SetString(PyExc_TypeError, "common and wanted must be sets");
        return NULL;
    }
    PyObject *result = PySet_New(NULL);
    if (!result) return NULL;
    for (Py_ssize_t i = 0; i < text.size;) {
        if (wanted && PySet_GET_SIZE(result) == PySet_GET_SIZE(wanted)) break;
        Py_UCS4 c = at(text, i++);
        Py_ssize_t start = i - 1;
        if (han(c)) {
            if (!start || !han(at(text, start - 1))) continue;
            --start;
        } else {
            if (!Py_UNICODE_ISALNUM(c)) continue;
            i = word_end(text, i);
        }
        PyObject *word = PyUnicode_Substring(value, start, i);
        if (!word) goto error;
        /* The optional filter bounds storage by the query, even for a large
         * candidate. Stop as soon as all the requested concepts are covered. */
        int keep = wanted ? PySet_Contains(wanted, word) : 1;
        int status = keep > 0 ? PySet_Contains(common, word) : keep;
        if (keep > 0 && status == 0) status = PySet_Add(result, word);
        Py_DECREF(word);
        if (status < 0) goto error;
    }
    return result;
error:
    Py_DECREF(result);
    return NULL;
}

PyObject *rag_cut(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *value;
    Py_ssize_t pos, width;
    int table, linewise;
    Text text;
    if (!PyArg_ParseTuple(args, "Onnpp:cut", &value, &pos, &width, &table, &linewise) ||
        read_text(value, &text) < 0) return NULL;
    if (pos < 0 || width < 0 || pos > text.size || width > text.size - pos) {
        PyErr_SetString(PyExc_ValueError, "slice outside text");
        return NULL;
    }
    /* Walk backwards to avoid allocating every possible cut. Even a preferred
     * boundary must be retokenized by the caller: token counts are not additive. */
    Py_ssize_t space = 0;
    for (Py_ssize_t n = width; n > 0 && (table || n >= width / 3); --n) {
        Py_ssize_t i = pos + n - 1;
        Py_UCS4 c = at(text, i);
        if (c == '\n') return PyLong_FromSsize_t(n);
        if (!space && n >= width / 2 && Py_UNICODE_ISSPACE(c)) space = n;
        if (table || linewise) continue;
        if (c == 0x3002 || c == 0xff01 || c == 0xff1f || c == '!' || c == '?' ||
            (n >= 2 && at(text, i - 1) == '.' && Py_UNICODE_ISSPACE(c)) ||
            (c == '>' && n >= 4 && at(text, i - 3) == '<' && at(text, i - 2) == 'b' &&
             at(text, i - 1) == 'r')) return PyLong_FromSsize_t(n);
    }
    return PyLong_FromSsize_t(space);
}
