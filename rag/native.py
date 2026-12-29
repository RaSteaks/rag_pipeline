"""Choose the computation backend once, without compiling on service startup."""

import os
import warnings


def _load():
    mode = os.environ.get("RAG_NATIVE", "auto")
    if mode == "off":
        return None
    if mode not in ("auto", "required"):
        raise ValueError("RAG_NATIVE must be auto, required or off")
    try:
        import _rag_native_v1
    except ImportError as exc:
        if mode == "required":
            raise
        if not isinstance(exc, ModuleNotFoundError):
            warnings.warn(f"Cannot load the RAG C core, using Python: {exc}", RuntimeWarning)
        return None
    return _rag_native_v1


# Never retry a failed calculation on another backend. Errors in a loaded core
# must be observable, especially for evidence and authorization-sensitive work.
core = _load()
