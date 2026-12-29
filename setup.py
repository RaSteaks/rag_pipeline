"""Build the optional CPython core as part of the normal service install."""

import os
import sys

from setuptools import Extension, setup

# The service starts from a checkout, which shadows the installed rag package.
# A top-level, versioned module works from both locations and across rollbacks.
mode = os.environ.get("RAG_NATIVE", "auto")
extensions = []
if mode == "required" or (mode != "off" and sys.implementation.name == "cpython"):
    extensions.append(
        Extension(
            "_rag_native_v1",
            sources=[
                "native/module.c",
                "native/text.c",
                "native/ranking.c",
                "native/evidence.c",
                "native/graph.c",
            ],
            depends=["native/core.h"],
            optional=mode != "required",
        )
    )
setup(ext_modules=extensions)
