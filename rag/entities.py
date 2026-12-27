"""Extract explicitly stated relationships, retaining the source chunk for each edge."""

import re
from itertools import pairwise

from .queries import DEFAULT_ALIASES, IDENTIFIER, normalize

PREDICATE = re.compile(
    r"不支持|支持|采用|配备|包含|依赖|属于|兼容|适用于|使用|基于|"
    r"\b(?:does not support|supports?|uses?|includes?|requires?|depends on|compatible with)\b",
    re.IGNORECASE,
)
ACRONYM = re.compile(r"(?<![A-Za-z0-9_])[A-Z]{2,16}(?![A-Za-z0-9_])")
BREAK = re.compile(r"[。！？；;!?\n]|\.\s")


def vocabulary(aliases):
    names = {
        normalize(term)
        for name, group in (DEFAULT_ALIASES | aliases).items()
        for term in (name, *group)
    }
    return re.compile(
        r"(?<![a-z0-9_])(?:"
        + "|".join(map(re.escape, sorted(names, key=len, reverse=True)))
        + r")(?![a-z0-9_])"
    )


def extract(text, chunk_id, dictionary):
    entities = {}
    links = []
    for sentence in BREAK.split(text):
        line = normalize(sentence)
        spans = [
            (m.start(), m.end(), m[0])
            for pattern in (IDENTIFIER, dictionary)
            for m in pattern.finditer(line)
        ]
        spans.extend((m.start(), m.end(), m[0].lower()) for m in ACRONYM.finditer(sentence))
        ordered = []
        for start, end, entity in sorted(spans, key=lambda s: (s[0], -s[1])):
            if ordered and start < ordered[-1][1]:
                continue
            if entity.endswith((".md", ".pdf", ".txt", ".png", ".jpg")):
                continue
            ordered.append((start, end, entity))
            entities[entity] = None
            if len(ordered) == 32:
                break
        if len(ordered) >= 2:
            for left, right in pairwise(ordered):
                between = line[left[1] : right[0]].strip()
                # Only bridge a direct statement. Proximity alone is not a relationship.
                if left[2] != right[2] and PREDICATE.fullmatch(between):
                    links.append(
                        {
                            "subject": left[2],
                            "predicate": between,
                            "object": right[2],
                            "chunk_id": chunk_id,
                        }
                    )
        if len(entities) >= 32 or len(links) >= 16:
            break
    return list(entities)[:32], links[:16]
