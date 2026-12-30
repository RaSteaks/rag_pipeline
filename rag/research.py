"""Bounded follow-up retrieval, extractive compression and citation-based coverage."""

import os
import re
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path
from typing import NamedTuple

from . import facts, knowledge
from .config import Problem
from .queries import normalize, normalized_units, units
from .retrieval import retrieve

COUNTER = re.compile(
    r"例外|不支持|禁止|不得|取消|不适用|除外|废止|失效|except|unsupported|deprecated", re.IGNORECASE
)


@lru_cache(maxsize=1)
def tokenizer(path):
    # Only the host can select a tokenizer. Never load model code or download files.
    from tokenizers import Tokenizer

    try:
        model = Tokenizer.from_file(path)
        # tokenizers 1.x separates the configurable model from its compiled encoder.
        if hasattr(model, "compile"):
            model.truncation = model.padding = None
            return model.compile()
        model.no_truncation()
        model.no_padding()
        return model
    except Exception as exc:
        raise Problem("无法读取本地分词器，请检查 RAG_TOKENIZER_PATH。", 503) from exc


def window(body, budget):
    if body.window_tokens is None:
        return budget, None, None
    room = body.window_tokens - body.reserved_tokens
    if room < 1:
        raise Problem("上下文窗口没有剩余空间，请减少预留。")
    path = os.getenv("RAG_TOKENIZER_PATH")
    if path:
        return budget, room, tokenizer(path)
    return min(room, budget), room, None


def compact(plan, rows):
    """Select whole sentences. Retain exceptions and qualifiers near a match."""
    result = []
    for row in rows:
        text = row["body"]
        if len(text) < 240 or "|" in text or "```" in text:
            result.append(row)
            continue
        sentences = re.split(r"(?<=[。！？!?])|(?<=\. )|(?<=\n)", text)
        scores = [len(plan.concepts & units(sentence)) for sentence in sentences]
        if not any(scores):
            result.append(row)
            continue
        best = scores.index(max(scores))
        selected = {best - 1, best, best + 1}
        selected.update(i for i, part in enumerate(sentences) if COUNTER.search(part))
        shortened = "".join(
            part if i in selected else " … " if i - 1 in selected else ""
            for i, part in enumerate(sentences)
        )
        if len(shortened) < len(text):
            result.append(row | {"body": shortened, "condensed": True})
        else:
            result.append(row)
    return result


def expand(service, body, scope, hits):
    questions = list(dict.fromkeys(body.questions or hits.plan.parts or [body.query]))
    if not body.questions and body.context_mode != "research" and not body.check_counterexamples:
        return [], []
    if scope.strategy in ("live", "skip", "media", "memory", "global"):
        return [], []
    tasks = [(q, False) for q in questions]
    if body.check_counterexamples or body.context_mode == "research":
        tasks.append((body.query[:950] + " 例外 不支持 禁止 不得 废止", True))
    matrix = []
    channels = []
    required = hits.plan.requirement().names
    for question, counter in tasks:
        if scope.call and scope.call.level >= 2:
            matrix.append({"question": question, "counter": counter, "keys": [], "skipped": True})
            continue
        batch = (
            hits if question == body.query else retrieve(service, question, min(4, body.top_k), scope)
        )
        if batch.version != hits.version:
            raise Problem("补查期间索引已切换，请重试。", 409)
        keys = []
        for row in batch.rows:
            if counter:
                # A shared verb like "支持" does not make another product's
                # restrictions counterevidence for this one.
                if not COUNTER.search(row["body"]):
                    continue
                if required:
                    relevant = required <= row["matches"]
                    if hits.plan.intent == "compare":
                        relevant = not required.isdisjoint(row["matches"])
                else:
                    relevant = bool(hits.plan.concepts & units(row["text"]))
                if relevant:
                    keys.append(row["chunk_id"])
                continue
            if batch.plan.literals and not row["matches"] & batch.plan.literals:
                continue
            if row["coverage"] >= 0.2 or row["matches"] or row["full_phrase"]:
                keys.append(row["chunk_id"])
        matrix.append(
            {
                "question": question,
                "counter": counter,
                "keys": keys,
                "skipped": False,
                "plan": batch.plan,
            }
        )
        channels.append(keys)
    # Round-robin so one topic cannot consume the entire byte budget.
    return list(dict.fromkeys(k for group in zip_longest(*channels) for k in group if k)), matrix


class Passage(NamedTuple):
    item: dict
    text: str
    terms: set[str]


def passages(evidence):
    """Only current, returned sources can satisfy a question, even in an audit packet."""
    for item in evidence:
        if item["source"]["effective"] not in knowledge.CURRENT:
            continue
        titles = (
            item["doc_title"],
            Path(item["file_name"]).stem,
            (item["book"] or {}).get("title"),
            " / ".join(item["path"]),
            item["content"],
        )
        text = normalize("\n".join(filter(None, titles)))
        yield Passage(item, text, normalized_units(text))


def coverage(matrix, excerpts):
    result = []
    for query in matrix:
        cites = []
        keys = set(query["keys"])
        requirement = query["plan"].requirement() if keys and not query["counter"] else None
        for item, text, terms in excerpts:
            if keys.isdisjoint(item["chunk_ids"]):
                continue
            if query["counter"]:
                if not COUNTER.search(item["content"]):
                    continue
            elif not requirement.covered(text, terms, query["plan"].matches(text)):
                continue
            cites.append(item["citation"])
        status = "covered" if cites else "missing"
        if query["skipped"]:
            status = "skipped"
        elif query["counter"] and (cites or not keys):
            # A known exception dropped by the budget is still unresolved.
            status = "counterevidence" if cites else "none_found"
        result.append(
            {
                "question": query["question"],
                "counter": query["counter"],
                "status": status,
                "citations": cites,
            }
        )
    return result


def check_matrix(matrix, claims):
    """Associate each question with its own properties and witnesses, not a union of all hits."""
    for row in matrix:
        row["checks"] = []
        if row["counter"] or row["status"] == "skipped":
            continue
        project = facts.project(row["question"])
        subject = facts.subject(row["question"])
        for name in facts.properties(row["question"]):
            relevant = [
                f
                for f in claims
                if f["citation"] in row["citations"]
                and (not project or project == f["project"])
                and (not subject or subject == f["subject"])
            ]
            status, selected = knowledge.resolve(relevant, name)
            row["checks"].append(
                {
                    "property": name,
                    "status": status,
                    "citations": sorted({f["citation"] for f in selected}),
                }
            )
            if status not in ("supported", "unverified"):
                row["status"] = status
