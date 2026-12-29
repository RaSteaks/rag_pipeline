"""Contracts shared by the optional C core and compiler-free installations."""

import random
import sys
from contextlib import closing
from itertools import product

import pytest

from rag import context, graph, knowledge, native, ranking
from rag.chunking import pieces
from rag.config import Retrieval
from rag.queries import identifiers, normalize, normalized_units, plan_query, terms, units
from rag.ranking import FusionFeatures, fuse, select
from rag.retrieval import search
from rag.service import Service

requires_native = pytest.mark.skipif(
    native.core is None, reason="C extension not installed or disabled"
)


def test_backend_selection_does_not_silently_ignore_required_mode(monkeypatch):
    monkeypatch.setenv("RAG_NATIVE", "off")
    assert native._load() is None
    # Simulate a clean installation without removing a developer's extension.
    monkeypatch.setitem(sys.modules, "_rag_native_v1", None)
    monkeypatch.delenv("RAG_NATIVE")
    assert native._load() is None
    monkeypatch.setenv("RAG_NATIVE", "required")
    with pytest.raises(ModuleNotFoundError):
        native._load()
    monkeypatch.setenv("RAG_NATIVE", "typo")
    with pytest.raises(ValueError, match="RAG_NATIVE"):
        native._load()


@requires_native
def test_catalog_can_change_backends_without_reindexing(books, settings, monkeypatch):
    def lookup(runtime, query):
        return [item["chunk_id"] for item in search(runtime, query, 5, record=False)["items"]]

    (books / "manual.md").write_text("# Ｘ-Ｔ５\n\n使用 HEVC 和色彩管理。", encoding="utf8")
    with closing(Service(settings)) as runtime:
        runtime.watch.scan(runtime.models.progress())
        original = lookup(runtime, "X-T5")
        assert len(original) == 1 and lookup(runtime, "H.265") == original

    # Restart between readers so no query cache can mask incompatible FTS tokens.
    with monkeypatch.context() as portable:
        portable.setattr(native, "core", None)
        with closing(Service(settings)) as runtime:
            assert lookup(runtime, "X-T5") == lookup(runtime, "色彩管理") == original
            (books / "new.txt").write_text("版本 7.2.5 修复播放。", encoding="utf8")
            runtime.watch.scan(runtime.models.progress())
            added = lookup(runtime, "7.2.5")
            assert len(added) == 1 and added != original

    with closing(Service(settings)) as runtime:
        assert lookup(runtime, "7.2.5") == added
        assert lookup(runtime, "X-T5") == original
        assert runtime.db.count("chunks") == 2


def test_index_tokens_preserve_word_order_and_append_only_new_identifiers():
    text = "色彩管理 AX3000，Ｘ-Ｔ５ x-t5 🎨\0Straße 和 7.2.50"
    assert " ".join(terms(text)) == "色 彩 管 理 ax3000 x t5 x t5 strasse 和 7 2 50 7.2.50 x-t5"
    assert identifiers(text) == {"x-t5", "ax3000", "7.2.50"}
    assert identifiers("x1->a_ x2->node3 .7.2 a.b-9") == {"x1", "x2->node3", "a.b-9"}
    assert units("色彩🎨管理 the Straße 何") == {"色彩", "管理", "strasse"}
    assert normalized_units(normalize(text), {"色彩", "管理", "7.2.5"}) == {"色彩", "管理"}


def test_fusion_keeps_channel_order_and_unavailable_rank_gaps():
    plan = plan_query("needle", Retrieval())
    # Database order differs from channel order. A removed ID counts toward
    # rank but never gets a score, even when present in multiple channels.
    rows = {
        key: {
            "text": "needle",
            "doc_title": "",
            "title": "",
            "book_title": None,
            "relative_path": "a",
            "weight": 1.0,
        }
        for key in ("b", "a")
    }
    channels = {"bm25": ["gone", "a", "b"], "expand_0": ["gone", "b", "a"]}
    ranked, scores = fuse(plan, channels, rows, 60)
    assert ranked == ["a", "b"] and set(scores) == {"a", "b"}
    assert scores["a"] == pytest.approx((1 / 62 + 0.9 / 63) * 1.4)
    tied, scores = fuse(plan, {"expand_0": ["a", "b"], "expand_1": ["b", "a"]}, rows, 60)
    assert scores["a"] == scores["b"] and tied == ["a", "b"]
    rows["b"]["weight"] = 2.0
    ranked, _ = fuse(plan, {"bm25": ["a", "b"]}, rows, 60)
    assert ranked == ["b", "a"]


@requires_native
def test_native_fusion_agrees_on_coverage_cutoffs_and_expansion_ranks():
    rng = random.Random(713)
    for short in (False, True):
        for _ in range(30):
            features = {
                key: FusionFeatures(
                    weight=rng.choice([0.25, 1.0, 3.0]),
                    matches=rng.randrange(3),
                    coverage=rng.choice([0.0, 0.49, 0.5, 0.51, 1.0]),
                    phrase=key == 5,
                    semantic=key % 4 == 0,
                )
                for key in range(32)
            }
            # IDs 32–39 are unavailable but must still contribute rank gaps.
            votes = [(w, rng.sample(range(40), 28)) for w in (1.0, 1.3, 1.6, 0.45)]
            order, scores = native.core.fuse(votes, features, 60, short)
            expected, reference = ranking._fuse(votes, features, 60, short)
            assert order == expected
            assert scores == pytest.approx(reference, rel=1e-14)


@requires_native
def test_native_text_and_cuts_match_portable_for_mixed_unicode(monkeypatch):
    rng = random.Random(318)
    alphabet = list("\0?！。文字\n🐈\u30001-x_Ⅰß\u3400\u9fff١") + [
        "<br>",
        ". ",
        "é",
        "->",
        "7.2",
        "한글",
    ]
    cases = ["".join(rng.choices(alphabet, k=80)) for _ in range(60)]

    def tokenize(text):
        return (
            terms(text),
            units(text),
            identifiers(text),
            [
                list(pieces(text, "🎨\n", len, 22, table, linewise=linewise))
                for table, linewise in ((False, False), (True, False), (False, True))
            ],
        )

    actual = [tokenize(s) for s in cases]
    monkeypatch.setattr(native, "core", None)
    assert actual == [tokenize(s) for s in cases]


@requires_native
def test_lazy_mmr_matches_exhaustive_selection_across_the_window(monkeypatch):
    rng = random.Random(815)
    rows = {
        i: {
            "doc_id": rng.randrange(24),
            "facets": rng.randrange(8),
            "matches": set(range(rng.randrange(3))),
            "body": " ".join(rng.choices(["中文", "文档", "a", "beta", "delta", "γ", "the"], k=i % 8)),
        }
        for i in range(130)
    }

    def orders():
        return [
            select(
                list(rows), rows, None, limit, Retrieval(diversity=diversity, max_chunks_per_doc=cap)
            )
            for limit in (1, 5, 50, 51, 1000)
            for diversity in (0, 0.25, 1)
            for cap in (1, 3)
        ]

    actual = orders()
    monkeypatch.setattr(native, "core", None)
    assert actual == orders()


@requires_native
def test_fact_resolution_and_citations_match_both_backends(monkeypatch):
    claim = {
        "property": "audio_sample_rate",
        "scope": "applicable",
        "project": "a",
        "subject": "master",
        "polarity": "asserted",
        "value": 48000,
        "authority": 70,
        "verified": True,
        "citation": 1,
    }
    changes = [
        {"value": 96000},
        {"polarity": "negative"},
        {"polarity": "negative", "value": 96000},
        {"polarity": "explicitly_unknown", "value": None},
        {"polarity": "conditional"},
        {"project": "b"},
        {"subject": "proxy"},
        {"scope": "outdated"},
        {"scope": "out_of_scope"},
    ]
    cases = []
    for change, rank, verified in product(changes, (0, 70, 100), (True, False)):
        other = claim | change | {"authority": rank, "verified": verified, "citation": 2}
        cases.extend(([claim, other], [other, claim]))
    actual = [knowledge.resolve(rows, "audio_sample_rate") for rows in cases]
    monkeypatch.setattr(native, "core", None)
    for rows, answer in zip(cases, actual, strict=True):
        assert answer == knowledge.resolve(rows, "audio_sample_rate"), rows


@requires_native
def test_decisions_agree_across_routes_and_budget_limits():
    purposes = ("answer", "configure", "execute")
    routes = ("keyword", "hybrid", "facts", "media", "memory", "global", "graph", "live", "skip")
    for purpose, route in product(purposes, routes):
        for flags in product((False, True), repeat=4):
            result = native.core.decision(purpose, route, *flags)
            assert result == context._decision(purpose, route, *flags), (purpose, route, flags)
            if purpose == "execute":
                assert result["requires_approval"] is True


@requires_native
def test_graph_agrees_with_portable_on_ties_and_incremental_growth(monkeypatch):
    import numpy as np

    rng = np.random.default_rng(80)
    vectors = graph.centered(rng.normal(size=(129, 32)))
    vectors[1::4] = vectors[0]
    counts = (1, 3, 64, 128, 129)
    actual = [graph.attachments(vectors, count) for count in counts]
    monkeypatch.setattr(native, "core", None)
    assert actual == [graph.attachments(vectors, count) for count in counts]


@requires_native
def test_native_bounds_and_tokenizer_exceptions_propagate():
    import numpy as np

    with pytest.raises(ValueError):
        native.core.cut("文", 0, 2, False, False)
    with pytest.raises(ValueError):
        native.core.attachments(np.zeros((3, 2), "f"), 0.2)
    with pytest.raises(ValueError):
        native.core.select(((1, 0, 0, "a"),), 1, 1, 1, 0.25, units)
    with pytest.raises(KeyError):
        native.core.resolve([{"property": "codec"}], "codec")

    def fail(text):
        raise RuntimeError("tokenizer unavailable")

    candidates = ((0, 0, 0, "a"), (1, 0, 0, "b"))
    assert native.core.select(candidates, 1, 1, 2, 0.25, fail) == [0]
    with pytest.raises(RuntimeError, match="tokenizer unavailable"):
        native.core.select(candidates, 2, 1, 2, 0.25, fail)
