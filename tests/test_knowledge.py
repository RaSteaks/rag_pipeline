"""Functional regressions for knowledge policy, routing, and bounded evidence."""

import pytest

CTX = "/api/v1/context"
BASE = "/api/v1/manager/knowledge"
QUESTION = "A 项目交付母版的音频采样率是多少？"


def ingest(admin, books, docs):
    for name, text in docs.items():
        (books / name).write_text(text, encoding="utf8")
    admin.post("/sync").raise_for_status()
    return {d["title"]: d for d in admin.get(BASE + "/sources").json()["items"]}


def approve(admin, doc, **changes):
    data = {
        "status": "approved",
        "source_type": "specification",
        "authority": 70,
        "revision": doc["profile"]["revision"],
        "stamp": doc["profile"]["stamp"],
    } | changes
    response = admin.put(BASE + "/sources/" + doc["doc_id"], json=data)
    response.raise_for_status()
    return response.json()


@pytest.mark.parametrize(
    ("documents", "status"),
    [
        (["A 项目交付母版的音频采样率为 48 kHz。"], "supported"),
        (["A 项目交付母版的音频采样率尚未确定，等待客户确认。"], "explicitly_unknown"),
        (
            ["A 项目交付母版的音频采样率为 48 kHz。", "A 项目交付母版的音频采样率为 96 kHz。"],
            "conflicting",
        ),
        (["A 项目审片代理的音频采样率为 48 kHz。该值仅用于审片。"], "out_of_scope"),
        (["A 项目交付母版便于存档。", "B 项目交付母版的音频采样率为 96 kHz。"], "out_of_scope"),
        (["A 项目交付母版不得使用采样率 48 kHz。"], "contradicted"),
        (["A 项目交付母版建议采用音频采样率 48 kHz。"], "unverified"),
    ],
)
def test_fact_scope_and_conflict(admin, books, documents, status):
    docs = ingest(admin, books, {f"资料{i}.txt": v for i, v in enumerate(documents)})
    for doc in docs.values():
        approve(admin, doc)
    packet = admin.post(CTX, json={"query": QUESTION, "purpose": "configure", "top_k": 1}).json()
    assert packet["route"] == "facts" and packet["checks"][0]["status"] == status
    assert packet["decision"]["can_prefill"] == (status == "supported")
    assert packet["answerable"] == (status == "supported")
    if status == "supported":
        assert packet["checks"][0]["value"] == 48000 and packet["checks"][0]["unit"] == "Hz"
    if status == "conflicting":
        assert len(packet["checks"][0]["citations"]) == 2


def test_carried_facts_cannot_supply_another_models_value(admin, books):
    docs = ingest(
        admin,
        books,
        {"guide.txt": "AX3000 安装说明。", "other.txt": "AX6000 音频采样率 96 kHz。"},
    )
    for doc in docs.values():
        approve(admin, doc)
    previous = admin.post(CTX, json={"query": "AX6000"}).json()["evidence"][0]["chunk_ids"]
    body = {"query": "AX3000 音频采样率", "purpose": "configure", "previous_chunk_ids": previous}
    packet = admin.post(CTX, json=body).json()
    assert "AX6000" in packet["context"] and "AX3000" in packet["context"]
    assert not packet["answerable"] and not packet["decision"]["can_prefill"]
    assert packet["checks"][0]["value"] is None
    assert not packet["checks"][0]["citations"]

    docs = ingest(admin, books, {"spec.md": "# AX3000\n\n音频采样率 48 kHz。"})
    approve(admin, docs["spec"])
    packet = admin.post(CTX, json=body).json()
    assert packet["decision"]["can_prefill"] and packet["checks"][0]["value"] == 48000
    cited = [packet["evidence"][n - 1]["doc_title"] for n in packet["checks"][0]["citations"]]
    assert cited == ["spec"]


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("guide", "AX3000 使用说明。AX6000 音频采样率 96 kHz。"),
        ("guide", "AX3000 适用于旅行，AX6000 音频采样率 96 kHz。"),
        ("AX3000", "AX6000 音频采样率 96 kHz。"),
    ],
)
def test_fact_on_wrong_model_in_same_chunk_is_not_a_witness(admin, books, name, text):
    docs = ingest(admin, books, {name + ".txt": text})
    approve(admin, docs[name])
    packet = admin.post(CTX, json={"query": "AX3000 音频采样率", "purpose": "configure"}).json()
    assert packet["checks"][0]["value"] is None
    assert not packet["decision"]["can_prefill"]


def test_model_in_table_row_binds_only_its_own_value(admin, books):
    text = "| 型号 | 音频采样率 |\n| --- | --- |\n| AX3000 | 48 kHz |\n| AX6000 | 96 kHz |"
    docs = ingest(admin, books, {"guide.md": text})
    approve(admin, docs["guide"])
    for model, expected in [("AX3000", 48000), ("AX6000", 96000)]:
        packet = admin.post(CTX, json={"query": f"{model} 音频采样率", "purpose": "configure"}).json()
        assert packet["decision"]["can_prefill"] and packet["checks"][0]["value"] == expected


def test_codec_substrings_are_not_a_delivery_specification(admin, books):
    docs = ingest(admin, books, {"guide.txt": "AX3000 视频编码使用 libavcodec，调用 AVCodecParser。"})
    approve(admin, docs["guide"])
    data = admin.post(CTX, json={"query": "AX3000 视频编码", "purpose": "configure"}).json()
    assert not data["decision"]["can_prefill"] and data["checks"][0]["value"] is None


def test_current_source_survives_top_one_and_as_of_does_not_leak_across_queries(admin, books):
    docs = ingest(
        admin,
        books,
        {
            "old.txt": "AX3000 reset",
            "current.txt": "AX3000 reset by holding the button for five seconds.",
        },
    )
    approve(admin, docs["old"], effective_until="2025-05-01")
    approve(admin, docs["current"], effective_from="2025-05-02")
    query = {"query": "AX3000 reset", "top_k": 1}
    for day, name in [("2025-05-02", "current"), ("2025-05-01", "old"), ("2025-05-03", "current")]:
        packet = admin.post(CTX, json=query | {"as_of": day}).json()
        assert packet["answerable"] and packet["evidence"][0]["doc_title"] == name
    audit = admin.post(CTX, json=query | {"as_of": "2025-05-03", "context_mode": "audit"}).json()
    assert audit["evidence"][0]["source"]["effective"] == "outdated"
    assert not audit["answerable"]
    assert admin.post("/api/v1/search", json=query).json()["items"][0]["doc_title"] == "old"


def test_decimal_measurement_is_not_a_release_number(admin, books):
    docs = ingest(admin, books, {"master.txt": "帧率应为 25 fps。"})
    approve(admin, docs["master"])
    packet = admin.post(CTX, json={"query": "帧率是 23.976 fps 吗", "purpose": "configure"}).json()
    assert "25 fps" in packet["context"] and not packet["decision"]["can_prefill"]
    assert packet["checks"][0]["status"] == "contradicted"


def test_units_and_codec_values_do_not_override_a_devices_identity(admin, books):
    docs = ingest(admin, books, {"spec.txt": "AX3000 使用 10-bit 视频编码 HEVC，帧率 23.976fps。"})
    approve(admin, docs["spec"])
    body = {"query": "AX3000 视频编码和帧率", "purpose": "configure"}
    packet = admin.post(CTX, json=body).json()
    assert packet["decision"]["can_prefill"]
    assert {check["property"]: check["value"] for check in packet["checks"]} == {
        "video_codec": "h.265",
        "frame_rate": 23.976,
    }


def test_source_revision_and_as_of(admin, books):
    docs = ingest(admin, books, {"old.txt": "采样率 48000 Hz", "new.txt": "采样率 96 kHz"})
    approve(admin, docs["old"])
    approve(admin, docs["new"], supersedes=docs["old"]["doc_id"], effective_from="2025-01-01")
    for day, value in [("2024-12-31", 48000), ("2025-01-01", 96000)]:
        data = admin.post(CTX, json={"query": "采样率", "as_of": day, "purpose": "execute"}).json()
        assert data["checks"][0]["value"] == value and data["decision"]["requires_approval"]
    original = docs["new"]
    updated = ingest(admin, books, {"new.txt": "采样率改为 44.1 kHz"})
    assert updated["new"]["profile"]["effective"] == "needs_review"
    assert (
        admin.put(
            BASE + "/sources/" + original["doc_id"], json={"revision": original["profile"]["revision"]}
        ).status_code
        == 409
    )


def test_grouped_numbers_preserve_value_and_original_quote(admin, books):
    text = "音频采样率 48,000 Hz, 码率 20,000,000 bps"
    docs = ingest(admin, books, {"delivery.txt": text})
    approve(admin, docs["delivery"])
    result = admin.post(CTX, json={"query": "音频采样率和码率", "purpose": "configure"}).json()
    assert {row["property"]: row["value"] for row in result["checks"]} == {
        "audio_sample_rate": 48000,
        "bit_rate": 20000000,
    }
    assert all(f["quote"] == text for f in result["facts"])


def test_first_fact_slot_uses_the_binding_source_even_when_a_memory_ranks_higher(admin, books):
    docs = ingest(
        admin, books, {"memory.txt": "音频采样率 96 kHz。", "spec.txt": "音频采样率 48 kHz。"}
    )
    approve(admin, docs["memory"], authority=100, source_type="memory", memory_kind="procedure")
    approve(admin, docs["spec"], authority=30)
    body = {"query": "音频采样率", "purpose": "configure", "top_k": 1}
    packet = admin.post(CTX, json=body).json()
    assert [e["doc_title"] for e in packet["evidence"]] == ["spec"]
    assert packet["checks"][0]["value"] == 48000
    assert packet["decision"]["can_prefill"]
    memory = admin.post(CTX, json=body | {"doc_ids": [docs["memory"]["doc_id"]]}).json()
    assert memory["checks"][0]["status"] == "unverified"
    assert not memory["decision"]["can_prefill"]


def test_duplicate_sources_leave_room_for_other_requested_fields(admin, books):
    docs = ingest(
        admin,
        books,
        {
            "one.txt": "音频采样率 48 kHz。",
            "two.txt": "音频采样率 48000 Hz。",
            "video.txt": "视频编码 HEVC。",
        },
    )
    for name, doc in docs.items():
        approve(admin, doc, authority=40 if name == "video" else 90)
    packet = admin.post(
        CTX, json={"query": "音频采样率和视频编码", "purpose": "configure", "top_k": 2}
    ).json()
    assert len(packet["evidence"]) == 2
    assert {check["property"]: check["value"] for check in packet["checks"]} == {
        "audio_sample_rate": 48000,
        "video_codec": "h.265",
    }
    assert packet["decision"]["next"] == "prefill"


def test_fact_limit_cannot_hide_a_conflict_or_enable_prefill(admin, books):
    docs = ingest(
        admin,
        books,
        {
            "table.txt": "音频采样率 " + "48 kHz、" * 64 + "96 kHz。",
            "complete.txt": "音频采样率 " + "48 kHz、" * 63 + "48 kHz。",
        },
    )
    for doc in docs.values():
        approve(admin, doc)
    body = {"query": "音频采样率", "purpose": "configure"}
    packet = admin.post(CTX, json=body | {"doc_ids": [docs["table"]["doc_id"]]}).json()
    assert len(packet["facts"]) == 64
    assert packet["checks"][0]["limited"] and packet["checks"][0]["value"] is None
    assert not packet["decision"]["can_prefill"]
    complete = admin.post(CTX, json=body | {"doc_ids": [docs["complete"]["doc_id"]]}).json()
    assert not complete["checks"][0]["limited"] and complete["decision"]["can_prefill"]


def test_snapshot_upgrade_uses_archived_source_state(tmp_path):
    import json
    import sqlite3
    from contextlib import closing

    from rag.catalog import Catalog

    packet = {"evidence": [{"doc_id": "old", "source": {"effective": "superseded"}}]}
    with closing(sqlite3.connect(tmp_path / "catalog.sqlite")) as conn, conn:
        conn.executescript("""
            CREATE TABLE knowledge_snapshots(
              id TEXT PRIMARY KEY,agent_id TEXT,revision TEXT,task_id TEXT,created_at REAL,request TEXT,packet TEXT,models TEXT);
            CREATE TABLE snapshot_sources(snapshot_id TEXT,doc_id TEXT,revision TEXT,stamp TEXT);
            INSERT INTO snapshot_sources VALUES('archive','old','rev',NULL);
        """)
        conn.execute(
            "INSERT INTO knowledge_snapshots(id,packet) VALUES('archive',?)", (json.dumps(packet),)
        )
    for _ in range(2):
        with closing(Catalog(tmp_path)) as db:
            assert db.one("SELECT effective FROM snapshot_sources")["effective"] == "superseded"


def test_failed_source_invalidates_prefill_and_downstream_approval(admin, books, monkeypatch):
    docs = ingest(admin, books, {"audio.txt": "音频采样率 48 kHz", "guide.txt": "交付操作"})
    approve(admin, docs["audio"])
    approve(admin, docs["guide"], dependencies=[docs["audio"]["doc_id"]])
    load = admin.app.state.service.scheduler.load
    monkeypatch.setattr(load, "sample", lambda now: None)
    load.memory = 50
    body = {"query": "音频采样率", "purpose": "configure"}
    assert admin.post(CTX, json=body).json()["decision"]["can_prefill"]

    # A failed reparse leaves the old chunks searchable until the next successful sync.
    updated = ingest(admin, books, {"audio.txt": ""})
    assert updated["audio"]["status"] == "failed"
    load.memory = 92
    packet = admin.post(CTX, json=body).json()
    assert not packet["decision"]["can_prefill"]
    assert packet["evidence"][0]["source"]["effective"] == "needs_review"
    assert updated["guide"]["profile"]["effective"] == "needs_review"


def test_superseding_an_unchanged_source_flags_its_snapshots(admin, books):
    docs = ingest(admin, books, {"old.txt": "音频采样率 48 kHz"})
    approve(admin, docs["old"])
    _, _, reader = grant(admin, ["knowledge.context", "knowledge.audit"])
    _, _, other = grant(admin, ["knowledge.context", "knowledge.audit"])
    packet = admin.post(CTX, headers=reader, json={"query": "音频采样率", "snapshot": True}).json()
    key = packet["snapshot_id"]
    assert not admin.get(BASE + "/changes").json()["tasks"]
    docs = ingest(admin, books, {"new.txt": "音频采样率 96 kHz"})
    approve(admin, docs["new"], supersedes=docs["old"]["doc_id"])
    assert admin.get(BASE + "/snapshots/" + key).json()["changed"] == [docs["old"]["doc_id"]]
    assert [r["id"] for r in admin.get(BASE + "/changes").json()["tasks"]] == [key]
    changes = "/api/v1/agent/changes"
    assert [r["id"] for r in admin.get(changes, headers=reader).json()["items"]] == [key]
    assert not admin.get(changes, headers=other).json()["items"]


def test_resubmit_memory_after_evidence_review(admin, books):
    docs = ingest(admin, books, {"base.txt": "DX8765 交付操作"})
    folder, _, actor = grant(admin, ["knowledge.context", "knowledge.propose"])
    hit = admin.post(CTX, headers=actor, json={"query": "DX8765"}).json()["evidence"][0]
    body = {
        "folder_id": folder,
        "title": "备注",
        "content": "交付前复核。",
        "evidence_chunk_ids": hit["chunk_ids"],
    }
    api = "/api/v1/agent/memories"
    queue = "/api/v1/manager/agent-memories/"
    first = admin.post(api, headers=actor, json=body).json()["id"]
    approve(admin, docs["base"])
    assert admin.post(queue + first + "/approve").status_code == 409
    fresh = admin.post(api, headers=actor, json=body).json()["id"]
    assert fresh != first
    assert admin.post(api, headers=actor, json=body).json()["id"] == fresh
    assert admin.post(queue + fresh + "/approve").status_code == 202


def test_route_handoffs(admin, books):
    ingest(admin, books, {"old.txt": "当前设备是否在线：否。"})
    assert admin.post(CTX, json={"query": "当前设备是否在线"}).json()["decision"]["next"] == "live_tool"
    assert not admin.post(CTX, json={"query": "改写刚才的话"}).json()["evidence"]
    assert admin.post(CTX, json={"query": "设备", "route": "keyword"}).json()["mode"] == "keyword"


def grant(admin, permissions):
    folder = admin.get("/api/v1/library/home").json()["folders"][0]["id"]
    result = admin.post(
        "/api/v1/manager/agent-tokens",
        json={
            "name": "research",
            "password": "long-password",
            "permissions": permissions,
            "folder_ids": [folder],
        },
    )
    result.raise_for_status()
    item = result.json()
    return folder, item["id"], {"Authorization": "Bearer " + item["token"]}


def test_context_windows_and_counterevidence(admin, books):
    ingest(
        admin,
        books,
        {
            "n.txt": "前言。" * 42 + "交付母版采用 ProRes 422 HQ。不得使用代理替代。" + "附注。" * 70,
            "audio.txt": "音频采样率为 48 kHz。",
        },
    )
    short = admin.post(
        CTX,
        json={
            "query": "交付母版",
            "context_mode": "brief",
            "window_tokens": 250,
            "reserved_tokens": 100,
        },
    ).json()
    assert len(short["context"].encode()) <= 150 and "不得" in short["context"] and short["condensed"]
    assert not short["decision"]["can_prefill"]
    assert (
        admin.post(
            CTX, json={"query": "anything", "window_tokens": 64, "reserved_tokens": 64}
        ).status_code
        == 422
    )
    data = admin.post(
        CTX,
        json={
            "query": "交付规范",
            "questions": ["交付母版", "音频采样率", "XY9000"],
            "context_mode": "research",
        },
    ).json()
    assert [entry["status"] for entry in data["research"]] == [
        "covered",
        "covered",
        "missing",
        "counterevidence",
    ]
    assert data["status"] == "partial" and not data["answerable"]


def test_research_matches_aliases_and_excludes_other_products_exceptions(admin, books):
    ingest(
        admin,
        books,
        {"video.txt": "AX3000 支持 HEVC。", "other.txt": "AX6000 禁止使用 HEVC。"},
    )
    packet = admin.post(CTX, json={"query": "AX3000 H.265", "context_mode": "research"}).json()
    topic, counter = packet["research"]
    assert topic["status"] == "covered" and topic["citations"] == [1]
    assert counter["status"] == "none_found" and "AX6000" not in packet["context"]
    assert packet["answerable"] and packet["decision"]["next"] == "answer"


def test_omitted_counterexample_cannot_be_reported_as_absent(admin, books):
    ingest(
        admin,
        books,
        {"guide.txt": "AX3000 reset normally.", "except.txt": "AX3000 reset 禁止。" + "details " * 32},
    )
    body = {"query": "AX3000 reset", "check_counterexamples": True, "max_tokens": 64}
    packet = admin.post(CTX, json=body).json()
    assert "normally" in packet["context"] and packet["budget"]["truncated"]
    assert packet["research"][-1]["status"] == "missing"
    assert packet["decision"]["next"] == "review"


def test_profile_changes_cascade_without_silently_restoring_old_trust(admin, books):
    docs = ingest(
        admin, books, {"a.txt": "A 项目交付母版要求", "b.txt": "交付经验", "c.txt": "操作手册"}
    )
    approve(admin, docs["a"])
    approve(admin, docs["b"], dependencies=[docs["a"]["doc_id"]])
    approve(admin, docs["c"], dependencies=[docs["b"]["doc_id"]])
    assert not admin.get(BASE + "/changes").json()["review"]
    changed = ingest(admin, books, {"a.txt": "新的交付母版要求。"})
    assert (
        changed["b"]["profile"]["effective"] == changed["c"]["profile"]["effective"] == "needs_review"
    )
    assert admin.get(BASE + "/changes").json()["total_review"] == 2
    row = changed["a"]
    bad = {
        "revision": row["profile"]["revision"],
        "stamp": row["profile"]["stamp"],
        "dependencies": [docs["c"]["doc_id"]],
    }
    assert admin.put(BASE + "/sources/" + row["doc_id"], json=bad).status_code == 409


def test_global_and_graph_follow_grants(admin, books, tmp_path):
    ingest(admin, books, {"device.txt": "AX3000 采用 ZX900。", "chip.txt": "ZX900 支持 HEVC。"})
    _, _, reader = grant(admin, ["knowledge.context", "knowledge.analyze"])
    private = tmp_path / "private"
    private.mkdir()
    (private / "secret.txt").write_text("ZX900 采用 SECRET01。")
    admin.post(
        "/api/v1/manager/folders", json={"path": str(private), "auto_index": False}
    ).raise_for_status()
    admin.post("/sync").raise_for_status()
    data = admin.post(CTX, headers=reader, json={"query": "AX3000", "route": "graph", "hops": 2}).json()
    assert [r["depth"] for r in data["analysis"]["edges"]] == [1, 2]
    assert "secret01" not in str(data).lower()
    global_result = admin.post(
        CTX, headers=reader, json={"query": "主题", "route": "global", "top_k": 1}
    ).json()
    assert global_result["analysis"]["totals"]["documents"] == 2
    assert global_result["analysis"]["complete"]
    assert "secret01" not in str(global_result).lower()


def test_shared_evidence_requires_current_membership_and_folder(admin, books):
    ingest(admin, books, {"guide.txt": "AX1000 操作说明。"})
    folder, a, first = grant(admin, ["knowledge.context", "knowledge.collaborate"])
    _, b, second = grant(admin, ["knowledge.context", "knowledge.collaborate"])
    data = {"name": "研究", "goal": "收集证据", "members": [a, b], "folder_id": folder}
    ws = admin.post(BASE + "/workspaces", json=data).json()["id"]
    path = "/api/v1/agent/workspaces/" + ws
    item = admin.post(CTX, headers=first, json={"query": "AX1000"}).json()["evidence"][0]
    assert (
        admin.post(path + "/pins", headers=first, json={"chunk_ids": item["chunk_ids"]}).status_code
        == 200
    )
    assert admin.get(path, headers=second).json()["pins"][0]["doc_id"] == item["doc_id"]
    request = {"query": "操作说明", "workspace_id": ws}
    assert "AX1000" in admin.post(CTX, json=request, headers=second).json()["context"]
    admin.put(BASE + "/workspaces/" + ws, json=data | {"members": [a]}).raise_for_status()
    assert admin.get(path, headers=second).status_code == 404
    assert admin.post(CTX, json=request, headers=second).status_code == 404


def test_media_retrieval(admin, books):
    import pymupdf

    folder = admin.get("/api/v1/library/home").json()["folders"][0]["id"]
    admin.patch(
        "/api/v1/manager/folders/" + folder,
        json={"file_types": [".png", ".srt", ".csv"], "auto_index": False},
    ).raise_for_status()
    for title, value in (("ref", 70), ("close", 75), ("far", 244)):
        pix = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 28, 28), 0)
        pix.clear_with(value)
        (books / f"{title}.png").write_bytes(pix.tobytes("png"))
    docs = ingest(
        admin,
        books,
        {
            "speech.srt": "1\n00:00:10,000 --> 00:00:12,500\n校准白平衡\n",
            "table.csv": "项目,采样率\nA,48 kHz\nB,96 kHz\n",
        },
    )
    image = admin.post(CTX, json={"query": "相似图片", "similar_to": docs["ref"]["doc_id"]}).json()
    assert (
        image["analysis"]["metric"] == "rgb_grid_8x8" and image["evidence"][0]["doc_title"] == "close"
    )
    assert image["evidence"][0]["media"] == [{"type": "image"}]
    subtitle = admin.post(CTX, json={"query": "白平衡", "media_kind": "subtitle"}).json()
    assert subtitle["evidence"][0]["media"][0]["start"] == "00:00:10,000"
    table = admin.post(CTX, json={"query": "采样率", "media_kind": "table"}).json()
    assert table["evidence"][0]["doc_title"] == "table"


def test_snapshot_drift_maintenance_and_scope(admin, books):
    docs = ingest(admin, books, {"A.txt": "A 项目交付母版的音频采样率为 48 kHz。"})
    approve(admin, docs["A"])
    _, token, actor = grant(admin, ["knowledge.context", "knowledge.audit"])
    _, _, other = grant(admin, ["knowledge.context"])
    body = {"query": QUESTION, "snapshot": True}
    assert admin.post(CTX, json=body, headers=other).status_code == 403
    result = admin.post(CTX, json=body, headers=actor | {"X-RAG-Task-ID": "mix"}).json()
    key = result["snapshot_id"]
    url = BASE + "/snapshots/" + key
    note = {"outcome": "held", "conclusion": "等待附件审批。", "model": "fixture"}
    decision = "/api/v1/agent/snapshots/" + key + "/decision"
    assert admin.post(decision, headers=actor, json=note).status_code == 200
    assert admin.post(decision, headers=other, json=note).status_code == 403
    assert admin.get(url, headers=actor).status_code == 403
    assert admin.get(url).json()["decisions"][0]["conclusion"] == note["conclusion"]
    assert admin.get(BASE + "/snapshots?task_id=mix").json()["items"][0]["id"] == key
    changed = ingest(admin, books, {"A.txt": "A 项目交付母版的音频采样率为 96 kHz。"})
    assert admin.get(url).json()["changed"] == [changed["A"]["doc_id"]]
    replay = admin.post(url + "/replay").json()
    assert replay["context_changed"] and "96 kHz" in replay["current"]["context"]
    assert "48 kHz" in admin.get(url).json()["packet"]["context"]
    changes = admin.get(BASE + "/changes").json()
    assert changes["tasks"][0]["id"] == key
    delta = next(x["delta"] for x in changes["items"] if x["delta"])
    assert delta["added"][0][4] == 96000 and delta["removed"][0][4] == 48000
    assert admin.get("/api/v1/agent/changes", headers=actor).json()["items"][0]["id"] == key
    admin.delete("/api/v1/manager/agent-tokens/" + token).raise_for_status()
    assert admin.post(url + "/replay").status_code == 409
    admin.delete(url).raise_for_status()
    assert admin.get(url).status_code == 404
    admin.post(CTX, json={"query": "unknown7744"}).raise_for_status()
    gap = next(r for r in admin.get(BASE + "/gaps").json()["items"] if r["query"] == "unknown7744")
    assert admin.post(BASE + "/gaps/resolve", json=gap).json()["resolved"] == 1


def test_expired_memory_does_not_displace_active_entry_in_listing(admin, books):
    docs = ingest(admin, books, {"past.txt": "早期流程。", "live.txt": "当前流程。"})
    for name, doc in docs.items():
        approve(
            admin,
            doc,
            source_type="memory",
            memory_kind="procedure",
            effective_until="2025-01-01" if name == "past" else None,
        )
    admin.app.state.service.db.write("UPDATE documents SET updated_at=0 WHERE title='live'")
    query = {"query": "列出历史经验", "memory_kind": "procedure", "top_k": 1, "as_of": "2026-01-01"}
    packet = admin.post(CTX, json=query).json()
    assert [e["doc_title"] for e in packet["evidence"]] == ["live"]


def test_memory_tracking_and_expiration(admin, books):
    from test_uploads import wait_job

    ingest(admin, books, {"guide.txt": "DX8765 参考操作。"})
    folder, _, actor = grant(admin, ["knowledge.context", "knowledge.propose"])
    result = admin.post(CTX, json={"query": "DX8765"}, headers=actor).json()
    draft = {
        "title": "失败处理",
        "content": "DX8765 失败时恢复配置。",
        "folder_id": folder,
        "evidence_chunk_ids": result["evidence"][0]["chunk_ids"],
        "memory_kind": "failure",
    }
    key = admin.post("/api/v1/agent/memories", headers=actor, json=draft).json()["id"]
    approved = admin.post("/api/v1/manager/agent-memories/" + key + "/approve").json()
    assert wait_job(admin, approved["job_id"])["state"] == "succeeded"
    data = {"query": "DX8765", "memory_kind": "failure"}
    assert "恢复配置" in admin.post(CTX, json=data, headers=actor).json()["context"]
    ingest(admin, books, {"guide.txt": "DX8765 新的操作。"})
    assert "恢复配置" not in admin.post(CTX, json=data, headers=actor).json()["context"]
    assert admin.get(BASE + "/changes").json()["total_review"] == 1


def test_old_index_backfill_is_idempotent_and_needs_no_vector_rebuild(admin, books):
    from test_uploads import wait_job

    docs = ingest(admin, books, {"old.txt": "A 项目交付母版的音频采样率为 48 kHz。"})
    approve(admin, docs["old"])
    db = admin.app.state.service.db
    ids = db.rows("SELECT chunk_id,version FROM chunks")
    db.write("DELETE FROM knowledge_items")
    db.write("INSERT INTO knowledge_pending SELECT chunk_id FROM chunks")
    body = {"query": QUESTION, "purpose": "configure"}
    assert not admin.post(CTX, json=body).json()["decision"]["can_prefill"]
    for count in (1, 0):
        job = admin.post(BASE + "/backfill").json()["job_id"]
        assert wait_job(admin, job)["result"]["chunks"] == count
    assert admin.post(CTX, json=body).json()["decision"]["can_prefill"]
    assert db.rows("SELECT chunk_id,version FROM chunks") == ids
    assert admin.get(BASE + "/sources").json()["pending_chunks"] == 0


def word_tokenizer(tmp_path, monkeypatch):
    from tokenizers import Tokenizer, models, pre_tokenizers

    model = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    model.pre_tokenizer = pre_tokenizers.Whitespace()
    path = str(tmp_path / "tokens.json")
    model.save(path)
    monkeypatch.setenv("RAG_TOKENIZER_PATH", path)
    return model.compile() if hasattr(model, "compile") else model


def test_precedence_units_and_actual_token_window(admin, books, monkeypatch, tmp_path):
    docs = ingest(
        admin,
        books,
        {
            "formal.txt": "A 项目交付母版的音频采样率是 48 kHz。",
            "duplicate.txt": "A 项目交付母版的音频采样率是 48000 Hz。",
            "informal.txt": "A 项目交付母版的音频采样率是 96 kHz。",
        },
    )
    for name, doc in docs.items():
        approve(admin, doc, authority=20 if name == "informal" else 90)
    body = {"query": QUESTION, "purpose": "configure"}
    response = admin.post(CTX, json=body).json()
    assert response["decision"]["next"] == "prefill"
    assert response["checks"][0]["value"] == 48000
    encoder = word_tokenizer(tmp_path, monkeypatch)
    response = admin.post(CTX, json=body | {"window_tokens": 40, "reserved_tokens": 14}).json()
    assert response["budget"]["tokens_used"] == len(encoder.encode(response["context"]).ids) <= 26
    assert response["budget"]["truncated"] and not response["decision"]["can_prefill"]


def test_token_window_drops_surroundings_before_the_hit(admin, books, monkeypatch, tmp_path):
    ingest(
        admin,
        books,
        {
            "manual.md": "# A very long chapter title\n\nseveral extra words before the actual hit\n\n- needle test\n\nmore words after the actual hit"
        },
    )
    encoder = word_tokenizer(tmp_path, monkeypatch)
    body = {"query": "needle", "top_k": 1, "window_tokens": 9}
    packet = admin.post(CTX, json=body).json()
    assert packet["answerable"] and "needle test" in packet["context"]
    assert [s["kind"] for s in packet["evidence"][0]["sources"]] == ["hit"]
    assert packet["budget"]["truncated"]
    assert packet["budget"]["tokens_used"] == len(encoder.encode(packet["context"]).ids) <= 9


def test_token_window_preserves_new_hits_before_carried_citations(admin, books, monkeypatch, tmp_path):
    ingest(admin, books, {"old.txt": "previous sample here", "new.txt": "needle chosen now"})
    previous = admin.post(CTX, json={"query": "previous"}).json()["evidence"][0]["chunk_ids"]
    word_tokenizer(tmp_path, monkeypatch)
    body = {"query": "needle", "previous_chunk_ids": previous}
    both = admin.post(CTX, json=body | {"window_tokens": 64}).json()
    assert [item["doc_title"] for item in both["evidence"]] == ["old", "new"]
    limited = admin.post(CTX, json=body | {"window_tokens": 9}).json()
    assert limited["budget"]["truncated"] and limited["budget"]["tokens_used"] <= 9
    assert [item["doc_title"] for item in limited["evidence"]] == ["new"]
    assert limited["context"].startswith("[1] ") and limited["evidence"][0]["citation"] == 1


def test_unapproved_and_unrelated_fields_are_never_auto_applied(admin, books):
    ingest(admin, books, {"manual.txt": "A 项目交付母版的音频采样率为 48 kHz。"})
    data = admin.post(CTX, json={"query": QUESTION, "purpose": "configure"}).json()
    assert data["checks"][0]["status"] == "unverified"
    assert not data["decision"]["can_prefill"]
    assert admin.post(CTX, json={"query": QUESTION, "as_of": "2025-02-30"}).status_code == 422
    assert (
        admin.post(
            CTX, json={"query": "统计", "route": "global", "properties": ["audio_sample_rate"]}
        ).json()["analysis"]["values"][0]["value"]
        == 48000
    )
    _, _, actor = grant(admin, ["knowledge.context"])
    assert admin.post(CTX, json={"query": "资料", "route": "global"}, headers=actor).status_code == 403
    assert admin.get(BASE + "/gaps", headers=actor).status_code == 403


def test_reviewed_merge_keeps_files_and_replaces_only_own_memories(admin, books):
    from test_uploads import wait_job

    folder, _, actor = grant(admin, ["knowledge.propose", "knowledge.context"])
    api = "/api/v1/agent/memories"

    def save(title, **options):
        draft = {"folder_id": folder, "title": title, "content": f"DX7777 {title}"} | options
        proposed = admin.post(api, headers=actor, json=draft).json()
        job = admin.post("/api/v1/manager/agent-memories/" + proposed["id"] + "/approve").json()
        assert wait_job(admin, job["job_id"])["state"] == "succeeded"
        return proposed["id"], job["doc_id"]

    first, a = save("旧版一")
    _, b = save("旧版二")
    _, _, other = grant(admin, ["knowledge.propose"])
    assert (
        admin.post(
            api,
            headers=other,
            json={"folder_id": folder, "title": "他人", "content": "拒绝", "merge_from": [a]},
        ).status_code
        == 409
    )
    save("新版合并", merge_from=[a, b])
    assert len(list(books.glob("*.md"))) == 3
    assert admin.get(api + "/" + first, headers=actor).json()["effective"] == "superseded"
    result = admin.post(CTX, json={"query": "DX7777", "route": "memory"}, headers=actor).json()
    assert "新版合并" in result["context"] and "旧版一" not in result["context"]
