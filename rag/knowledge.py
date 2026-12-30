"""Source governance and searchable, revision-local evidence. No extra model is loaded."""

import json
import re
import time
from datetime import date
from itertools import islice
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from . import entities, facts, native, provenance
from .catalog import encode, uid
from .config import Problem
from .contracts import LibraryID, MemoryKind
from .queries import identifiers, normalize


class Profile(BaseModel, extra="forbid"):
    dependencies: list[LibraryID] = Field(default_factory=list, max_length=32)
    memory_kind: MemoryKind | None = None
    source_type: Literal[
        "document", "specification", "manual", "procedure", "research", "memory", "external"
    ] = "document"
    status: Literal["unverified", "draft", "approved", "retired"] = "unverified"
    authority: int = Field(0, ge=0, le=100)
    project_id: str = Field("", max_length=80)
    subject: str = Field("", max_length=80)
    version: str = Field("", max_length=64)
    effective_from: date | None = None
    effective_until: date | None = None
    supersedes: LibraryID | None = None

    @model_validator(mode="after")
    def valid_range(self):
        if self.effective_from and self.effective_until and self.effective_from > self.effective_until:
            raise ValueError("有效期起止顺序错误。")
        return self


def state(profile, day):
    if profile["status"] == "retired" or (
        profile["effective_until"] and profile["effective_until"] < day
    ):
        return "outdated"
    if profile["effective_from"] and profile["effective_from"] > day:
        return "not_yet_effective"
    return profile["status"]


def profiles(db, ids, day=None, *, allow_missing=False):
    if not ids:
        return {}
    day = day or date.today().isoformat()
    # A change feed may reference many more documents than SQLite's variable limit.
    selected = encode(list(ids))
    rows = db.rows(
        """SELECT d.doc_id,d.revision,d.content,d.deleted_at,d.status,d.folder_id,
        p.profile,p.content AS reviewed,p.stamp FROM documents d
        LEFT JOIN source_profiles p ON p.doc_id=d.doc_id WHERE d.doc_id IN (SELECT value FROM json_each(?))""",
        (selected,),
    )
    stale = provenance.stale(db, day)
    result = {}
    for row in rows:
        data = json.loads(row["profile"]) if row["profile"] else Profile().model_dump(mode="json")
        effective = state(data, day)
        if row["deleted_at"] is not None or not row["folder_id"]:
            effective = "deleted"
        elif (
            row["doc_id"] in stale
            or row["status"] != "ready"
            or row["profile"]
            and row["reviewed"] != row["content"]
        ):
            effective = "needs_review"
        result[row["doc_id"]] = data | {
            "effective": effective,
            "revision": row["revision"],
            "stamp": row["stamp"],
        }
    for row in db.rows(
        """SELECT p.doc_id,r.supersedes,p.profile FROM source_replacements r JOIN source_profiles p ON p.doc_id=r.doc_id
        JOIN documents d ON d.doc_id=p.doc_id JOIN documents old ON old.doc_id=r.supersedes
        WHERE r.supersedes IN (SELECT value FROM json_each(?)) AND d.folder_id=old.folder_id AND d.status='ready'
        AND d.deleted_at IS NULL AND p.content=d.content""",
        (selected,),
    ):
        if row["doc_id"] not in stale and state(json.loads(row["profile"]), day) == "approved":
            result[row["supersedes"]]["effective"] = "superseded"
    if not allow_missing and len(result) != len(set(ids)):
        raise Problem("读取期间来源已改变，请重试。", 409)
    return result


CURRENT = {"approved", "unverified"}


class Sources:
    """Share source decisions only within one context request and publication."""

    def __init__(self, db, body):
        self.db = db
        self.day = body.as_of or date.today().isoformat()
        self.audit = body.context_mode == "audit"
        self.generation = db.search_generation
        self.loaded = {}

    def load(self, rows):
        if self.generation != self.db.search_generation:
            self.generation = self.db.search_generation
            self.loaded.clear()
        missing = {row["doc_id"] for row in rows} - self.loaded.keys()
        if missing:
            self.loaded.update(profiles(self.db, missing, self.day))
        return self.loaded

    def partition(self, rows):
        # Document search and audit still expose retained material. For a
        # normal answer, reserve the shortlist for current sources first.
        states = self.load(rows.values())
        current, historical = {}, {}
        for key, row in rows.items():
            state = states[row["doc_id"]]
            if state["source_type"] == "memory" and state["effective"] != "approved":
                continue
            if state["effective"] in CURRENT:
                current[key] = row
            else:
                historical[key] = row
        return current, historical


def save_profile(db, key, profile, revision, expected):
    with db.transaction() as conn:
        doc = db.one(
            "SELECT folder_id,revision,content FROM documents WHERE doc_id=? AND folder_id IS NOT NULL",
            (key,),
            True,
        )
        current = db.one("SELECT stamp FROM source_profiles WHERE doc_id=?", (key,))
        if (
            not doc["revision"]
            or doc["revision"] != revision
            or (current and current["stamp"]) != expected
        ):
            raise Problem("原文或来源信息已变化，请刷新后再审核。", 409)
        if profile.supersedes:
            parent = db.one("SELECT folder_id FROM documents WHERE doc_id=?", (profile.supersedes,))
            if not parent or parent["folder_id"] != doc["folder_id"]:
                raise Problem("仅可替代同一文件夹内的文档。")
            cycle = db.one(
                """WITH RECURSIVE chain(id) AS (
                SELECT ? UNION SELECT p.supersedes FROM source_replacements p JOIN chain c ON p.doc_id=c.id
                WHERE p.supersedes IS NOT NULL) SELECT 1 FROM chain WHERE id=?""",
                (profile.supersedes, key),
            )
            if cycle:
                raise Problem("替代关系不能形成循环。", 409)
        provenance.bind(conn, key, profile.dependencies)
        data = profile.model_dump(mode="json")
        stamp = uid()
        conn.execute(
            """INSERT INTO source_profiles(doc_id,content,stamp,profile,supersedes) VALUES(?,?,?,?,?)
            ON CONFLICT(doc_id) DO UPDATE SET content=excluded.content, stamp=excluded.stamp,
            profile=excluded.profile,supersedes=excluded.supersedes""",
            (key, doc["content"], stamp, encode(data), profile.supersedes),
        )
        conn.execute(
            "INSERT INTO source_history(doc_id,stamp,revision,profile,created_at) VALUES(?,?,?,?,?)",
            (key, stamp, revision, encode(data), time.time()),
        )
    return profiles(db, [key])[key]


def features(text, dictionary, kinds):
    # Look one past the limit. Unexamined facts may contradict a proposed
    # value, including for a property that never appeared in the first 64.
    claims = facts.extract(text, facts.MAX_FACTS + 1)
    marker = "limited" if len(claims) > facts.MAX_FACTS else "text"
    entries = [("chunk", marker, "{}")]
    for fact in claims[: facts.MAX_FACTS]:
        entries.append(
            ("fact", fact["property"], encode({k: v for k, v in fact.items() if k != "quote"}))
        )
    names, edges = entities.extract(text, "", dictionary)
    entries.extend(("entity", name, "{}") for name in names)
    entries.extend(
        ("edge", edge["subject"], encode({"predicate": edge["predicate"], "object": edge["object"]}))
        for edge in edges
    )
    for stamp in re.findall(r"视频帧 (\d{2}:\d{2}:\d{2}\.\d{3})", text):
        entries.append(("media", "video", encode({"start": stamp})))
    if "图像描述：" in text or "OCR 识别文字：" in text:
        entries.append(("media", "image", "{}"))
    for kind in set(kinds) & {"image", "table", "formula", "code"}:
        entries.append(("media", kind, "{}"))
    for match in islice(facts.TIME.finditer(text), 32):
        entries.append(("media", "subtitle", encode({"start": match[1], "end": match[2]})))
    return entries


def store_features(conn, key, records):
    conn.execute("DELETE FROM knowledge_pending WHERE chunk_id=?", (key,))
    conn.executemany(
        "INSERT INTO knowledge_items(chunk_id,kind,term,data) VALUES(?,?,?,?)",
        ((key, *record) for record in records),
    )


def backfill(service, job):
    db = service.db
    dictionary = entities.vocabulary(service.settings.cfg.retrieval.aliases)
    # Earlier published memory documents had no source profile. Preserve
    # their provenance without promoting a proposal into a formal specification.
    with db.transaction() as conn:
        legacy = conn.execute("""SELECT m.doc_id,d.content,d.revision FROM agent_memories m
            JOIN documents d ON m.doc_id=d.doc_id LEFT JOIN source_profiles p ON p.doc_id=d.doc_id
            WHERE m.state='approved' AND d.status='ready' AND p.doc_id IS NULL""").fetchall()
        for row in legacy:
            stamp = uid()
            meta = Profile(
                source_type="memory", memory_kind="semantic", status="approved"
            ).model_dump_json()
            conn.execute(
                "INSERT INTO source_profiles(doc_id,content,stamp,profile) VALUES(?,?,?,?)",
                (row["doc_id"], row["content"], stamp, meta),
            )
            conn.execute(
                "INSERT INTO source_history VALUES(?,?,?,?,?)",
                (row["doc_id"], stamp, row["revision"], meta, time.time()),
            )
    processed = 0
    last = 0
    while True:
        job.check()
        rows = db.rows(
            """SELECT c.rowid rid,c.chunk_id,c.body,c.block_ids FROM chunks c
            WHERE c.rowid>? AND NOT EXISTS(SELECT 1 FROM knowledge_items i WHERE i.chunk_id=c.chunk_id
             AND i.kind='chunk') ORDER BY c.rowid LIMIT 100""",
            (last,),
        )
        if not rows:
            break
        for row in rows:
            job.check()
            ids = json.loads(row["block_ids"])
            kinds = db.rows(
                "SELECT type FROM blocks WHERE block_id IN (SELECT value FROM json_each(?))",
                (encode(ids),),
            )
            records = features(row["body"], dictionary, [x["type"] for x in kinds])
            with db.transaction() as conn:
                if db.one(
                    """SELECT 1 FROM chunks WHERE chunk_id=? AND NOT EXISTS
                        (SELECT 1 FROM knowledge_items WHERE chunk_id=? AND kind='chunk')""",
                    (row["chunk_id"], row["chunk_id"]),
                ):
                    store_features(conn, row["chunk_id"], records)
                    db.search_changed()
                    processed += 1
            last = row["rid"]
        job("提取知识条目", processed)
    return {"chunks": processed}


def route(body):
    if body.route != "auto":
        return body.route
    q = body.query
    if body.memory_kind:
        return "memory"
    if body.media_kind or body.similar_to:
        return "media"
    if body.entity or "关系图谱" in q:
        return "graph"
    if re.search(r"^(请)?(改写|润色|翻译)(刚才|以下|上面|这段)", q):
        return "skip"
    if re.search(
        r"(当前|现在|实时).{0,16}(剩余空间|打开的项目|在线状态|渲染进度|是否在线|磁盘空间|内存占用)", q
    ):
        return "live"
    if re.search(r"(整个|全部|全库).{0,12}(主题|趋势|知识领域|分布)", q):
        return "global"
    if re.search(r"历史经验|失败经验|复盘记录|长期记忆", q):
        return "memory"
    if re.search(r"截图|图表|字幕时间|视频帧|示意图", q):
        return "media"
    if "支持哪些" in q and not body.properties:
        return "hybrid"
    if body.properties or facts.properties(q):
        return "facts"
    return "hybrid"


def extra_candidates(db, version, scope, body, strategy, requested):
    """Select from authorized published chunks before LIMIT, including possible counterevidence."""
    if strategy not in ("facts", "memory", "media"):
        return [], False
    args = [version, *scope.params]
    if strategy == "facts":
        if not requested:
            return [], False
        cond = "i.kind='fact' AND i.term IN (" + ",".join("?" * len(requested)) + ")"
        args.extend(requested)
    elif strategy == "memory":
        # SearchScope already enforces the memory profile and requested kind.
        cond = "i.kind='chunk'"
    else:
        cond = "i.kind='media'"
        if body.media_kind:
            cond += " AND i.term=?"
            args.append(body.media_kind)
    rows = db.rows(
        f"""SELECT c.chunk_id FROM knowledge_items i JOIN chunks c ON c.chunk_id=i.chunk_id
        JOIN documents d ON d.doc_id=c.doc_id JOIN folders f ON f.id=d.folder_id
        WHERE c.version=? AND {scope.sql} AND {cond}
        GROUP BY c.chunk_id ORDER BY d.updated_at DESC,c.position,c.chunk_id LIMIT 65""",
        args,
    )
    incomplete = False
    if strategy == "facts":
        # CROSS JOIN keeps SQLite on the usually empty pending/limited side.
        # Starting from all chunks in the active version makes every query a scan.
        incomplete = bool(
            db.one(
                f"""SELECT 1 FROM (
               SELECT chunk_id FROM knowledge_pending
               UNION ALL SELECT chunk_id FROM knowledge_items WHERE kind='chunk' AND term='limited'
             ) p CROSS JOIN chunks c ON c.chunk_id=p.chunk_id
             JOIN documents d ON d.doc_id=c.doc_id JOIN folders f ON f.id=d.folder_id
             WHERE c.version=? AND {scope.sql} LIMIT 1""",
                (version, *scope.params),
            )
        )
    return [row["chunk_id"] for row in rows[:64]], len(rows) > 64 or incomplete


def canonical_project(value):
    return facts.project(value) or normalize(value.strip())


def canonical_subject(value):
    return facts.subject(value) or normalize(value.strip())


def scope_of(body):
    return (
        canonical_project(body.project_id) or facts.project(body.query),
        canonical_subject(body.subject) or facts.subject(body.query),
    )


def applicability(actual, target, configured, effective):
    missing = False
    for value, wanted, declared in zip(actual, target, configured, strict=True):
        if value == "*" or (wanted and value and wanted != value) or (declared and value != declared):
            return "out_of_scope"
        if wanted and not value:
            missing = True
    if effective in ("deleted", "outdated", "superseded", "not_yet_effective", "needs_review"):
        return "outdated"
    return "unverified" if missing else "applicable"


def model_names(names):
    # Version numbers and codecs may be the value being specified for a
    # device. They should not override the model inherited from its heading.
    return {
        name
        for name in names
        if re.search("[a-z]", name)
        and re.search("[0-9]", name)
        and not re.fullmatch(r"v?\d+(?:\.\d+)+", name)
        and not any(pattern.fullmatch(name) for pattern in facts.VALUES.values())
    }


def collect(row, profile, target, plan):
    # An unaltered candidate can later be cited. Only reuse text extraction on
    # this request's row, never the authority, effective dates or caller scope.
    if "extracted_facts" not in row:
        row["extracted_facts"] = list(islice(facts.witnesses(row["body"]), facts.MAX_FACTS))
    claims = row["extracted_facts"]
    if not claims:
        return []
    # Resolve the same project and subject for both the check and the returned
    # evidence. Sentence labels take precedence over headings and the profile.
    context = row["doc_title"] + " / " + " / ".join(json.loads(row["path"]))
    # The same rule must apply during candidate comparison and after packing.
    # A previous turn, another sentence, or an adjacent chunk may name a
    # different device even though both contain the requested property.
    if plan.literals:
        heading = context + " / " + Path(row["relative_path"]).stem + " / " + (row["book_title"] or "")
        labels = identifiers(heading)
        models = model_names(plan.literals)
    configured = (canonical_project(profile["project_id"]), canonical_subject(profile["subject"]))
    project = facts.project(context) or configured[0]
    subject = facts.subject(context) or configured[1]
    entries = []
    for fact, clause in claims:
        actual = (fact["project"] or project, fact["subject"] or subject)
        scope = applicability(actual, target, configured, profile["effective"])
        if plan.literals:
            sentence = identifiers(fact["quote"])
            # A model stated beside the value outranks the row label, which
            # in turn outranks a heading. Ambiguous model lists need review.
            if not plan.literals <= labels | sentence:
                scope = "out_of_scope"
            elif models:
                actual_models = (
                    model_names(identifiers(clause)) or model_names(sentence) or model_names(labels)
                )
                if actual_models != models:
                    scope = "out_of_scope"
        entries.append(
            fact
            | {
                "chunk_id": row["chunk_id"],
                "scope": scope,
                "project": actual[0],
                "subject": actual[1],
                # Approval to remember something does not make it a binding specification.
                "verified": profile["effective"] == "approved" and profile["source_type"] != "memory",
                "authority": profile["authority"],
            }
        )
    return entries


def resolve(entries, name):
    if native.core:
        return native.core.resolve(entries, name)
    options = [f for f in entries if f["property"] == name]
    usable = [f for f in options if f["scope"] == "applicable"]
    if not usable:
        for reason in ("unverified", "outdated", "out_of_scope"):
            if any(f["scope"] == reason for f in options):
                return reason, []
        return "missing", []
    if any(len({f[key] for f in usable if f[key]}) > 1 for key in ("project", "subject")):
        return "partial", usable
    # Only an explicitly approved source can override another. Equal authority
    # never breaks a tie by rank, date of import, or number of duplicate files.
    best = max((f["authority"] for f in usable if f["verified"]), default=None)
    selected = [f for f in usable if best is None or f["verified"] and f["authority"] == best]
    values = {f["value"] for f in selected if f["polarity"] == "asserted"}
    denied = {f["value"] for f in selected if f["polarity"] == "negative"}
    unknown = any(f["polarity"] == "explicitly_unknown" for f in selected)
    if len(values) > 1 or values & denied or unknown and values:
        return "conflicting", selected
    if unknown:
        return "explicitly_unknown", selected
    if not values:
        return ("contradicted" if denied else "unverified"), selected
    if any(f["polarity"] == "conditional" for f in selected):
        return "unverified", selected
    return ("supported" if best is not None else "unverified"), selected


def prioritize(claims, requested, previous):
    """Reserve evidence slots for the winning sources of distinct requested fields."""
    decisions = {name: resolve(claims, name) for name in requested}
    fields = {}
    conflicts = []
    for name, (status, selected) in decisions.items():
        witnesses = {}
        for fact in selected:
            key = fact["chunk_id"]
            fields.setdefault(key, set()).add(name)
            if status == "conflicting":
                witnesses.setdefault((fact["value"], fact["polarity"]), key)
        # Even a top-1 request must retain witnesses to competing values.
        conflicts.extend(list(witnesses.values())[:4])

    carried = set(previous)
    eligible = {
        f["chunk_id"]: (f["verified"], f["authority"])
        for f in claims
        if f["scope"] == "applicable" and f["chunk_id"] not in carried
    }
    ranked = sorted(eligible, key=eligible.get, reverse=True)
    # A high-priority duplicate must not crowd out another field. Use the
    # preceding authority and retrieval order to break ties in new coverage.
    remaining = set(requested)
    first = []
    while remaining and ranked:
        key = max(ranked, key=lambda k: len(remaining.intersection(fields.get(k, ()))))
        if remaining.isdisjoint(fields.get(key, ())):
            break
        first.append(key)
        remaining.difference_update(fields[key])
    return decisions, list(dict.fromkeys(first + ranked)), conflicts


def verify(body, groups, evidence, source_map, requested, comparisons, limited, plan):
    target = scope_of(body)
    entries = []
    for group, item in zip(groups, evidence, strict=True):
        profile = source_map[item["doc_id"]]
        item["source"] = {k: v for k, v in profile.items() if k not in ("supersedes", "dependencies")}
        # Suppress any hidden target ID. Cross-folder grants must never be inferred.
        for row in group:
            if row.get("clipped") or row.get("condensed"):
                continue
            entries.extend(
                f | {"citation": item["citation"]} for f in collect(row, profile, target, plan)
            )
    expected = {}
    if requested and re.search(r"是否|是不是|吗|对吗|\bis\b", body.query, re.IGNORECASE):
        for fact in facts.extract(body.query):
            if fact["value"] is not None:
                expected.setdefault(fact["property"], set()).add(fact["value"])
    checks = []
    for name in requested:
        status, selected = resolve(entries, name)
        all_status, all_selected = comparisons.get(name, ("missing", []))
        if status == "missing" and all_status in ("out_of_scope", "outdated"):
            status = all_status
        elif all_status == "partial":
            status = "partial"
        elif all_status == "conflicting" and status != "conflicting":
            status = "conflicting"
        elif status not in ("conflicting", "explicitly_unknown"):
            included = {(e["value"], e["polarity"], e["authority"], e["verified"]) for e in selected}
            if limited or any(
                (e["value"], e["polarity"], e["authority"], e["verified"]) not in included
                for e in all_selected
            ):
                status = "partial"
        asserted = [v for v in selected if v["polarity"] == "asserted"]
        refs = sorted({f["citation"] for f in selected})
        value = asserted[0]["value"] if asserted and status == "supported" else None
        if value is not None and name in expected and value not in expected[name]:
            status, value = "contradicted", None
        checks.append(
            {
                "property": name,
                "status": status,
                "value": value,
                "unit": asserted[0]["unit"] if value is not None else None,
                "citations": refs,
                "verified": bool(value is not None),
                "limited": limited,
            }
        )
    return entries, checks
