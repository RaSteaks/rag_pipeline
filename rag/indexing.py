"""Publish vectors first, then atomically switch the visible SQLite revision."""

import json
import shutil
import sys
import threading
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from . import chunking, entities, knowledge, provenance
from .catalog import encode, section_ring, uid
from .config import Problem
from .inference import fingerprint
from .jobs import Cancelled
from .llama import Client, digest, document_prefix
from .parsing import notes, parse_file
from .queries import terms

PURGE_WINDOW = 100


def signature(path):
    stat = path.stat()
    return f"{stat.st_size}:{stat.st_mtime_ns}"


def change_time(path) -> int | None:
    """A change marker, or None when the caller must compare file contents."""
    if sys.platform != "win32":
        return path.stat().st_ctime_ns

    # Windows stat().st_ctime may be the creation time. FILE_BASIC_INFO has
    # four 64-bit times (ChangeTime last), then attributes and alignment padding.
    import ctypes
    import msvcrt

    info = (ctypes.c_int64 * 5)()
    try:
        with path.open("rb") as file:
            handle = ctypes.c_void_p(msvcrt.get_osfhandle(file.fileno()))
            ok = ctypes.windll.kernel32.GetFileInformationByHandleEx(
                handle, 0, info, ctypes.sizeof(info)
            )
    except OSError:
        # A locked file must follow the normal per-file read/retry path.
        return None
    # Distinguish native 100 ns ticks from old catalogues' creation timestamps.
    return -info[3] if ok and info[3] > 0 else None


class Index:
    def __init__(self, settings, db, models):
        self.settings = settings
        self.db = db
        self.models = models
        self.scheduler = None
        self.publish = threading.RLock()
        self.parsing = {}
        self.chroma_lock = threading.Lock()
        self.chroma = None
        # Compare vectors and catalogue once per start, and again after a failed query.
        self.suspect = True
        self.swept = False

    def collection(self, version, create=False):
        """A lost collection must be noticed, not silently replaced by an empty one."""
        with self.chroma_lock:
            if self.chroma is None:
                import chromadb
                from chromadb.config import Settings

                self.chroma = chromadb.PersistentClient(
                    path=str(self.settings.data / "vectors"),
                    settings=Settings(anonymized_telemetry=False),
                )
            from chromadb.errors import ChromaError

            try:
                return self.chroma.get_collection("rag-" + version, embedding_function=None)
            except (ChromaError, ValueError):
                self.suspect = True
                if not create:
                    raise
            return self.chroma.create_collection(
                "rag-" + version, metadata={"hnsw:space": "cosine"}, embedding_function=None
            )

    def identity(self, model, target, prefix=None):
        if prefix is None:
            prefix = document_prefix(self.settings, model.name)
        return digest(
            [model.spec["model_id"], model.profile["n_embd"], target, chunking.VERSION, prefix]
        )

    def outline(self, id):
        # Read both lists from the same published revision, then decode outside the lock.
        with self.db.lock:
            items = self.db.rows("SELECT * FROM sections WHERE doc_id=? ORDER BY position", (id,))
            blocks = self.db.rows(
                """SELECT b.*,m.attributes FROM sections s JOIN blocks b ON b.section_id=s.section_id
                   LEFT JOIN block_meta m ON m.block_id=b.block_id
                   WHERE s.doc_id=? ORDER BY s.position,b.position""",
                (id,),
            )
        by_id = {s["section_id"]: s for s in items}
        for s in items:
            s["path"] = json.loads(s["path"])
            s["blocks"] = []
        for b in blocks:
            if attributes := b.pop("attributes"):
                b.update(json.loads(attributes))
            by_id[b["section_id"]]["blocks"].append(b)
        return items

    def plan(self, target=None, estimate=True):
        embed = self.models.for_build()
        reranker = self.models.clients.get("reranker") if self.settings.cfg.reranker.enabled else None
        plan = chunking.limits(embed, reranker, target)
        active = self.db.active()
        if target is None and active and active["target_tokens"] <= plan["hard_max_tokens"]:
            plan["target_tokens"] = active["target_tokens"]
        changes = []
        if not active:
            changes.append("尚未建立向量索引")
        elif embed and json.loads(active["spec"])["model_id"] != embed.spec["model_id"]:
            changes.append("向量模型已更换")
        if active and active["target_tokens"] != plan["target_tokens"]:
            changes.append("切片长度已变更")
        if (
            active
            and embed
            and not changes
            and active["version"] != self.identity(embed, active["target_tokens"])
        ):
            changes.append("向量维度、文档前缀或切片规则已更新")
        counts = self.db.one(
            """SELECT count(*) docs, count(*) FILTER (WHERE d.revision IS NULL OR d.status='failed') pending
               FROM documents d JOIN folders f ON f.id=d.folder_id WHERE f.enabled"""
        )
        docs = counts["docs"]
        pending = counts["pending"]
        ready = bool(embed and plan["hard_max_tokens"] >= 16)
        estimated = None
        method = None
        if not active or changes:
            pending = docs
        if (
            ready
            and estimate
            and plan["min_tokens"] <= plan["target_tokens"] <= plan["hard_max_tokens"]
        ):
            if not changes:
                estimated = self.db.count(
                    "chunks c JOIN documents d ON d.doc_id=c.doc_id JOIN folders f ON f.id=d.folder_id",
                    "f.enabled AND c.version=?",
                    (active["version"],),
                )
                method = "exact"
            else:
                # Bound planning latency even when a single document is a whole book.
                visible = """ FROM blocks b JOIN sections s ON s.section_id=b.section_id
                    JOIN documents d ON d.doc_id=s.doc_id JOIN folders f ON f.id=d.folder_id
                    WHERE f.enabled"""
                sample = self.db.rows(
                    "SELECT f.id,substr(b.markdown,1,2048) body"
                    + visible
                    + " ORDER BY b.rowid LIMIT 16"
                )
                stats = self.db.one(
                    "SELECT coalesce(sum(length(b.markdown)),0) chars,count(DISTINCT s.section_id) sections"
                    + visible
                )
                try:
                    tokens = 0
                    for row in sample:
                        self.check_embedding(row["id"])
                        tokens += embed.count(document_prefix(self.settings, embed.name) + row["body"])
                    chars = sum(len(row["body"]) for row in sample)
                    estimated = max(
                        stats["sections"],
                        round(tokens * stats["chars"] / max(1, chars) / plan["target_tokens"]),
                    )
                    method = "sampled"
                except Problem:
                    ready = False
        plan.update(
            ready=ready,
            reason=None if ready else "请先加载向量模型并检查可用上下文。",
            model_name=embed.name if embed else "",
            documents=docs,
            pending_documents=pending,
            estimated_chunks=estimated,
            estimate_method=method,
            estimating=False,
            needs_rebuild=bool(changes),
            changes=changes,
        )
        return plan

    def target(self, target=None):
        plan = self.plan(target, estimate=False)
        if not plan["ready"]:
            raise Problem(plan["reason"], 503)
        if not plan["min_tokens"] <= plan["target_tokens"] <= plan["hard_max_tokens"]:
            raise Problem("切片长度超出模型可用范围，请调整后重试。")
        return plan["target_tokens"]

    def check_embedding(self, folder_id=None):
        if not self.settings.cfg.embedding.enabled:
            raise Problem("Embedding 已停用，请先启用模型。", 409)
        if folder_id and not self.db.count("folders", "id=? AND enabled", (folder_id,)):
            raise Problem("文件夹已停用或移除。", 409)

    def split(self, doc, outline, model, target, job=None, *, spec=None, reused=None):
        context = json.loads(doc["prefix"]) if doc.get("prefix") else None
        # A historical collection retains its original input contract when
        # repaired, reactivated or extended after a configuration change.
        if spec is None:
            spec = {
                "chunk_version": chunking.VERSION,
                "document_prefix": document_prefix(self.settings, getattr(model, "name", "")),
            }
        prefix = spec.get("document_prefix", "")
        prefetched = {}
        if model and getattr(model, "batch_tokenize", False):
            # Heading paths are known before the sequential packing decisions.
            # Do not pre-tokenize paragraphs that may never be sent individually.
            headings = dict.fromkeys(
                " / ".join(s["path"]) + "\n\n"
                for s in chunking.searchable(outline, context)
                if not reused or s["section_id"] not in reused
            )
            inputs = [h for h in headings if len(h) <= target * 16]

            def check():
                if job:
                    job.check()
                self.check_embedding(doc["folder_id"])

            for pos in range(0, len(inputs), 32):
                batch = inputs[pos : pos + 32]
                lengths = model.count_many([prefix + h for h in batch], check=check)
                prefetched.update(zip(batch, lengths, strict=True))

        # Fitting and emitting a slice often count the same text. Keep only recent
        # exact inputs, local to this document and tokenizer (counts are not additive).
        @lru_cache(maxsize=16)
        def tokens(text):
            # Tokenization itself may send text to an external service.
            self.check_embedding(doc["folder_id"])
            return model.count(prefix + text)

        def count(text):
            if job:
                job.check()
            if text in prefetched:
                return prefetched[text]
            return tokens(text) if model else len(text)

        return chunking.chunk(
            outline, count, target, context, adaptive=spec.get("chunk_version", 4) >= 5, reused=reused
        )

    def stage(self, doc, outline, model, version, target, job):
        job.check()
        spec = None
        reused, previous = {}, {}
        if model:
            spec = json.loads(
                self.db.one("SELECT spec FROM versions WHERE version=?", (version,), True)["spec"]
            )
            if doc.get("previous_revision"):
                reused, previous = self.reusable(doc, outline, version)
        chunks = self.split(doc, outline, model, target, job, spec=spec, reused=reused)
        if not chunks:
            raise Problem("未生成有效切片，请检查源文件。")
        vocabulary = entities.vocabulary(self.settings.cfg.retrieval.aliases)
        visuals = {
            b["block_id"]: b["visual"]
            for section in outline
            for b in section["blocks"]
            if "visual" in b
        }
        kinds = {b["block_id"]: b["type"] for section in outline for b in section["blocks"]}
        for c in chunks:
            job.check()
            c["features"] = knowledge.features(
                c["body"], vocabulary, [kinds.get(k) for k in c["block_ids"]]
            )
            c["features"].extend(
                ("visual", "rgb", encode(visuals[k])) for k in c["block_ids"] if k in visuals
            )
            c["chunk_id"] = digest([version, doc["doc_id"], doc["revision"], c["index"]])
        if model:
            collection = self.collection(version, create=True)
            size = self.settings.cfg.embedding.batch_size
            staged = []
            try:
                for i in range(0, len(chunks), size):
                    job.check()
                    self.check_embedding(doc["folder_id"])
                    batch = chunks[i : i + size]
                    keys = [previous.get(fingerprint(c["text"])) if previous else None for c in batch]
                    ids = list(dict.fromkeys(key for key in keys if key))
                    available = {}
                    if ids:
                        result = collection.get(ids=ids, include=["embeddings"])
                        found = result["embeddings"]
                        if found is not None and len(found) == len(result["ids"]):
                            available = dict(zip(result["ids"], found))
                    # A partial read is normal after a repair or collection loss.
                    # Generate only missing inputs, then publish all under fresh IDs.
                    texts = [
                        spec.get("document_prefix", "") + c["text"]
                        for c, key in zip(batch, keys)
                        if key not in available
                    ]
                    generated = []
                    if texts:
                        job.check()
                        self.check_embedding(doc["folder_id"])
                        if self.scheduler:
                            self.scheduler.background_turn(job)
                        generated = model.embed(texts)
                    if len(generated) != len(texts):
                        raise Problem("向量数量不完整，请检查模型。", 503)
                    new = iter(generated)
                    vectors = [
                        list(map(float, available[k])) if k in available else next(new) for k in keys
                    ]
                    ids = [c["chunk_id"] for c in batch]
                    staged.extend(ids)
                    collection.upsert(
                        ids=ids,
                        embeddings=vectors,
                        metadatas=[
                            {
                                "source": str(Path(doc["root"]) / doc["relative_path"]),
                                "folder_id": doc["folder_id"],
                                "doc_id": doc["doc_id"],
                                "section_id": c["section_id"],
                            }
                            for c in batch
                        ],
                    )
                    self.models.inference.record(
                        embedded=len(texts), vectors_reused=len(batch) - len(texts)
                    )
            except Exception:
                # A late failed batch must not crowd out published hits in Chroma.
                self.discard(version, staged)
                raise
        return chunks

    def reusable(self, doc, outline, version):
        """Reuse only published slices from this document and identical input format."""
        old = self.db.rows(
            """SELECT section_id,chunk_id,text,body,tokens,page_start,block_ids FROM chunks
               WHERE version=? AND doc_id=? AND revision=? ORDER BY position""",
            (version, doc["doc_id"], doc["previous_revision"]),
        )
        if not old:
            return {}, {}
        vectors = {fingerprint(c["text"]): c["chunk_id"] for c in old}
        by_section = defaultdict(list)
        for c in old:
            by_section[c["section_id"]].append(c)
        context = json.loads(doc["prefix"]) if doc["prefix"] else None

        def signature(section):
            # Block IDs are publication-local. The text, page mapping and
            # navigation flags determine whether cuts and citations are reusable.
            return digest(
                [
                    section["path"],
                    [
                        [
                            b.get(k)
                            for k in (
                                "type",
                                "markdown",
                                "page",
                                "row_pages",
                                "caption",
                                "navigation_only",
                            )
                        ]
                        for b in section["blocks"]
                    ],
                ]
            )

        prior = {signature(s): s for s in chunking.searchable(self.outline(doc["doc_id"]), context)}
        reused = {}
        for section in chunking.searchable(outline, context):
            before = prior.get(signature(section))
            if not before or before["section_id"] not in by_section:
                continue
            ids = {
                a["block_id"]: b["block_id"]
                for a, b in zip(before["blocks"], section["blocks"], strict=True)
            }
            reused[section["section_id"]] = [
                c
                | {
                    "section_id": section["section_id"],
                    "block_ids": [ids[i] for i in json.loads(c["block_ids"])],
                }
                for c in by_section[before["section_id"]]
            ]
        self.models.inference.record(sections_reused=len(reused))
        return reused, vectors

    def store(self, db, doc, version, chunks):
        args = (version, doc["doc_id"])
        old = [
            r[0] for r in db.execute("SELECT chunk_id FROM chunks WHERE version=? AND doc_id=?", args)
        ]
        db.execute("DELETE FROM chunks WHERE version=? AND doc_id=?", args)
        for c in chunks:
            row = db.execute(
                "INSERT INTO chunks VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (
                    c["chunk_id"],
                    version,
                    doc["doc_id"],
                    doc["revision"],
                    c["section_id"],
                    encode(c["block_ids"]),
                    c["page_start"],
                    c["index"],
                    c["text"],
                    c["body"],
                    c["tokens"],
                ),
            )
            knowledge.store_features(db, c["chunk_id"], c["features"])
            db.execute(
                "INSERT INTO keywords(rowid,terms) VALUES(?,?)",
                (row.lastrowid, " ".join(terms(c["text"]))),
            )
        return set(old) - {c["chunk_id"] for c in chunks}

    def discard(self, version, ids, *, strict=False):
        if version != "keyword" and ids:
            from chromadb.errors import ChromaError, NotFoundError

            try:
                collection = self.collection(version)
                ids = list(ids)
                for i in range(0, len(ids), 1000):
                    collection.delete(ids=ids[i : i + 1000])
            except (ChromaError, OSError, RuntimeError, ValueError) as exc:
                if strict:
                    # A missing collection has no vectors left to purge.
                    if isinstance(exc, NotFoundError):
                        return
                    raise
                self.db.log("清理旧向量失败，检索已过滤旧记录。请检查磁盘后重建。", "WARNING")

    def fail(self, doc, exc):
        error = (
            str(exc)
            if isinstance(exc, Problem)
            else f"处理失败（{type(exc).__name__}），请检查文件和模型。"
        )
        now = time.time()
        changed = self.db.write(
            """UPDATE documents SET status='failed',error=?,updated_at=?,retries=retries+1,retry_at=?
                         WHERE doc_id=? AND deleted_at IS NULL""",
            (error, now, now + min(3600, 5 * 2 ** min(doc["retries"], 10)), doc["doc_id"]),
        )
        # The folder may have been removed while this file was being processed.
        if changed:
            self.db.log(f"{doc['relative_path']} {error}", "ERROR")
        return error

    def ingest(self, doc, job, force=False):
        id = doc["doc_id"]

        def reserve(cache):
            # Protect a reused cache from removal before the new row references it.
            with self.publish:
                self.parsing[id] = cache

        def status(value):
            return self.db.write(
                "UPDATE documents SET status=? WHERE doc_id=? AND folder_id IS NOT NULL", (value, id)
            )

        def attached():
            return self.db.count("documents", "doc_id=? AND folder_id IS NOT NULL", (id,))

        folder = self.db.one("SELECT enabled FROM folders WHERE id=?", (doc["folder_id"],))
        if not folder:
            return 0
        if not folder["enabled"]:
            raise Problem("文件夹已停用或移除。", 409)
        path = Path(doc["root"]) / doc["relative_path"]
        if path.resolve() != path or not path.is_file():
            raise Problem("文件不存在或路径已改变，请重新扫描。", 404)
        before = signature(path)
        changed = change_time(path)
        staged = []
        try:
            if not status("parsing"):
                return 0
            content, cache, engine, pages, outline = parse_file(
                path, self.settings, job, force, reserve=reserve
            )
            for s in outline:
                s["size"] = sum(len(b["markdown"]) for b in s["blocks"] if b["type"] != "heading")
            ring = section_ring(outline)
            prefix = encode([doc["book_title"], doc["title"]]) if doc.get("book_id") else None
            previous = doc["revision"] if not force and doc["prefix"] == prefix else None
            doc = doc | {"previous_revision": previous, "revision": uid(), "prefix": prefix}
            while True:
                if not status("chunking"):
                    return 0
                active = self.db.active()
                version = active["version"] if active else "keyword"
                model = self.models.use("embedding") if active else None
                if active and not model and not self.models.silent():
                    raise Problem("向量模型不可用，稍后将自动重试。", 503)
                if model and not status("embedding"):
                    return 0
                chunks = self.stage(
                    doc, outline, model, version, active["target_tokens"] if model else 1000, job
                )
                staged = [c["chunk_id"] for c in chunks] if model else []
                with self.publish:
                    if version != self.db.version() or (
                        not model and active and not self.models.silent()
                    ):
                        self.discard(version, staged)
                        staged = []
                        continue
                    if before != signature(path):
                        raise Problem("文件仍在写入，稍后将自动重试。")
                    if not (self.settings.data / "parsed" / cache / "blocks.json").is_file():
                        raise Problem("解析结果已被清理，稍后将自动重试。")
                    job.check()
                    with self.db.transaction() as db:
                        # Folder removal bypasses publish and leaves a detached row.
                        if not attached():
                            return 0
                        db.execute("DELETE FROM sections WHERE doc_id=?", (id,))
                        for i, s in enumerate(outline):
                            db.execute(
                                "INSERT INTO sections VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                                (
                                    s["section_id"],
                                    id,
                                    i,
                                    s["title"],
                                    s["level"],
                                    s["parent_id"],
                                    encode(s["path"]),
                                    s["page_start"],
                                    s["page_end"],
                                    s["synthetic"],
                                    s["size"],
                                ),
                            )
                            db.executemany(
                                "INSERT INTO blocks VALUES(?,?,?,?,?,?)",
                                [
                                    (
                                        b["block_id"],
                                        s["section_id"],
                                        j,
                                        b["type"],
                                        b["markdown"],
                                        b["page"],
                                    )
                                    for j, b in enumerate(s["blocks"])
                                ],
                            )
                            for b in s["blocks"]:
                                attrs = {
                                    key: b[key]
                                    for key in ("row_pages", "caption", "navigation_only", "visual")
                                    if key in b
                                }
                                if attrs:
                                    db.execute(
                                        "INSERT INTO block_meta VALUES(?,?)",
                                        (b["block_id"], encode(attrs)),
                                    )
                        # save_memory can temporarily stop the only model for
                        # this version. Keep keyword hits, but force re-embedding
                        # before a rollback or later activation.
                        published = doc if model or not active else doc | {"revision": "deferred"}
                        before_facts = (
                            provenance.fact_values(db, id, version) if doc.get("content") else None
                        )
                        old = self.store(db, published, version, chunks)
                        db.execute(
                            """UPDATE documents SET status='ready',title=?,content=?,changed=?,cache=?,
                            engine=?,pages=?,signature=?,ring=?,prefix=?,
                            revision=?,updated_at=?,retries=0,retry_at=0,error=?,deleted_at=NULL,purge_at=NULL
                            WHERE doc_id=?""",
                            (
                                doc["title"]
                                if prefix
                                else outline[0]["blocks"][0].get("document_title", path.stem),
                                content,
                                changed,
                                cache,
                                engine,
                                pages,
                                before,
                                encode(ring),
                                prefix,
                                doc["revision"],
                                time.time(),
                                notes(self.settings.data, cache),
                                id,
                            ),
                        )
                        if before_facts is not None:
                            provenance.changed_values(db, id, version, before_facts)
                    staged = []
                    self.discard(version, old)
                    if doc["cache"] != cache:
                        self.forget(doc["cache"])
                    return len(chunks)
        except Exception as exc:
            if isinstance(exc, Cancelled) or job.stop.is_set():
                status("queued")
                raise Cancelled from exc
            if not attached():
                return 0
            raise Problem(self.fail(doc, exc), 503) from exc
        finally:
            if staged:
                self.discard(version, staged)
            with self.publish:
                cache = self.parsing.pop(id, None)
                # The worker may have finished while this parse was still in use.
                if cache and not attached():
                    self.forget(cache)

    def purge(self, doc_ids):
        """Synchronously remove documents that are no longer in scope."""
        if isinstance(doc_ids, str):
            doc_ids = [doc_ids]
        for i in range(0, len(doc_ids), PURGE_WINDOW):
            for batch in self.purge_batches(doc_ids[i : i + PURGE_WINDOW]):
                self.purge_batch(batch)

    def purge_batches(self, ids=None):
        """Bound both SQL parameter counts and time spent in each cascade.

        A long document stays in one transaction even if it exceeds the target.
        """
        where = "folder_id IS NULL" if ids is None else f"doc_id IN ({','.join('?' * len(ids))})"
        rows = self.db.rows(
            f"""SELECT d.doc_id,(SELECT count(*) FROM chunks c WHERE c.doc_id=d.doc_id) size
                FROM documents d WHERE {where} LIMIT {PURGE_WINDOW}""",
            ids or (),
        )
        batches = []
        batch = []
        size = 0
        for row in rows:
            batch.append(row["doc_id"])
            size += row["size"]
            if size >= 500:
                batches.append(batch)
                batch = []
                size = 0
        if batch:
            batches.append(batch)
        return batches

    def purge_batch(self, ids, *, writer=None):
        marks = ",".join("?" * len(ids))
        with self.publish:
            docs = self.db.rows(f"SELECT cache,book_id FROM documents WHERE doc_id IN ({marks})", ids)
            caches = [doc["cache"] for doc in docs]
            vectors = defaultdict(list)
            for row in self.db.rows(
                f"SELECT version,chunk_id FROM chunks WHERE doc_id IN ({marks}) AND version<>'keyword'",
                ids,
            ):
                vectors[row["version"]].append(row["chunk_id"])
            if writer is not None:
                # Detached rows are invisible. Free disk space first and retain the rows
                # as retry records until background vector deletion succeeds.
                self.forget(*caches, excluding=ids)
                for version, chunks in vectors.items():
                    self.discard(version, chunks, strict=True)
            with writer or self.db.transaction() as db:
                db.execute(f"DELETE FROM documents WHERE doc_id IN ({marks})", ids)
                db.executemany(
                    """DELETE FROM books WHERE book_id=? AND NOT EXISTS
                       (SELECT 1 FROM documents WHERE book_id=books.book_id)""",
                    [(book,) for book in {d["book_id"] for d in docs if d["book_id"]}],
                )
            if writer is None:
                # A failed synchronous delete leaves a readable document in the catalogue.
                # Its assets and searchable vectors must survive a rollback too.
                self.forget(*caches)
                for version, chunks in vectors.items():
                    self.discard(version, chunks)

    def forget(self, *caches, excluding=()):
        """Keep caches used by any document outside the batch or by an in-flight parse."""
        unused = {cache for cache in caches if cache} - set(self.parsing.values())
        if not unused:
            return
        marks = ",".join("?" * len(unused))
        sql = f"SELECT DISTINCT cache FROM documents WHERE cache IN ({marks})"
        if excluding:
            sql += f" AND doc_id NOT IN ({','.join('?' * len(excluding))})"
        used = self.db.rows(sql, [*unused, *excluding])
        for cache in unused - {r["cache"] for r in used}:
            # A locked cache must not block later batches. sweep() retries stale leftovers.
            shutil.rmtree(self.settings.data / "parsed" / cache, ignore_errors=True)

    def sweep(self):
        """Remove stale caches left by failed parses or incomplete cleanup."""
        root = self.settings.data / "parsed"
        used = {row["cache"] for row in self.db.rows("SELECT DISTINCT cache FROM documents")}
        for path in root.iterdir() if root.is_dir() else []:
            try:
                if path.name not in used and path.stat().st_mtime < time.time() - 7 * 86400:
                    shutil.rmtree(path, ignore_errors=True)
            except FileNotFoundError:
                # Background cleanup may already have removed this directory.
                continue

    def verify(self, version):
        """Make the vectors match the catalogue. Only call while nothing else is staging."""
        # Consume the Chroma IDs as we stream SQLite rows. Each chunk ID is
        # unique, so the remainder is exactly the set of unpublished vectors.
        unmatched = set(self.collection(version, create=True).get(include=[])["ids"])
        lost = set()
        with self.db.transaction() as db:
            for chunk_id, doc_id in db.execute(
                "SELECT chunk_id,doc_id FROM chunks WHERE version=? AND revision<>'deferred'",
                (version,),
            ):
                if chunk_id in unmatched:
                    unmatched.remove(chunk_id)
                else:
                    lost.add(doc_id)
        # A folder can be detached while either store is being read.
        missing = 0
        for doc in lost:
            if self.db.write(
                """UPDATE chunks SET revision='deferred' WHERE version=? AND doc_id=? AND EXISTS
                   (SELECT 1 FROM documents WHERE doc_id=? AND folder_id IS NOT NULL)""",
                (version, doc, doc),
            ):
                missing += 1
        if missing:
            self.db.log(f"{missing} 份文档缺少向量，正在重新生成。", "WARNING")
        self.discard(version, unmatched)

    def missing(self, version, due=False):
        return self.db.rows(
            """SELECT d.*,f.path root FROM documents d JOIN folders f ON f.id=d.folder_id
            WHERE f.enabled AND d.revision IS NOT NULL AND (NOT ? OR d.retry_at<=?) AND NOT EXISTS(SELECT 1
            FROM chunks c WHERE c.doc_id=d.doc_id AND c.version=? AND c.revision=d.revision)""",
            (due, time.time(), version),
        )

    def repair(self, job):
        """Bring the active index up to date after a crash or a time without embeddings.

        The caller holds the scan lock, so no file is being ingested meanwhile.
        """
        if not self.swept:
            self.swept = True
            self.sweep()
        active = self.db.active()
        model = self.models.use("embedding")
        if not active or not model or not self.models.lock.acquire(False):
            return
        try:
            if self.db.version() != active["version"] or model is not self.models.use("embedding"):
                return
            if self.suspect:
                self.verify(active["version"])
                self.suspect = False
            if self.missing(active["version"], due=True):
                self.reconcile(job, model, active["version"], active["target_tokens"], due=True)
        except Problem:
            # The document carries the reason and its own retry time.
            return
        finally:
            self.models.lock.release()

    def reconcile(self, job, model, version, target, due=False):
        # Ingest publishes to the active version even during a build. Catch up
        # the shadow collection until a final check under the publication lock
        # sees no changed revisions, including moves, additions and deletions.
        while True:
            with self.publish:
                self.check_embedding()
                pending = self.missing(version, due)
                if not pending:
                    job.check()
                    if self.db.version() == version:
                        return {"version": version}
                    with self.db.lock:
                        with self.db.transaction() as db:
                            db.execute("UPDATE versions SET state='ready' WHERE state='active'")
                            db.execute(
                                "UPDATE versions SET state='active',activated_at=? WHERE version=?",
                                (time.time(), version),
                            )
                            self.models.record(db, "embedding", model)
                            if model is self.models.clients.get("candidate"):
                                db.execute("DELETE FROM profiles WHERE role='candidate'")
                            db.execute("DELETE FROM chunks WHERE version='keyword'")
                        if model is self.models.clients.get("candidate"):
                            self.models.swap("candidate", None)
                        old = self.models.swap("embedding", model)
                    if old and old is not model:
                        old.close()
                    return {"version": version}
            for i, doc in enumerate(pending):
                job("构建向量索引", i, len(pending), doc["relative_path"])
                try:
                    outline = self.outline(doc["doc_id"])
                    if not outline:
                        continue
                    chunks = self.stage(doc, outline, model, version, target, job)
                except Exception as exc:
                    if isinstance(exc, Cancelled) or job.stop.is_set():
                        raise Cancelled from exc
                    # The folder may have been disabled after the pending list was read.
                    if not self.db.count("folders", "id=? AND enabled", (doc["folder_id"],)):
                        continue
                    self.check_embedding()
                    raise Problem(self.fail(doc, exc), 503) from exc
                with self.publish:
                    with self.db.transaction() as db:
                        # Detaching a folder clears the revision without taking publish.
                        if self.db.count(
                            "documents", "doc_id=? AND revision=?", (doc["doc_id"], doc["revision"])
                        ):
                            old = self.store(db, doc, version, chunks)
                            if (
                                doc["status"] == "failed"
                                and (Path(doc["root"]) / doc["relative_path"]).is_file()
                            ):
                                db.execute(
                                    """UPDATE documents SET status='ready',retries=0,retry_at=0,error=NULL
                                              WHERE doc_id=? AND status='failed' AND signature=?""",
                                    (
                                        doc["doc_id"],
                                        signature(Path(doc["root"]) / doc["relative_path"]),
                                    ),
                                )
                        else:
                            old = [c["chunk_id"] for c in chunks]
                    self.discard(version, old)
                job("构建向量索引", i + 1, len(pending))

    def build(self, job, target=None, strategy="keep_search", version=None):
        with self.models.lock:
            self.check_embedding()
            clients = self.models.clients
            old = clients.get("embedding")
            active = self.db.active()
            activating = version is not None
            if version:
                if self.models.paused:
                    raise Problem("请先完成或放弃当前的模型更换。", 409)
                row = self.db.one(
                    "SELECT * FROM versions WHERE version=? AND state='ready'", (version,), True
                )
                spec = json.loads(row["spec"])
                target = row["target_tokens"]
                model = old

                def fits(client):
                    return (
                        client.spec["model_id"] == spec["model_id"]
                        and client.profile["n_embd"] == row["dimension"]
                        and client.profile["max_input_tokens"] >= target
                    )

                if not old or not self.models.alive(old) or not fits(old):
                    model = Client(self.settings, spec)
                    try:
                        model.launch(job)
                        if not fits(model):
                            raise Problem("模型的维度或上下文与该索引不符，请重建索引。")
                    except Exception:
                        model.close()
                        raise
            else:
                target = self.target(target)
                model = self.models.for_build()
                if not model:
                    raise Problem("向量模型暂不可用。", 503)
                prefix = document_prefix(self.settings, model.name)
                spec = model.spec | {"document_prefix": prefix, "chunk_version": chunking.VERSION}
                version = self.identity(model, target, prefix)
                if active and active["version"] == version:
                    raise Problem("当前索引已使用此模型和切片参数。", 409)
                self.db.write(
                    """INSERT INTO versions VALUES(?,'building',?,?,?,?,NULL,?)
                  ON CONFLICT(version) DO UPDATE SET state='building',spec=excluded.spec""",
                    (version, model.name, model.profile["n_embd"], target, time.time(), encode(spec)),
                )
            self.db.write("UPDATE versions SET state='building' WHERE version=?", (version,))
            # A low-memory selection has already stopped the old model.
            self.models.paused = self.models.paused or strategy == "save_memory"
            if self.models.paused and old and old is not model:
                self.models.replace("embedding", None)
            try:
                with self.publish:
                    self.verify(version)
                return self.reconcile(job, model, version, target)
            except Exception:
                self.db.write(
                    "UPDATE versions SET state=? WHERE version=?",
                    ("ready" if activating else "failed", version),
                )
                if model not in clients.values():
                    model.close()
                if self.models.paused and model is clients.get("candidate") and active:
                    # Release the candidate before relaunching the previous model.
                    self.models.drop("candidate")
                raise
            finally:
                self.models.paused = False

    def delete(self, version):
        with self.models.lock, self.publish:
            row = self.db.one("SELECT state FROM versions WHERE version=?", (version,), True)
            if row["state"] not in ("ready", "failed"):
                raise Problem("不能删除当前或构建中的索引。", 409)
            self.collection(version, create=True)
            self.chroma.delete_collection("rag-" + version)
            with self.db.transaction() as db:
                db.execute("DELETE FROM chunks WHERE version=?", (version,))
                db.execute("DELETE FROM versions WHERE version=?", (version,))
