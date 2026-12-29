"""Small, version-independent FTS indexes for navigation and title-only matches."""

from pathlib import Path

from .queries import terms


def install(db):
    db.create_function("rag_words", 1, lambda text: " ".join(terms(text or "")))
    db.create_function("rag_file", 1, lambda path: " ".join(terms(Path(path or "").stem)))
    # Only the publishing connection needs the service tokenizer. Persistent
    # invalidations also work on the cleanup connection and older service builds.
    # Missing entries after an upgrade are filled from live metadata, not vectors.
    db.executescript("""
        CREATE VIRTUAL TABLE IF NOT EXISTS doc_labels USING fts5(title,filename,book,
            tokenize="unicode61 tokenchars '._>-'");
        CREATE VIRTUAL TABLE IF NOT EXISTS heading_labels USING fts5(title,
            tokenize="unicode61 tokenchars '._>-'");
        CREATE INDEX IF NOT EXISTS chunk_order ON chunks(version,doc_id,position);
        CREATE TRIGGER IF NOT EXISTS drop_doc_label AFTER DELETE ON documents BEGIN
            DELETE FROM doc_labels WHERE rowid=old.rowid; END;
        CREATE TRIGGER IF NOT EXISTS drop_heading_label AFTER DELETE ON sections BEGIN
            DELETE FROM heading_labels WHERE rowid=old.rowid; END;
        CREATE TRIGGER IF NOT EXISTS invalidate_doc_label BEFORE UPDATE OF title,relative_path,book_id ON documents
            WHEN old.title IS NOT new.title OR old.relative_path IS NOT new.relative_path OR old.book_id IS NOT new.book_id
            BEGIN DELETE FROM doc_labels WHERE rowid=old.rowid; END;
        CREATE TRIGGER IF NOT EXISTS invalidate_book_labels BEFORE UPDATE OF title ON books
            WHEN old.title IS NOT new.title BEGIN
            DELETE FROM doc_labels WHERE rowid IN (SELECT rowid FROM documents WHERE book_id=old.book_id); END;
        CREATE TEMP TRIGGER fill_heading_label AFTER INSERT ON sections BEGIN
            INSERT INTO heading_labels(rowid,title) VALUES(new.rowid,rag_words(new.title)); END;
    """)
    labels = """INSERT INTO doc_labels(rowid,title,filename,book)
        SELECT d.rowid,rag_words(d.title),rag_file(d.relative_path),rag_words(b.title)
        FROM documents d LEFT JOIN books b ON b.book_id=d.book_id WHERE """
    for change, condition in (
        ("INSERT ON documents", "d.rowid=new.rowid"),
        ("UPDATE OF title,relative_path,book_id ON documents", "d.rowid=new.rowid"),
        ("UPDATE OF title ON books", "d.book_id=new.book_id"),
    ):
        name = change.lower().split()[0] + "_" + change.split()[-1]
        db.execute(f"""CREATE TEMP TRIGGER fill_{name} AFTER {change} BEGIN
            {labels}{condition} AND NOT EXISTS(SELECT 1 FROM doc_labels WHERE rowid=d.rowid); END""")
    # FTS rowids cannot be NULL. Materialize the existing IDs once instead of
    # opening a separate virtual-table cursor for every section at startup.
    with db:
        db.execute(labels + "d.rowid NOT IN (SELECT rowid FROM doc_labels)")
        db.execute("""INSERT INTO heading_labels(rowid,title)
            SELECT s.rowid,rag_words(s.title) FROM sections s
            WHERE s.rowid NOT IN (SELECT rowid FROM heading_labels)""")
