"""OFFLINE TASK: embeds data/wiki/docs.jsonl and adds it to the vector DB with
metadata kind="wiki" (script chunks and plot paragraphs are not touched).

    PYTHONPATH=src python -m wiki.add_to_db --dry-run     # counts, no API calls
    PYTHONPATH=src python -m wiki.add_to_db

Embeddings are cached by text (batches of 100), so a run stopped by the quota
resumes where it was. Idempotent: previous kind="wiki" documents are replaced.
"""
import argparse
import json
from pathlib import Path

from spanish_align.config import CACHE_DIR, EMBED_BATCH_LIMIT

from .build_characters import OUT

DOC_FILES = ("docs.jsonl", "docs_es.jsonl")      # English and Spanish articles

KIND = "wiki"
EMBEDDING_CACHE = CACHE_DIR / "embeddings.json"
BATCH = 200


def metadata(d: dict) -> dict:
    return {"kind": KIND, "lang": d.get("lang", "en"),
            "character": d["character"], "character_id": d["character_id"],
            "section": d["section"], "wiki_url": d["wiki_url"],
            "source": "Wikipedia (CC BY-SA 4.0)"}


def write(col, docs: list[dict], vectors: list) -> None:
    col.delete(where={"kind": {"$eq": KIND}})
    for i in range(0, len(docs), BATCH):
        b = docs[i:i + BATCH]
        col.add(ids=[f"wiki:{d['doc_id']}" for d in b], embeddings=vectors[i:i + BATCH],
                documents=[d["text"] for d in b], metadatas=[metadata(d) for d in b])


def main() -> None:
    p = argparse.ArgumentParser(description="Add the Wikipedia characters to the vector DB")
    p.add_argument("--db", default="batch_vector_db")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    docs = []
    for name in DOC_FILES:
        if (OUT / name).exists():
            found = [json.loads(l) for l in
                     (OUT / name).read_text(encoding="utf-8").splitlines() if l]
            print(f"{name}: {len(found)} documents")
            docs += found
    if not docs:
        raise SystemExit("no documents: run wiki.build_characters first")
    texts = [d["embed_text"] for d in docs]
    from spanish_align.google_client import (QuotaExhausted, _cache_key,
                                             _load_embedding_cache, embed_texts)
    cache = _load_embedding_cache(EMBEDDING_CACHE)
    todo = {t for t in texts if _cache_key(t, "RETRIEVAL_DOCUMENT") not in cache}
    print(f"{len(docs)} documents; {len(todo)} texts to embed "
          f"(~{-(-len(todo) // EMBED_BATCH_LIMIT)} HTTP calls; the quota probably "
          "counts every text)")
    if args.dry_run:
        return
    if not (Path(args.db) / "chroma.sqlite3").exists():
        raise SystemExit(f"{args.db}/chroma.sqlite3 not found")
    try:
        vectors = embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")
    except (QuotaExhausted, KeyboardInterrupt, OSError) as e:
        raise SystemExit(f"\nStopped: {e or type(e).__name__}\nRun the same command to resume.")
    import chromadb
    col = chromadb.PersistentClient(path=args.db).get_collection("langchain")
    before = col.count()
    write(col, docs, vectors)
    print(f"collection: {before} -> {col.count()} documents")


if __name__ == "__main__":
    main()
