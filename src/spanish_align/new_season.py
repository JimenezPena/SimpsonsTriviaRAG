"""MACRO: adds one new season to the whole project.

    PYTHONPATH=src python -m spanish_align.new_season 12 --dry-run  # no API calls, writes nothing
    PYTHONPATH=src python -m spanish_align.new_season 12

Steps (each one is resumable: after a quota error, run the same command again):
  1. chunk + embed the original scripts of the season (ingest_batch)
  2. export chunks and embeddings from the DB (export_from_db, no API)
  3. literal EN->ES translation of the new chunks (translate_chunks)
  4. Wikipedia plots: download, embed, add to the DB (--skip-synopses to skip)
  5. re-match every transcribed clip that has no link yet (pending, rejected
     and discarded) in case it belongs to the new season
  6. rebuild data/quiz_pool.json and raise MAX_SEASON in the sources

It does NOT upload the DB to the GitHub release nor commit anything.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import ingest_batch

MAX_SEASON_FILES = ("src/ingest_batch.py", "src/trivia_gen.py",
                    "src/crosscheck_chunks.py")


def run_module(name: str, *args: str) -> None:
    """Runs one of the existing offline tasks; stops the macro if it fails."""
    path = os.pathsep.join(filter(None, ["src", os.environ.get("PYTHONPATH")]))
    env = {**os.environ, "PYTHONPATH": path}
    code = subprocess.run([sys.executable, "-m", f"spanish_align.{name}", *args],
                          env=env).returncode
    if code:
        raise SystemExit(f"\n{name} failed. Progress is saved: fix the cause (or "
                         "wait for the daily quota) and run the same command again.")


# --------------------------------------------------------------------------
# 1. Scripts of the new season
# --------------------------------------------------------------------------

def season_documents(season: int) -> list:
    for path in (ingest_batch.DATA_LINES_PATH, ingest_batch.DATA_EPISODES_PATH):
        if not os.path.exists(path):
            raise SystemExit(f"{path} not found")
    ingest_batch.MAX_SEASON = season
    df = ingest_batch.load_data()
    df = df[df["season"] == season]
    if df.empty:
        raise SystemExit(f"The CSVs have no dialogue lines for season {season}")
    return ingest_batch.build_chunks(df)


def db_episodes(db_path: str) -> dict[int, int]:
    """{kaggle episode_id: season} of the script chunks already in the DB."""
    if not (Path(db_path) / "chroma.sqlite3").exists():
        raise SystemExit(f"{db_path}/chroma.sqlite3 not found: download the DB from "
                         "the 'latest-db' release first")
    import chromadb
    col = chromadb.PersistentClient(path=db_path).get_collection("langchain")
    metas = col.get(include=["metadatas"])["metadatas"]
    return {int(m["episode_id"]): int(m["season"])
            for m in metas if m.get("episode_id") is not None}


def check_checkpoint(season: int, adopt: bool, dry_run: bool) -> None:
    """ingest_batch DELETES every episode that is in the DB but not in the
    checkpoint (it assumes it was left half-done). With a DB whose checkpoint
    is missing or old that would wipe and re-embed earlier seasons."""
    done = ingest_batch.load_checkpoint()
    unsafe = {e for e, s in db_episodes(ingest_batch.DB_PATH).items()
              if s != season and e not in done}
    if not unsafe:
        return
    msg = (f"{len(unsafe)} episodes of other seasons are in the DB but not in "
           f"{ingest_batch.CHECKPOINT_PATH}")
    if not adopt:
        raise SystemExit(msg + ".\nIngesting now would delete them. If they are "
                         "complete, run again with --adopt-checkpoint.")
    print(f"{msg}: marking them as complete" + (" (dry run)" if dry_run else ""))
    if not dry_run:
        ingest_batch.save_checkpoint(done | unsafe)


def ingest_season(documents: list) -> None:
    ingest_batch.ingest(documents)
    # ingest() returns normally after an error, so completeness is checked here
    missing = ({d.metadata["episode_id"] for d in documents}
               - ingest_batch.load_checkpoint())
    if missing:
        raise SystemExit(f"\n{len(missing)} episodes still pending. Run the same "
                         "command again to resume.")


# --------------------------------------------------------------------------
# 5. Clips without a link
# --------------------------------------------------------------------------

def rematch_clips(season: int) -> None:
    """A clip moves only if the best chunk of the WHOLE DB (ignoring the one
    already rejected by hand) belongs to the new season and reaches the review
    threshold. The old season hint of a queued clip is ignored: it would hide
    the new season. At most 1 embedding per clip (cached ones are free)."""
    from . import cli
    from .chunk_match import (embed_clip, match_status, load_chunks_en,
                              _load_chunk_embeddings)
    from .config import TRANSCRIPTS_DIR, IG_LINKS, REVIEW_QUEUE, CHUNKS_DIR, ensure_dirs

    ensure_dirs()
    for path in (IG_LINKS, REVIEW_QUEUE):
        if path.exists():
            shutil.copy(path, path.with_name(path.name + ".bak"))

    linked = {r.get("shortcode") for r in cli._read_jsonl(IG_LINKS)}
    queue = cli._read_jsonl(REVIEW_QUEUE)
    by_clip = {i.get("shortcode") or cli.shortcode_from_url(i["ig_url"]): i
               for i in queue}
    clips = [p.stem for p in sorted(TRANSCRIPTS_DIR.glob("*.json"))
             if p.stem not in linked]
    print(f"{len(clips)} transcribed clips without a link")
    if not clips:
        if not any(TRANSCRIPTS_DIR.glob("*.json")):
            print("WARNING: no cached transcripts here; run this on the machine "
                  "that ingested the clips.")
        return

    chunks = {c["chunk_id"]: c for c in load_chunks_en()}
    embs = _load_chunk_embeddings()                     # loaded once, not per clip
    ids = [i for i in embs if i in chunks]
    matrix = np.asarray([embs[i] for i in ids], dtype=np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)

    accepted = review = failed = 0
    for clip_id in clips:
        item = by_clip.get(clip_id)
        try:
            transcript = cli._load_transcript(clip_id)
            segments, lang = transcript["segments"], transcript.get("lang", "es")
            if not segments:
                continue
            vec = np.asarray(embed_clip(segments), dtype=np.float32)
            scores = matrix @ (vec / np.linalg.norm(vec))
            rejected = (item.get("chunk_id")
                        if item and item.get("status") == "rejected" else None)
            candidates = []
            for j in np.argsort(scores)[::-1]:
                if ids[j] != rejected:
                    candidates.append((chunks[ids[j]], float(scores[j])))
                if len(candidates) == 3:
                    break
            if not candidates:
                continue
            chunk, score = candidates[0]
            status = match_status(score)
            if chunk["season"] != season or status == "discard":
                continue

            url = item["ig_url"] if item else f"https://www.instagram.com/reel/{clip_id}/"
            record = cli._new_record(clip_id, url, chunk, score)
            record.audio_lang = lang
            if status == "accept":
                cli._align_and_link(record, chunk, segments, candidates[1:],
                                    clip_lang=lang)
            (CHUNKS_DIR / f"{clip_id}.jsonl").write_text(record.to_jsonl() + "\n",
                                                         encoding="utf-8")
        except Exception as e:
            from .google_client import QuotaExhausted
            if isinstance(e, QuotaExhausted):
                raise SystemExit(f"\n{e}\nRun the same command again to resume.")
            print(f"[ERR] {clip_id}: {e}")
            failed += 1
            continue

        if item is None:
            item = {"ig_url": url, "shortcode": clip_id}
            if status == "review":          # accepted ones only need the link
                queue.append(item)
        item.update(chunk_id=chunk["chunk_id"], episode_id=chunk["episode_id"],
                    score=round(score, 3), lang=lang,
                    status="approved" if status == "accept" else "pending",
                    scope=f"S{season:02d}")
        cli._write_jsonl(REVIEW_QUEUE, queue)           # saved clip by clip
        accepted += status == "accept"
        review += status == "review"
        print(f"[{'OK ' if status == 'accept' else 'REV'}] {clip_id} -> "
              f"{chunk['chunk_id']} (conf={score:.2f})")

    print(f"New season matches: {accepted} accepted, {review} to review, "
          f"{failed} errors")


# --------------------------------------------------------------------------
# 6. MAX_SEASON
# --------------------------------------------------------------------------

def raise_max_season(season: int, root: Path = Path(".")) -> None:
    for name in MAX_SEASON_FILES:
        path = root / name
        text = path.read_text(encoding="utf-8")
        new = re.sub(r"^(MAX_SEASON = )(\d+)",
                     lambda m: f"{m[1]}{max(int(m[2]), season)}", text, flags=re.M)
        if new != text:
            path.write_text(new, encoding="utf-8")
            print(f"{name}: MAX_SEASON -> {season}")


# --------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Add a new season to the project")
    p.add_argument("season", type=int)
    p.add_argument("--dry-run", action="store_true",
                   help="checks and counts only: no API calls, nothing written")
    p.add_argument("--skip-synopses", action="store_true")
    p.add_argument("--adopt-checkpoint", action="store_true",
                   help="trust the episodes already in the DB as complete")
    args = p.parse_args()
    season = args.season
    only = f"S{season:02d}"

    print(f"=== Season {season}: scripts ===")
    documents = season_documents(season)
    check_checkpoint(season, args.adopt_checkpoint, args.dry_run)
    done = ingest_batch.load_checkpoint()
    pending = [d for d in documents if d.metadata["episode_id"] not in done]
    n_eps = len({d.metadata["episode_id"] for d in documents})
    lines = sum(d.page_content.count("\n") for d in documents)
    print(f"{n_eps} episodes with script, {len(documents)} chunks "
          f"({len(pending)} to embed)")
    if args.dry_run:
        print(f"Translation: about {lines // 120 + 1} API calls for the whole season")
        print("Dry run: no API calls, nothing written")
        return

    ingest_season(documents)
    print("\n=== Export from the DB ===")
    run_module("export_from_db")
    print("\n=== Spanish translation ===")
    run_module("translate_chunks", "--only", only)
    if not args.skip_synopses:
        print("\n=== Episode plots ===")
        run_module("fetch_synopses", "--seasons", str(season))
        run_module("embed_synopses")
        run_module("add_synopses_to_db")
    print("\n=== Unlinked clips ===")
    rematch_clips(season)
    print("\n=== Quiz pool and MAX_SEASON ===")
    run_module("export_quiz_pool")
    raise_max_season(season)

    print(f"""
Done. Left for you:
  PYTHONPATH=src python -m spanish_align.cli review
  PYTHONPATH=src python -m spanish_align.export_quiz_pool      # after reviewing
  tar -czf db.tar.gz batch_vector_db
  gh release upload latest-db db.tar.gz --clobber --repo JimenezPena/SimpsonsTriviaRAG
  commit data/ and src/, then redeploy on Render""")


if __name__ == "__main__":
    main()
