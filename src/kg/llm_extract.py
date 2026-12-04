"""SKELETON: relations that only the prose states (friend, enemy, works_at...),
extracted by an LLM, one call per document. Nothing is called unless --limit
is given; replies are cached, so successive small runs add up.

    PYTHONPATH=src python -m kg.llm_extract                  # only counts the calls
    PYTHONPATH=src python -m kg.llm_extract --limit 3        # 3 calls, then stop

Output: data/kg/llm_edges.jsonl (kept apart from the deterministic edges until
you have judged its quality).
"""
import argparse
import json
import re
from pathlib import Path

from . import schema

DOCS = Path("data/wiki/docs.jsonl")
OUT = Path("data/kg")
CACHE = OUT / "llm_cache.jsonl"
RELATIONS = ("father", "mother", "child", "spouse", "relative", "friend", "enemy", "works_at")

SYSTEM = (
    "Extract relations stated EXPLICITLY in a text about The Simpsons. Return only "
    'a JSON array of {"source": name, "relation": r, "target": name, "evidence": '
    f'quoted words}}. r is one of: {", ".join(RELATIONS)}. "A father B" means B is '
    "the father of A. For works_at the target is a place. Use only names from the "
    "given list for characters. No guesses; [] if there is nothing."
)


def prompt(doc: dict, names: list[str]) -> str:
    present = [n for n in names if re.search(rf"\b{re.escape(n.split()[0])}\b", doc["text"])]
    return (f"Article about: {doc['character']}\n"
            f"Known characters: {', '.join(sorted(set(present) | {doc['character']}))}\n\n"
            f"{doc['text']}")


def parse_reply(text: str, nodes: dict[str, str]) -> tuple[list[dict], list[dict]]:
    """(edges, new place nodes). nodes: lower-case character name -> node id.
    Anything outside the schema or naming unknown characters is discarded."""
    m = re.search(r"\[.*\]", text, re.S)
    try:
        items = json.loads(m.group(0)) if m else []
    except ValueError:
        return [], []
    edges, places = [], []
    for it in items:
        if not isinstance(it, dict) or it.get("relation") not in RELATIONS:
            continue
        src = nodes.get(str(it.get("source", "")).lower())
        name = str(it.get("target", "")).strip()
        if it["relation"] == "works_at" and name:
            place = schema.node("place", re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-"), name)
            places.append(place)
            dst = place["id"]
        else:
            dst = nodes.get(name.lower())
        if src and dst and src != dst:
            edges.append(schema.edge(src, it["relation"], dst, "llm",
                                     evidence=it.get("evidence")))
    return edges, places


def main() -> None:
    p = argparse.ArgumentParser(description="LLM relation extraction (skeleton)")
    p.add_argument("--limit", type=int, default=0, help="maximum LLM calls in this run")
    args = p.parse_args()
    if not (OUT / "nodes.jsonl").exists() or not DOCS.exists():
        raise SystemExit("run wiki.build_characters and kg.build first")
    nodes = {n["name"].lower(): n["id"] for n in schema.read_jsonl(OUT / "nodes.jsonl")
             if n["type"] == "character"}
    names = [n["name"] for n in schema.read_jsonl(OUT / "nodes.jsonl") if n["type"] == "character"]
    docs = [d for d in schema.read_jsonl(DOCS) if d["section"] not in ("Facts", "Role")
            and d["character_id"] != "simpson-family"]
    cache = {r["doc_id"]: r["reply"] for r in schema.read_jsonl(CACHE)} if CACHE.exists() else {}
    todo = [d for d in docs if d["doc_id"] not in cache]
    print(f"{len(docs)} documents, {len(cache)} cached, {len(todo)} LLM calls left")
    if args.limit > 0 and todo:
        from trivia_gen import ask_llm          # late: counting needs no API key
        for d in todo[:args.limit]:
            try:
                reply = ask_llm(prompt(d, names), system=SYSTEM, temperature=0.0)
            except RuntimeError as e:
                print(f"stopped: {e}")
                break
            cache[d["doc_id"]] = reply
            with CACHE.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"doc_id": d["doc_id"], "reply": reply}) + "\n")
    edges, places = {}, {}
    for reply in cache.values():
        got, new = parse_reply(reply, nodes)
        edges.update({(e["source"], e["relation"], e["target"]): e for e in got})
        places.update({n["id"]: n for n in new})
    if cache:
        schema.write_jsonl(OUT / "llm_edges.jsonl", edges.values())
        schema.write_jsonl(OUT / "llm_places.jsonl", places.values())
        print(f"{len(edges)} relations -> {OUT}/llm_edges.jsonl")


if __name__ == "__main__":
    main()
