"""Deterministic graph from data/wiki/characters.json: infoboxes, debut
episodes and links between articles. No API calls.

    PYTHONPATH=src python -m kg.build
    PYTHONPATH=src python -m kg.build --show "Homer Simpson"

Outputs data/kg/nodes.jsonl, edges.jsonl and unresolved.jsonl (infobox
relatives that are no included character: later ones or missing pages).
"""
import argparse
import json
import re
from pathlib import Path

from spanish_align.fetch_synopses import _norm

from . import schema

CHARACTERS = Path("data/wiki/characters.json")
OUT = Path("data/kg")


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


class Index:
    """Resolves a link or a written name to an included character."""

    def __init__(self, chars: dict):
        self.keys = {}
        for cid, c in chars.items():
            if cid == "simpson-family":
                continue
            for key in (c["name"], c.get("page"),
                        *(v["text"] for v in c.get("infobox", {}).get("Full name", []))):
                if key:
                    self.keys.setdefault(slug(re.sub(r"\(.*?\)", "", key)), cid)

    def find(self, name: str, links=()) -> str | None:
        for link in links:
            cid = self.keys.get(slug(re.sub(r"\(.*?\)", "", link["title"])))
            if cid:
                return cid
        return self.keys.get(slug(re.sub(r"\(.*?\)|\[.*?\]", "", name)))


def relation_of(label: str, detail: str) -> str:
    """Infobox label + the '(father)' note -> relation type."""
    first = detail.split(";")[0].strip().lower()
    if label.startswith("spouse") or first in ("husband", "wife"):
        return "spouse"
    if label == "children" or first in ("son", "daughter"):
        return "child"
    if first in ("father", "mother"):
        return first
    return "relative"


def find_characters(nodes: list[dict], query: str) -> list[dict]:
    """Characters called exactly `query`; if none, those with it as a whole
    word of the name, else as a substring ('homer' -> 'Homer Simpson')."""
    people = [n for n in nodes if n["type"] == "character"]
    q = slug(query)
    if not q:
        return []
    exact = [n for n in people if slug(n["name"]) == q]
    whole = [n for n in people if f"-{q}-" in f"-{slug(n['name'])}-"]
    return exact or whole or [n for n in people if q in slug(n["name"])]


def build(chars: dict) -> tuple[list[dict], list[dict], list[dict]]:
    nodes, edges, unresolved = {}, {}, []
    index = Index(chars)

    def add_node(n):
        nodes.setdefault(n["id"], n)
        return n["id"]

    def add_edge(e):
        edges.setdefault((e["source"], e["relation"], e["target"]), e)

    people = {cid: c for cid, c in chars.items() if cid != "simpson-family"}
    for cid, c in people.items():
        add_node(schema.node("character", cid, c["name"], page=c.get("page"),
                             debut_season=c.get("debut_season")))
    for cid, c in people.items():
        me = f"character:{cid}"
        if c.get("debut_episode"):
            ep = add_node(schema.node("episode", slug(c["debut_episode"]), c["debut_episode"],
                                      season=c.get("debut_season")))
            add_edge(schema.edge(me, "debut_in", ep, "table"))
        for label, values in c.get("infobox", {}).items():
            key = label.lower()
            for v in values:
                name = re.sub(r"\(.*?\)", "", v["text"]).strip(" ;,")
                if key.startswith(("spouse", "children", "relative", "family")):
                    detail = "; ".join(re.findall(r"\((.*?)\)", v["text"]))
                    other = index.find(name, v["links"])
                    if other is None or other == cid:
                        unresolved.append({"character": c["name"], "label": label,
                                           "value": v["text"]})
                        continue
                    rel = relation_of(key, detail)
                    add_edge(schema.edge(me, rel, f"character:{other}", "infobox",
                                         detail=detail))
                elif key.startswith(("occupation", "position")) and name:
                    job = add_node(schema.node("occupation", slug(name), name))
                    add_edge(schema.edge(me, "occupation", job, "infobox"))
                elif key == "home" and name:
                    place = add_node(schema.node("place", slug(name), name))
                    add_edge(schema.edge(me, "lives_at", place, "infobox"))
    typed = {(e["source"], e["target"]) for e in edges.values()}
    for cid, c in people.items():
        for sec in c.get("sections", []):
            for link in sec.get("links", []):
                other = index.find("", [link])
                pair = (f"character:{cid}", f"character:{other}")
                if other and other != cid and pair not in typed:
                    add_edge(schema.edge(pair[0], "mentions", pair[1], "link"))
    return list(nodes.values()), list(edges.values()), unresolved


def main() -> None:
    p = argparse.ArgumentParser(description="Knowledge graph skeleton")
    p.add_argument("--show", help="print the relations of one character")
    args = p.parse_args()
    if not CHARACTERS.exists():
        raise SystemExit(f"{CHARACTERS} not found: run wiki.build_characters first")
    nodes, edges, unresolved = build(json.loads(CHARACTERS.read_text(encoding="utf-8")))
    OUT.mkdir(parents=True, exist_ok=True)
    schema.write_jsonl(OUT / "nodes.jsonl", nodes)
    schema.write_jsonl(OUT / "edges.jsonl", edges)
    schema.write_jsonl(OUT / "unresolved.jsonl", unresolved)
    print(f"{len(nodes)} nodes, {len(edges)} edges, {len(unresolved)} unresolved -> {OUT}/")
    if args.show:
        names = {n["id"]: n["name"] for n in nodes}
        found = find_characters(nodes, args.show)
        if not found:
            print(f"no character matches {args.show!r}")
        elif len(found) > 8:
            print(f"{len(found)} characters match {args.show!r}, be more precise: "
                  + ", ".join(n["name"] for n in found))
            return
        for n in found:
            print(f"\n{n['name']}")
            for e in edges:
                if e["source"] == n["id"] and e["relation"] != "mentions":
                    print(f"  {e['relation']:<11} {names[e['target']]}  {e.get('detail', '')}")


if __name__ == "__main__":
    main()
