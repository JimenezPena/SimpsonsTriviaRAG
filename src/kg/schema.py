"""Node and relation types of the graph, shared by both extractors."""
import json

NODE_TYPES = ("character", "episode", "place", "occupation")

# relation -> (source type, target type)
RELATIONS = {
    "father": ("character", "character"),        # target is the father of source
    "mother": ("character", "character"),
    "child": ("character", "character"),
    "spouse": ("character", "character"),
    "relative": ("character", "character"),      # detail: "uncle", "half-brother"...
    "friend": ("character", "character"),
    "enemy": ("character", "character"),
    "works_at": ("character", "place"),
    "occupation": ("character", "occupation"),
    "lives_at": ("character", "place"),
    "debut_in": ("character", "episode"),
    "mentions": ("character", "character"),      # a link between articles: untyped
}


def node(ntype: str, nid: str, name: str, **props) -> dict:
    assert ntype in NODE_TYPES, ntype
    return {"id": f"{ntype}:{nid}", "type": ntype, "name": name,
            **{k: v for k, v in props.items() if v is not None}}


def edge(source: str, relation: str, target: str, origin: str, **props) -> dict:
    """origin says who asserted it: 'infobox', 'table', 'link' or 'llm'."""
    assert relation in RELATIONS, relation
    return {"source": source, "relation": relation, "target": target, "origin": origin,
            **{k: v for k, v in props.items() if v}}


def valid(e: dict, node_ids: set[str]) -> bool:
    rel = RELATIONS.get(e.get("relation"))
    return bool(rel and e.get("source") in node_ids and e.get("target") in node_ids
                and e["source"] != e["target"]
                and (e["source"].split(":")[0], e["target"].split(":")[0]) == rel)


def read_jsonl(path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path, rows) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")
