"""OFFLINE TASK: characters of the Simpsons universe from Wikipedia, up to
season 12. Only the Wikipedia API is used: no LLM or embedding calls.

    PYTHONPATH=src python -m wiki.build_characters --max-pages 5   # small trial
    PYTHONPATH=src python -m wiki.build_characters

Sources: "List of The Simpsons characters" (debut of each character), the
"Simpson family" article, and the dedicated articles linked from both.
Outputs (data/wiki/):
    characters.json   one record per included character
    docs.jsonl        text documents ready to embed
    report.md         what was excluded or dropped, and why (check it!)
    overrides.json    optional, written by you: {"include": [names], "exclude": [names]}
Text (c) Wikipedia contributors, CC BY-SA 4.0.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

from spanish_align.config import SYNOPSES
from spanish_align.embed_synopses import split_plot

from . import filters, parse
from .fetch import episode_titles, fetch_page, page_url

OUT = Path("data/wiki")
LIST_PAGE = "List of The Simpsons characters"
FAMILY_PAGE = "Simpson family"
LAST_SEASON = 38                       # later seasons looked up to recognise their titles
# infobox rows kept (in-universe only; "Voiced by", "First appearance"... are not read)
INFOBOX_KEEP = ("full name", "alias", "nickname", "occupation", "position", "family",
                "spouse", "children", "relatives", "home", "significant other")


def char_id(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


# the same person under different names in headings and table
NICKNAMES = {"abe": "abraham", "grampa": "abraham", "grandpa": "abraham", "herb": "herbert"}
# entry of a relatives list: "Rita LaFleur (voiced by ...) - ..."
CAST_ENTRY = re.compile(r"^([A-Z][^()]{1,40}?)\s*\([^()]*\bvoiced\b[^()]*\)\s*[-:]")


def name_words(name: str) -> frozenset:
    return frozenset(NICKNAMES.get(w, w) for w in char_id(name).split("-"))


def load_episodes(late_titles: list[str]) -> filters.Episodes:
    if not SYNOPSES.exists():
        raise SystemExit(f"{SYNOPSES} not found: run fetch_synopses first")
    records = json.loads(SYNOPSES.read_text(encoding="utf-8")).values()
    early = {r["title"]: r["season"] for r in records if r["season"] <= filters.MAX_SEASON}
    seasons = {r["season"] for r in records}
    missing = set(range(1, filters.MAX_SEASON + 1)) - seasons
    if missing:
        print(f"[warn] {SYNOPSES.name} has no episodes of seasons {sorted(missing)}")
    return filters.Episodes(early, late_titles)


def filter_infobox(box: dict, eps) -> dict:
    out = {}
    for label, values in box.items():
        key = label.lower().rstrip("s")
        if not any(key == k.rstrip("s") for k in INFOBOX_KEEP):
            continue
        kept = [v for v in values if not filters.late_reason(v["text"], eps)]
        if kept:
            out[label] = kept
    return out


class Builder:
    def __init__(self, eps, fetch=fetch_page, overrides=None):
        self.eps, self.fetch = eps, fetch
        o = overrides or {}
        self.include = {char_id(n) for n in o.get("include", [])}
        self.exclude = {char_id(n) for n in o.get("exclude", [])}
        self.chars: dict[str, dict] = {}
        self.excluded: list[tuple[str, str]] = []
        self.undecided: list[tuple[str, str]] = []
        self.dropped: list[tuple[str, str, str]] = []
        self.warnings: list[str] = []

    def decide(self, name: str, status: bool | None, why: str) -> bool:
        cid = char_id(name)
        if cid in self.exclude:
            status, why = False, "overrides.json"
        elif cid in self.include:
            status = True
        if status:
            return True
        (self.undecided if status is None else self.excluded).append((name, why))
        return False

    def add(self, name: str, **extra) -> dict:
        c = self.chars.setdefault(char_id(name), {
            "id": char_id(name), "name": name, "page": None, "debut_episode": None,
            "debut_season": None, "infobox": {}, "sections": []})
        c.update({k: v for k, v in extra.items() if v})
        return c

    def add_sections(self, char: dict, secs: list[dict], url: str) -> None:
        kept, dropped = filters.filter_sections(secs, self.eps)
        self.dropped += [(char["name"], why, s) for why, s in dropped]
        char["sections"] += [{**s, "url": url} for s in kept]

    def from_list(self, html: str) -> list[dict]:
        rows = parse.character_table(parse.soup_of(html))
        if not rows:
            raise SystemExit(f"no character table found in '{LIST_PAGE}': the page layout "
                             "differs from what parse.character_table expects")
        for row in rows:
            if not self.decide(row["name"], *filters.debut_status(row, self.eps)):
                continue
            c = self.add(row["name"], page=row["page"], debut_episode=row["debut_episode"],
                         debut_season=self.eps.season_of(row["debut_episode"]))
            role, dropped = filters.filter_paragraph({"text": row["role"]}, self.eps)
            self.dropped += [(row["name"], why, s) for why, s in dropped]
            if role:
                c["sections"].append({"section": "Role", "text": role, "links": [],
                                      "url": page_url(LIST_PAGE)})
        return rows

    def from_family(self, html: str, rows: list[dict]) -> list[str]:
        """One block per heading of the family article. A heading naming a
        character of the table follows its decision; any other one gets in only
        if it quotes an indexed episode. Returns the 'Main article' targets."""
        soup = parse.soup_of(html)
        secs = parse.sections(soup)
        listed = {char_id(r["name"]) for r in rows}
        family = self.add("Simpson family")
        pages = []
        for sec in secs:
            if any(filters.SKIP_SECTION.search(h) for h in sec["path"]):
                continue
            pages += sec["main"]
            name = sec["path"][-1] if sec["path"] else ""
            sec = {**sec, "paragraphs": self.cast_entries(sec["paragraphs"])}
            # a subsection ('Biography') belongs to the character heading above it;
            # its 'Main article' link also identifies the character
            names = [*reversed(sec["path"]), *(sec["main"] if sec["path"] else [])]
            cid = next((c for c in map(self.match, names) if c), None)
            if cid:
                self.add_sections(self.chars[cid], [sec], page_url(FAMILY_PAGE))
            elif char_id(name) in listed:
                continue                       # already excluded by the table
            elif name and self.looks_like_person(name):
                text = " ".join(p["text"] + " " + " ".join(p["refs"]) for p in sec["paragraphs"])
                if not sec["paragraphs"]:
                    continue
                known = self.eps.mentioned(text)
                late = filters.late_reason(text, self.eps)
                status = True if known else (False if late else None)
                why = "quotes no indexed episode" + (f", mentions {late!r}" if late else "")
                if self.decide(name, status, why):
                    c = self.add(name)
                    self.add_sections(c, [sec], page_url(FAMILY_PAGE))
            else:
                self.add_sections(family, [sec], page_url(FAMILY_PAGE))
        return pages

    def cast_entries(self, paragraphs: list[dict]) -> list[dict]:
        """Drops list entries about someone who is not an included character and
        quotes no indexed episode: once the voice actor is removed from the
        parentheses, nothing else would show that they are later characters."""
        out = []
        for par in paragraphs:
            m = CAST_ENTRY.match(par["text"])
            if m:
                name = m.group(1).strip()
                known = self.eps.mentioned(" ".join([par["text"], *par["refs"]]))
                if char_id(name) not in self.include and (
                        char_id(name) in self.exclude or not (self.match(name) or known)):
                    self.dropped.append((name, "entry quotes no indexed episode", par["text"]))
                    continue
            out.append(par)
        return out

    def match(self, name: str) -> str | None:
        """Included character a heading refers to ('Herb Powell', 'Grampa Simpson')."""
        cid = char_id(name)
        if cid in self.chars:
            return cid
        words = name_words(name)
        keys = {k: [name_words(n) for n in (c["name"], c["page"]) if n]
                for k, c in self.chars.items()}
        hits = [k for k, ws in keys.items() if words in ws] or \
               [k for k, ws in keys.items() if len(words) > 1 and any(words <= w for w in ws)]
        return hits[0] if len(hits) == 1 else None

    @staticmethod
    def looks_like_person(name: str) -> bool:
        words = name.split()
        generic = re.compile(r"family|member|relative|tree|overview|history|pet|other|"
                             r"ancestor|main|^the\b|side|background|biograph|personality|character|"
                             r"profile|\brole\b", re.I)
        return 0 < len(words) <= 5 and name[0].isupper() and not generic.search(name)

    def from_pages(self, family_targets: list[str], max_pages: int | None) -> None:
        wanted = {c["page"]: cid for cid, c in self.chars.items() if c["page"]}
        for title in family_targets:
            cid = self.match(re.sub(r"\s*\(.*?\)", "", title))
            if cid and title not in wanted:
                wanted[title] = cid
                self.chars[cid]["page"] = self.chars[cid]["page"] or title
            elif not cid and title not in wanted:
                self.warnings.append(f"'Main article: {title}' matches no included character")
        done = set()
        for title, cid in list(wanted.items())[:max_pages]:
            page = self.fetch(title)
            if page is None:
                self.warnings.append(f"{title}: page not found")
                continue
            if page["title"] in done or page["title"] in (LIST_PAGE, FAMILY_PAGE) \
                    or page["title"].startswith("List of"):
                continue                       # redirect to a list: not a dedicated page
            done.add(page["title"])
            soup = parse.soup_of(page["html"])
            box = parse.infobox(soup)
            if not box:
                self.warnings.append(f"{title}: no infobox, not taken as a character page")
                continue
            c = self.chars[cid]
            c["page"] = page["title"]
            c["infobox"] = filter_infobox(box, self.eps)
            self.add_sections(c, parse.sections(soup), page_url(page["title"]))
            print(f"  page: {page['title']}")

    def docs(self) -> list[dict]:
        docs, seen = [], set()
        for c in self.chars.values():
            facts = "\n".join(f"{k}: " + "; ".join(v["text"] for v in vals)
                              for k, vals in c["infobox"].items())
            blocks = c["sections"] + ([{"section": "Facts", "text": facts,
                                        "url": page_url(c["page"])}] if facts else [])
            for sec in blocks:
                parts = [sec["text"]] if sec["section"] in ("Facts", "Role") \
                    else split_plot(sec["text"])
                for text in parts:
                    key = hashlib.sha1(f"{c['id']}|{text}".encode("utf-8")).hexdigest()[:12]
                    if key in seen:
                        continue
                    seen.add(key)
                    docs.append({
                        "doc_id": f"{c['id']}_{key}", "character_id": c["id"],
                        "character": c["name"], "section": sec["section"], "text": text,
                        "embed_text": f"The Simpsons, character: {c['name']}. "
                                      f"{sec['section']}.\n{text}",
                        "wiki_url": sec["url"]})
        return docs

    def report(self, docs) -> str:
        lines = ["# Wikipedia characters: report", "",
                 f"{len(self.chars)} characters, {len(docs)} documents.", ""]
        for title, items in (
                ("Undecided (left out; add to overrides.json if wanted)", self.undecided),
                (f"Excluded (after season {filters.MAX_SEASON})", self.excluded)):
            lines += [f"## {title}: {len(items)}", ""]
            lines += [f"- {n}: {why}" for n, why in items] + [""]
        lines += ["## Warnings", ""] + [f"- {w}" for w in self.warnings] + [""]
        lines += [f"## Dropped sentences: {len(self.dropped)}", ""]
        lines += [f"- [{n}] ({why}) {s}" for n, why, s in self.dropped]
        return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Simpsons characters from Wikipedia")
    p.add_argument("--max-pages", type=int, help="only this many dedicated pages (trial)")
    p.add_argument("--refresh", action="store_true", help="download the pages again")
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    over = OUT / "overrides.json"
    overrides = json.loads(over.read_text(encoding="utf-8")) if over.exists() else {}
    fetch = lambda title: fetch_page(title, args.refresh)
    print("Titles of later episodes (cached after the first run)...")
    eps = load_episodes(episode_titles(range(filters.MAX_SEASON + 1, LAST_SEASON + 1)))
    pages = {t: fetch(t) for t in (LIST_PAGE, FAMILY_PAGE)}
    if None in pages.values():
        raise SystemExit("could not download the list or the family article")
    b = Builder(eps, fetch, overrides)
    rows = b.from_list(pages[LIST_PAGE]["html"])
    targets = b.from_family(pages[FAMILY_PAGE]["html"], rows)
    b.from_pages(targets, args.max_pages)
    docs = b.docs()
    (OUT / "characters.json").write_text(
        json.dumps(b.chars, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "docs.jsonl").write_text(
        "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in docs), encoding="utf-8")
    (OUT / "excluded.json").write_text(
        json.dumps([n for n, _ in b.excluded], ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "report.md").write_text(b.report(docs), encoding="utf-8")
    with_page = sum(bool(c["infobox"]) for c in b.chars.values())
    print(f"\n{len(rows)} rows in the table | {len(b.chars)} characters included "
          f"({with_page} with dedicated page) | {len(b.excluded)} excluded | "
          f"{len(b.undecided)} undecided\n{len(docs)} documents -> {OUT}/docs.jsonl"
          f"\nCheck {OUT}/report.md")


if __name__ == "__main__":
    main()
