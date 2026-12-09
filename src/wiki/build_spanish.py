"""OFFLINE TASK: the dedicated character articles of the Spanish Wikipedia,
up to season 12. Wikipedia API only: no LLM or embedding calls. Run
wiki.build_characters first: it provides the English decisions.

    PYTHONPATH=src python -m wiki.build_spanish --max-pages 5    # small trial
    PYTHONPATH=src python -m wiki.build_spanish

Season cut, in this order:
  1. data/wiki/overrides.json (Spanish article titles work too);
  2. the interlanguage link: if the English counterpart of the article is a
     character included (or excluded) by build_characters, same decision;
  3. otherwise what the article says about the first appearance;
  4. otherwise it is left out and listed as undecided in report_es.md.
Outputs (data/wiki/): characters_es.json, docs_es.jsonl, report_es.md
Text (c) Wikipedia contributors, CC BY-SA 4.0.
"""
import argparse
import hashlib
import json
import re

from spanish_align.config import SYNOPSES
from spanish_align.embed_synopses import split_plot

from . import filters, parse, spanish
from .build_characters import LAST_SEASON, OUT, Builder, char_id
from .fetch import episode_titles, fetch_page, langlinks, page_url

LIST_PAGES = ("Anexo:Personajes de Los Simpson", "Anexo:Personajes recurrentes en Los Simpson")
INFOBOX_KEEP = re.compile(r"nombre|alias|apodo|ocupaci|profesi|trabajo|famil|c[oó]nyuge|"
                          r"pareja|espos|hij|pariente|hogar|residencia|domicilio", re.I)
INFOBOX_DROP = re.compile(r"voz|dobla|actor|cread|primera|original", re.I)


def is_character(secs: list[dict], box: dict) -> bool:
    lead = " ".join(p["text"] for p in secs[0]["paragraphs"][:3]) if secs else ""
    if any(re.search(r"personaje|ficha", k, re.I) for k in box):
        return True
    return "Simpson" in lead and bool(re.search(
        r"personaje|fictici|\bfamilia\b|\bmascota\b|\bperr[oa]\b|\bgato\b", lead, re.I))


class SpanishBuilder:
    def __init__(self, eps, english: dict, excluded: list[str], overrides=None, fetch=None):
        self.eps, self.fetch = eps, fetch
        self.english = Builder(eps, overrides={})
        self.english.chars = english
        self.excluded_en = {char_id(n) for n in excluded}
        o = overrides or {}
        self.include = {char_id(n) for n in o.get("include", [])}
        self.exclude = {char_id(n) for n in o.get("exclude", [])}
        self.chars: dict[str, dict] = {}
        self.excluded, self.undecided, self.skipped, self.dropped = [], [], [], []

    def english_decision(self, en: str | None) -> tuple[bool | None, str | None]:
        """(decision, id of the English character) from the counterpart title."""
        if not en or en.startswith("List of"):
            return None, None
        name = re.sub(r"\s*\(.*?\)", "", en)
        cid = self.english.match(name)
        if cid and cid != "simpson-family":
            return True, cid
        return (False if char_id(name) in self.excluded_en else None), None

    def run(self, titles: list[str], english_of: dict, max_pages: int | None = None) -> None:
        done = set()
        for title in titles:
            if max_pages is not None and len(self.chars) >= max_pages:
                break
            if ":" in title and title.split(":")[0] in ("Anexo", "Wikipedia", "Archivo"):
                continue
            en = english_of.get(title)
            names = {char_id(title), char_id(re.sub(r"\s*\(.*?\)", "", title))}
            status, cid = self.english_decision(en)
            if names & self.exclude:
                self.excluded.append((title, "overrides.json")); continue
            if names & self.include:
                status = True
            elif status is False:
                self.excluded.append((title, f"English counterpart '{en}' is excluded")); continue
            page = self.fetch(title)
            if page is None or page["title"] in done or page["title"].startswith("Anexo:"):
                continue                      # missing, repeated or redirect to a list
            done.add(page["title"])
            soup = parse.soup_of(page["html"])
            box, secs = parse.infobox(soup), parse.sections(soup)
            if cid is None and not is_character(secs, box) and not names & self.include:
                lead = " ".join(p["text"] for p in secs[0]["paragraphs"][:1])[:90] if secs else ""
                self.skipped.append(f"{page['title']} [{lead or 'no text'}]"); continue
            why = f"English counterpart '{en}'"
            if status is None:
                status, why = spanish.debut_status(secs, box, self.eps)
            if not status:
                (self.undecided if status is None else self.excluded).append((page["title"], why))
                continue
            self.add(page["title"], cid, box, secs, why)
            print(f"  page: {page['title']} ({why})")

    def add(self, title: str, cid: str | None, box: dict, secs: list, why: str) -> None:
        name = re.sub(r"\s*\(.*?\)", "", title)
        kept, dropped = filters.filter_sections(secs, self.eps, spanish.RULES)
        self.dropped += [(name, reason, s) for reason, s in dropped]
        facts = {}
        for label, values in box.items():
            if INFOBOX_KEEP.search(label) and not INFOBOX_DROP.search(label):
                good = [v for v in values if not spanish.late_reason(v["text"], self.eps)
                        and not spanish.PRODUCTION.search(v["text"])
                        and not re.search(r"\btemps?\.", v["text"])]
                if good:
                    facts[label] = good
        key = char_id(name)
        self.chars[key] = {"id": cid or f"es-{key}", "name": name, "page": title,
                           "decided_by": why, "infobox": facts,
                           "sections": [{**s, "url": page_url(title, "es")} for s in kept]}

    def docs(self) -> list[dict]:
        docs, seen = [], set()
        for c in self.chars.values():
            blocks = list(c["sections"])
            if c["infobox"]:
                blocks.append({"section": "Datos", "url": page_url(c["page"], "es"),
                               "text": "\n".join(f"{k}: " + "; ".join(v["text"] for v in vals)
                                                 for k, vals in c["infobox"].items())})
            for sec in blocks:
                name = "Introducción" if sec["section"] == "Overview" else sec["section"]
                parts = [sec["text"]] if name == "Datos" else split_plot(sec["text"])
                for text in parts:
                    key = hashlib.sha1(f"{c['id']}|{text}".encode("utf-8")).hexdigest()[:12]
                    if key in seen:
                        continue
                    seen.add(key)
                    docs.append({
                        "doc_id": f"es_{c['id']}_{key}", "lang": "es", "character_id": c["id"],
                        "character": c["name"], "section": name, "text": text,
                        "embed_text": f"Los Simpson, personaje: {c['name']}. {name}.\n{text}",
                        "wiki_url": sec["url"]})
        return docs

    def report(self, docs) -> str:
        lines = ["# Spanish Wikipedia characters: report", "",
                 f"{len(self.chars)} articles, {len(docs)} documents.", ""]
        for head, items in (("Undecided (add to overrides.json if wanted)", self.undecided),
                            ("Excluded", self.excluded),
                            ("Included", [(c["page"], c["decided_by"]) for c in self.chars.values()])):
            lines += [f"## {head}: {len(items)}", ""] + [f"- {n}: {w}" for n, w in items] + [""]
        lines += [f"## Links not recognised as character articles: {len(self.skipped)}", "",
                  ", ".join(self.skipped), "", f"## Dropped sentences: {len(self.dropped)}", ""]
        lines += [f"- [{n}] ({w}) {s}" for n, w, s in self.dropped]
        return "\n".join(lines) + "\n"


def candidate_links(html: str) -> list[str]:
    soup = parse.soup_of(html)
    for x in soup.select("ol.references, .references"):
        x.decompose()
    return list(dict.fromkeys(t for a in soup.find_all("a") if (t := parse.link_title(a))))


def episodes() -> filters.Episodes:
    """Episode titles in English and, through the interlanguage links, Spanish."""
    records = [r for r in json.loads(SYNOPSES.read_text(encoding="utf-8")).values()
               if r["season"] <= filters.MAX_SEASON]
    late = episode_titles(range(filters.MAX_SEASON + 1, LAST_SEASON + 1))
    early = {r["title"]: r["season"] for r in records}
    spanish_early = langlinks([r["wiki_title"] for r in records], "en", "es")
    early.update({spanish_early[r["wiki_title"]]: r["season"] for r in records
                  if r["wiki_title"] in spanish_early})
    strip = lambda t: re.sub(r"\s*\((?:The |Los )?Simpsons?[^)]*\)", "", t)
    early = {strip(t): s for t, s in early.items()}
    late_all = [strip(t) for t in [*late, *langlinks(late, "en", "es").values()]]
    return filters.Episodes(early, late_all)


def main() -> None:
    p = argparse.ArgumentParser(description="Simpsons characters, Spanish Wikipedia")
    p.add_argument("--max-pages", type=int, help="stop after this many articles (trial)")
    p.add_argument("--refresh", action="store_true", help="download the pages again")
    args = p.parse_args()

    if not (OUT / "characters.json").exists() or not (OUT / "excluded.json").exists():
        raise SystemExit("run wiki.build_characters (this version) first")
    load = lambda name, default: json.loads((OUT / name).read_text(encoding="utf-8")) \
        if (OUT / name).exists() else default
    fetch = lambda title: fetch_page(title, args.refresh, "es")
    print("Episode titles in both languages (cached after the first run)...")
    eps = episodes()
    links = []
    for title in LIST_PAGES:
        page = fetch(title)
        if page is None:
            print(f"[warn] list page not found: {title}")
            continue
        links += candidate_links(page["html"])
    links = list(dict.fromkeys(links))
    if not links:
        raise SystemExit("no links found in the Spanish list pages")
    print(f"{len(links)} links in the list pages")
    b = SpanishBuilder(eps, load("characters.json", {}), load("excluded.json", []),
                       load("overrides.json", {}), fetch)
    b.run(links, langlinks(links, "es", "en"), args.max_pages)
    docs = b.docs()
    (OUT / "characters_es.json").write_text(
        json.dumps(b.chars, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "docs_es.jsonl").write_text(
        "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in docs), encoding="utf-8")
    (OUT / "report_es.md").write_text(b.report(docs), encoding="utf-8")
    print(f"\n{len(b.chars)} articles included | {len(b.excluded)} excluded | "
          f"{len(b.undecided)} undecided | {len(b.skipped)} links that are no character\n"
          f"{len(docs)} documents -> {OUT}/docs_es.jsonl\nCheck {OUT}/report_es.md")


if __name__ == "__main__":
    main()
