"""Rendered HTML of Wikipedia articles through the MediaWiki API, disk-cached.
Text (c) Wikipedia contributors, CC BY-SA 4.0."""
import hashlib
import json
import urllib.parse

from spanish_align.config import CACHE_DIR
from spanish_align.fetch_synopses import _api, category_members

PAGE_CACHE = CACHE_DIR / "wiki_pages"


def api_url(lang: str) -> str:
    return f"https://{lang}.wikipedia.org/w/api.php"


def page_url(title: str, lang: str = "en") -> str:
    return f"https://{lang}.wikipedia.org/wiki/" + urllib.parse.quote(
        title.replace(" ", "_"), safe="_(),!'")


def fetch_page(title: str, refresh: bool = False, lang: str = "en") -> dict | None:
    """{'title' (after redirects), 'html'}; None if the page does not exist."""
    PAGE_CACHE.mkdir(parents=True, exist_ok=True)
    key = title if lang == "en" else f"{lang}:{title}"
    cache = PAGE_CACHE / (hashlib.sha1(key.encode("utf-8")).hexdigest() + ".json")
    if cache.exists() and not refresh:
        return json.loads(cache.read_text(encoding="utf-8"))
    data = _api({"action": "parse", "page": title, "redirects": 1, "prop": "text",
                 "disableeditsection": 1, "disabletoc": 1}, api=api_url(lang))
    parsed = data.get("parse")
    if not parsed or not parsed.get("text"):
        return None
    page = {"title": parsed["title"], "html": parsed["text"]}
    cache.write_text(json.dumps(page, ensure_ascii=False), encoding="utf-8")
    return page


def episode_titles(seasons) -> list[str]:
    """Article titles of the episodes of those seasons (to recognise later content)."""
    PAGE_CACHE.mkdir(parents=True, exist_ok=True)
    out = []
    for season in seasons:
        cache = PAGE_CACHE / f"category_season_{season}.json"
        if cache.exists():
            titles = json.loads(cache.read_text(encoding="utf-8"))
        else:
            titles = category_members(season)
            if titles:
                cache.write_text(json.dumps(titles, ensure_ascii=False), encoding="utf-8")
        out += titles
    return out


def langlinks(titles: list[str], source: str, target: str, api=_api) -> dict[str, str]:
    """{title in the source wiki: title of the same subject in the target one};
    titles without a counterpart are left out. 50 titles per request, cached."""
    PAGE_CACHE.mkdir(parents=True, exist_ok=True)
    cache = PAGE_CACHE / f"langlinks_{source}_{target}.json"
    known = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    todo = [t for t in dict.fromkeys(titles) if t not in known]
    for i in range(0, len(todo), 50):
        batch, cont = todo[i:i + 50], {}
        moved, found = {}, {}
        while True:
            data = api({"action": "query", "titles": "|".join(batch), "redirects": 1,
                        "prop": "langlinks", "lllang": target, "lllimit": 500, **cont},
                       api=api_url(source))
            q = data.get("query", {})
            for step in ("normalized", "redirects"):
                moved.update({r["from"]: r["to"] for r in q.get(step, [])})
            for page in q.get("pages", []):
                for link in page.get("langlinks", []):
                    found[page["title"]] = link["title"]
            cont = data.get("continue", {})
            if not cont:
                break
        for title in batch:
            final = moved.get(title, title)
            known[title] = found.get(moved.get(final, final))
        cache.write_text(json.dumps(known, ensure_ascii=False), encoding="utf-8")
    return {t: known[t] for t in titles if known.get(t)}
