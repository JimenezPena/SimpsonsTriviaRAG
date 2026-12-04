"""Rendered HTML of Wikipedia articles through the MediaWiki API, disk-cached.
Text (c) Wikipedia contributors, CC BY-SA 4.0."""
import hashlib
import json
import urllib.parse

from spanish_align.config import CACHE_DIR
from spanish_align.fetch_synopses import _api, category_members

PAGE_CACHE = CACHE_DIR / "wiki_pages"


def page_url(title: str) -> str:
    return "https://en.wikipedia.org/wiki/" + urllib.parse.quote(
        title.replace(" ", "_"), safe="_(),!'")


def fetch_page(title: str, refresh: bool = False) -> dict | None:
    """{'title' (after redirects), 'html'}; None if the page does not exist."""
    PAGE_CACHE.mkdir(parents=True, exist_ok=True)
    cache = PAGE_CACHE / (hashlib.sha1(title.encode("utf-8")).hexdigest() + ".json")
    if cache.exists() and not refresh:
        return json.loads(cache.read_text(encoding="utf-8"))
    data = _api({"action": "parse", "page": title, "redirects": 1, "prop": "text",
                 "disableeditsection": 1, "disabletoc": 1})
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
