"""Spanish articles and partial name search, on synthetic pages (no network)."""
import pytest

pytest.importorskip("bs4")

from kg.build import find_characters
from wiki import fetch, filters, spanish
from wiki.build_spanish import SpanishBuilder, candidate_links

EPS = filters.Episodes({"Bart the Genius": 1, "Bart el genio": 1}, ["Rancho Relaxo"])


def page(title, body):
    return {"title": title, "html": f'<div class="mw-parser-output">{body}</div>'}


def character(title, extra):
    return page(title, f"<p>{title} es un personaje de la serie Los Simpson.</p>{extra}")


PAGES = {p["title"]: p for p in (
    character("Barney Gumble", "<p>Barney es amigo de Homer desde joven. Su voz en inglés es de "
              "Dan Castellaneta. En la decimoquinta temporada deja de beber.</p>"
              "<h2>Creación</h2><p>Texto sobre como se dibujó el personaje.</p>"),
    character("Antiguo", "<p>Su primera aparición fue en «Bart el genio» como alumno.</p>"),
    character("Moderno", "<p>Hizo su debut en la temporada 20 de la serie.</p>"),
    character("Incierto", "<p>Vive en Springfield con su familia numerosa.</p>"),
    page("Springfield", "<p>Springfield es la ciudad de Los Simpson.</p>"))}


def test_spanish_season_cut_and_filters():
    english = {"barney-gumble": {"id": "barney-gumble", "name": "Barney Gumble", "page": None}}
    b = SpanishBuilder(EPS, english, ["Newcomer"], fetch=PAGES.get)
    b.run([*PAGES, "Nuevo"], {"Barney Gumble": "Barney Gumble", "Nuevo": "Newcomer"})
    assert set(b.chars) == {"barney-gumble", "antiguo"}
    assert b.chars["barney-gumble"]["id"] == "barney-gumble"
    assert [n for n, _ in b.excluded] == ["Moderno", "Nuevo"]
    assert [n for n, _ in b.undecided] == ["Incierto"] and [x.split(" [")[0] for x in b.skipped] == ["Springfield"]
    text = " ".join(d["text"] for d in b.docs())
    assert "amigo de Homer" in text
    for banned in ("Castellaneta", "decimoquinta", "dibujó"):
        assert banned not in text


def test_debut_by_date_and_links():
    secs = [{"paragraphs": [{"text": "Hizo su debut el 17 de diciembre de 1989."}]}]
    assert spanish.debut_status(secs, {}, EPS)[0] is True
    assert candidate_links('<div><a href="/wiki/Moe_Szyslak">Moe</a>'
                           '<a href="/w/index.php?title=X">x</a></div>') == ["Moe Szyslak"]


def test_langlinks_follow_redirects(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "PAGE_CACHE", tmp_path)
    reply = {"query": {"redirects": [{"from": "Barney", "to": "Barney Gumble"}],
                       "pages": [{"title": "Barney Gumble",
                                  "langlinks": [{"lang": "en", "title": "Barney Gumble"}]}]}}
    got = fetch.langlinks(["Barney", "Nadie"], "es", "en", api=lambda p, api: reply)
    assert got == {"Barney": "Barney Gumble"}


def test_partial_name():
    nodes = [{"type": "character", "name": n} for n in
             ("Homer Simpson", "Marge Simpson", "Otto")]
    assert [n["name"] for n in find_characters(nodes, "homer")] == ["Homer Simpson"]
    assert len(find_characters(nodes, "Simpson")) == 2
    assert [n["name"] for n in find_characters(nodes, "hom")] == ["Homer Simpson"]


def test_english_counterpart_is_enough():
    english = {"bart-simpson": {"id": "bart-simpson", "name": "Bart Simpson", "page": None}}
    odd = page("Bart Simpson", "<p>Texto sin la frase habitual sobre el rol.</p>")
    b = SpanishBuilder(EPS, english, [], fetch={"Bart Simpson": odd}.get)
    b.run(["Bart Simpson"], {"Bart Simpson": "Bart Simpson"})
    assert "bart-simpson" in b.chars and not b.skipped
