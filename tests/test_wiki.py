"""Wikipedia characters and graph, on a small synthetic page (no network)."""
import pytest

pytest.importorskip("bs4")

from kg import build as kg
from kg import llm_extract
from wiki import filters, parse
from wiki.build_characters import Builder

EPS = filters.Episodes({"Bart the Genius": 1, "Oh Brother, Where Art Thou?": 2},
                       ["Dude, Where's My Ranch?"])

LIST = """<div class="mw-parser-output"><table class="wikitable">
<tr><th>Character</th><th>Voice actor(s)</th><th>Character's role</th><th>Episode debut</th>
<th>Original air dates</th></tr>
<tr><th><a href="/wiki/Homer_Simpson">Homer Simpson</a></th><td>Dan Castellaneta</td>
<td>Father of Bart.</td><td>"Good Night"</td><td>April 19, 1987</td></tr>
<tr><td>Herb Powell</td><td>x</td><td>Homer's half-brother.</td>
<td>"Oh Brother, Where Art Thou?"</td><td>1991-02-21<sup>[1]</sup></td></tr>
<tr><td>Newcomer</td><td>x</td><td>A late one.</td><td>"Later"</td><td>2005-01-01</td></tr>
<tr><td>Mystery</td><td>x</td><td>Unknown.</td><td></td><td></td></tr>
</table></div>"""

HOMER = """<div class="mw-parser-output">
<table class="infobox"><tr><th>Voiced by</th><td>Dan Castellaneta</td></tr>
<tr><th>Occupation</th><td>Safety inspector</td></tr>
<tr><th>Family</th><td><ul><li><a href="/wiki/Herb_Powell">Herb Powell</a> (paternal half-brother)</li>
<li>Abbey (paternal half-sister; in "Dude, Where's My Ranch?")</li></ul></td></tr></table>
<p>Homer Simpson is the father of the family. He is voiced by Dan Castellaneta.
In the fifteenth season he moves away.</p>
<h2>Role in The Simpsons</h2>
<p>Homer met <a href="/wiki/Herb_Powell">Herb</a> in "Oh Brother, Where Art Thou?". Mr. Burns is his boss.</p>
<p>He adopts a pet pig and keeps it.<sup class="reference"><a href="#n1">[2]</a></sup></p>
<h2>Character</h2><h3>Creation</h3><p>This is about drawing him on paper.</p>
<h3>Personality</h3><p>Homer is lazy and loves donuts a lot.</p>
<h2>Reception</h2><p>People like this character very much.</p>
<ol class="references"><li id="n1">"Dude, Where's My Ranch?". The Simpsons. Season 14.</li></ol></div>"""

FAMILY = """<div class="mw-parser-output"><p>The Simpson family lives in Springfield town.</p>
<h2>Relatives</h2><h3>Herb Powell</h3><p>Herb owned a car company once.</p>
<h3>Great Aunt</h3><p>She appears in "Bart the Genius" for a moment.</p>
<h3>Abbey Simpson</h3><p>Abbey appears in "Dude, Where's My Ranch?" with Homer.</p></div>"""


def built(**kw):
    pages = {"Homer Simpson": {"title": "Homer Simpson", "html": HOMER}}
    b = Builder(EPS, pages.get, **kw)
    rows = b.from_list(LIST)
    b.from_pages(b.from_family(FAMILY, rows), None)
    return b


def test_table_and_debut_cut():
    rows = parse.character_table(parse.soup_of(LIST))
    assert [r["name"] for r in rows] == ["Homer Simpson", "Herb Powell", "Newcomer", "Mystery"]
    assert rows[0]["page"] == "Homer Simpson" and rows[1]["air_date"].year == 1991
    b = built()
    assert set(b.chars) == {"homer-simpson", "herb-powell", "simpson-family", "great-aunt"}
    assert {n for n, _ in b.excluded} == {"Newcomer", "Abbey Simpson"}
    assert [n for n, _ in b.undecided] == ["Mystery"]
    assert "mystery" in built(overrides={"include": ["Mystery"]}).chars


def test_rowspan_is_expanded():
    html = """<table><tr><th>Character</th><th>Original air date</th></tr>
    <tr><td>A</td><td rowspan="2">1990-01-14</td></tr><tr><td>B</td></tr></table>"""
    rows = parse.character_table(parse.soup_of(html))
    assert [(r["name"], r["air_date"].year) for r in rows] == [("A", 1990), ("B", 1990)]


def test_only_in_universe_text_up_to_season_12():
    b = built()
    text = " ".join(d["text"] for d in b.docs())
    assert "loves donuts" in text and "Mr. Burns is his boss" in text and "car company" in text
    for banned in ("Castellaneta", "fifteenth", "pet pig", "drawing him", "like this character",
                   "Abbey", "1987"):
        assert banned not in text, banned
    assert "Voiced by" not in b.chars["homer-simpson"]["infobox"]


def test_graph_and_llm_reply():
    nodes, edges, _ = kg.build(built().chars)
    rel = {(e["source"], e["relation"], e["target"]) for e in edges}
    assert ("character:homer-simpson", "relative", "character:herb-powell") in rel
    assert ("character:homer-simpson", "occupation", "occupation:safety-inspector") in rel
    assert any(r == "debut_in" for _, r, _ in rel)
    ids = {n["name"].lower(): n["id"] for n in nodes if n["type"] == "character"}
    reply = ('```json\n[{"source":"Homer Simpson","relation":"friend","target":"Herb Powell"},'
             '{"source":"Homer Simpson","relation":"friend","target":"Nobody"}]\n```')
    got, _ = llm_extract.parse_reply(reply, ids)
    assert len(got) == 1 and got[0]["origin"] == "llm"


def test_cast_in_parentheses_does_not_drop_the_sentence():
    text = ("Jacqueline (nee Gurney, voiced by Julie Kavner) is the mother of Marge. "
            "Amber (voiced by Pamela Hayden) was a wife.")
    kept, dropped = filters.filter_paragraph({"text": text}, EPS)
    assert kept == "Jacqueline (nee Gurney) is the mother of Marge. Amber was a wife."
    assert not dropped


def test_cast_entries_and_nicknames():
    b = Builder(EPS, {}.get)
    b.add("Grampa Simpson", page="Abraham Simpson II")
    assert b.match("Abe Simpson") == "grampa-simpson"
    entries = [{"text": t, "refs": []} for t in (
        "Rita LaFleur (voiced by Anika Noni Rose) - Rita is a singer.",
        'Amber (voiced by Pamela Hayden) - Amber appears in "Bart the Genius".',
        "Abe Simpson (voiced by Dan Castellaneta) - the grandfather.")]
    assert [e["text"].split()[0] for e in b.cast_entries(entries)] == ["Amber", "Abe"]
