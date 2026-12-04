"""HTML of an article -> sections, infobox, character table. No network."""
import datetime as dt
import re
import urllib.parse

from bs4 import BeautifulSoup

from spanish_align.fetch_synopses import normalize_text

# boxes and decorations that are never article prose
_JUNK = ("style, script, .mw-editsection, .navbox, .metadata, .ambox, .thumb, figure, "
         ".mw-empty-elt, .noprint, .shortdescription, .sidebar, .quotebox")
_MONTHS = ("january february march april may june july august september october "
           "november december").split()


def clean(text: str) -> str:
    text = re.sub(r"\[\s*(?:\d+|[a-z]|note \d+|citation needed)\s*\]", "", text)
    text = re.sub(r"\s+", " ", normalize_text(text)).strip()
    return re.sub(r"\s+([,.;:)])", r"\1", text).replace("( ", "(")


def link_title(a) -> str | None:
    """Article title of an internal link without section anchor; None otherwise."""
    href = a.get("href", "")
    if not href.startswith("/wiki/") or "#" in href:
        return None
    title = urllib.parse.unquote(href[len("/wiki/"):]).replace("_", " ")
    return None if re.match(r"(File|Category|Help|Wikipedia|Template|Portal|Special):", title) else title


def _links(node) -> list[dict]:
    return [{"text": clean(a.get_text()), "title": link_title(a)}
            for a in node.find_all("a") if link_title(a)]


def _text(node) -> str:
    node = BeautifulSoup(str(node), "html.parser")
    for x in node.select("sup, .reference, style"):
        x.decompose()
    return clean(node.get_text(" " if node.find("br") else ""))


def soup_of(html: str):
    soup = BeautifulSoup(html, "html.parser")
    for x in soup.select(_JUNK):
        x.decompose()
    return soup


def sections(soup) -> list[dict]:
    """[{path: [headings], paragraphs: [{text, refs: [str]}], links, main: [titles]}]
    in page order; the lead has an empty path. 'refs' holds the text of the
    footnotes cited in the paragraph; 'main' the 'Main article:' targets."""
    notes = {li.get("id"): clean(li.get_text(" "))
             for li in soup.select("ol.references li") if li.get("id")}
    root = soup.select_one(".mw-parser-output") or soup
    out = [{"path": [], "paragraphs": [], "links": [], "main": []}]
    stack: list[tuple[int, str]] = []
    for el in root.find_all(["h2", "h3", "h4", "h5", "p", "ul", "ol", "dl", "div"]):
        if el.find_parent(["table", "ul", "ol", "dl"]):
            continue
        if el.name[0] == "h":
            level = int(el.name[1])
            stack = [(l, h) for l, h in stack if l < level] + [(level, _text(el))]
            out.append({"path": [h for _, h in stack], "paragraphs": [], "links": [], "main": []})
            continue
        cur = out[-1]
        if el.name == "div":
            if "hatnote" in el.get("class", []) and re.match(r"\s*Main article", el.get_text()):
                cur["main"] += [x["title"] for x in _links(el)]
            continue
        if "references" in el.get("class", []):
            continue
        for item in ([el] if el.name == "p" else el.find_all(["li", "dd"], recursive=False)):
            text = _text(item)
            if len(text.split()) < 4:
                continue
            refs = [notes.get(a.get("href", "").lstrip("#"), "")
                    for a in item.select("sup.reference a")]
            cur["paragraphs"].append({"text": text, "refs": [r for r in refs if r]})
            cur["links"] += _links(item)
    return out


def infobox(soup) -> dict[str, list[dict]]:
    """{label: [{text, links}]}: one entry per list item / line of the value."""
    box = soup.select_one("table.infobox")
    if not box:
        return {}
    out = {}
    for tr in box.find_all("tr"):
        th, td = tr.find("th", recursive=False), tr.find("td", recursive=False)
        if not th or not td:
            continue
        items = td.find_all("li")
        if not items:
            pieces = re.split(r"<br\s*/?>", td.decode_contents())
            items = [BeautifulSoup(p, "html.parser") for p in pieces]
        values = [{"text": _text(i), "links": _links(i)} for i in items]
        out[_text(th)] = [v for v in values if v["text"]]
    return out


def parse_date(text: str) -> dt.date | None:
    """First date in the text: 1990-02-25, February 25, 1990 or 25 February 1990."""
    m = re.search(r"(19|20)\d\d-\d\d-\d\d", text)
    if m:
        try:
            return dt.date.fromisoformat(m.group(0))
        except ValueError:
            return None
    names = "|".join(_MONTHS)
    for pat, order in ((rf"\b({names})\s+(\d{{1,2}}),\s*(\d{{4}})", "mdy"),
                       (rf"\b(\d{{1,2}})\s+({names})\s+(\d{{4}})", "dmy")):
        m = re.search(pat, text, re.I)
        if m:
            g = m.groups()
            month, day = (g[0], g[1]) if order == "mdy" else (g[1], g[0])
            try:
                return dt.date(int(g[2]), _MONTHS.index(month.lower()) + 1, int(day))
            except ValueError:
                return None
    return None


def _grid(table) -> list[list]:
    """Table rows as lists of cells, with rowspan and colspan expanded."""
    grid, pending = [], {}
    for tr in table.find_all("tr"):
        if tr.find_parent("table") is not table:
            continue
        cells = iter(tr.find_all(["td", "th"], recursive=False))
        row, col = [], 0
        while True:
            if col in pending:
                cell, left = pending.pop(col)
                if left > 1:
                    pending[col] = (cell, left - 1)
                row.append(cell); col += 1
                continue
            cell = next(cells, None)
            if cell is None:
                if any(c > col for c in pending):
                    row.append(None); col += 1
                    continue
                break
            span = lambda a: int(re.sub(r"\D", "", str(cell.get(a, 1))) or 1)
            for _ in range(span("colspan")):
                if span("rowspan") > 1:
                    pending[col] = (cell, span("rowspan") - 1)
                row.append(cell); col += 1
        grid.append(row)
    return grid


def character_table(soup) -> list[dict]:
    """Rows of the tables that have a 'Character' and a debut / air date column.
    The voice actor column is never read."""
    out = []
    for table in soup.find_all("table"):
        grid = _grid(table)
        if not grid:
            continue
        head = [_text(c).lower() if c is not None else "" for c in grid[0]]
        col = lambda *keys: next((i for i, h in enumerate(head)
                                  if any(k in h for k in keys)), None)
        name, role = col("character"), col("role", "description")
        debut, date = col("debut", "first appear"), col("air date", "airdate")
        if name is None or (debut is None and date is None):
            continue
        for row in grid[1:]:
            get = lambda i: row[i] if i is not None and i < len(row) else None
            cell = get(name)
            if cell is None or cell.name == "th" and _text(cell).lower() == "character":
                continue
            raw = _text(cell)
            title = re.sub(r"[†‡*]+", "", raw).strip()
            if not title or title.lower() == "character":
                continue
            link = next((x["title"] for x in _links(cell)), None)
            debut_cell = get(debut)
            episode = _text(debut_cell).strip(' "') if debut_cell is not None else ""
            quoted = re.search(r'"([^"]+)"', _text(debut_cell) if debut_cell is not None else "")
            dates = " ".join(get(i).get_text(" ") for i in (date, debut) if get(i) is not None)
            out.append({"name": title, "page": link,
                        "role": _text(get(role)) if get(role) is not None else "",
                        "debut_episode": (quoted.group(1) if quoted else episode) or None,
                        "air_date": parse_date(dates)})
    return out
