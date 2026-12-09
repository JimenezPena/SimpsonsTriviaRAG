"""What gets in: content up to the last indexed season, about the fiction only."""
import datetime as dt
import re
from typing import Callable, NamedTuple

from spanish_align.fetch_synopses import _norm

MAX_SEASON = 12
CUTOFF = dt.date(2001, 5, 21)          # season 12 finale (aired May 20, 2001) + 1 day

# sections about the making or the impact of the show; their subsections go too
SKIP_SECTION = re.compile(
    r"creat|concept|design|voic|develop|recept|cultur|legacy|merchand|reference|"
    r"external|see also|^notes|further|bibliograph|award|accolade|popular|video game|"
    r"citation|source|footnote|influence|critic|production|casting|censor|controvers|"
    r"other media|in other|analysis|execution|origin of the name", re.I)

PRODUCTION = re.compile(
    r"\bvoiced\b|\bvoices?\s+(?:actor|actress|of|by|is|was)|Groening|\bwriters?\s+(?:of|for|on|had|have|wanted|felt|decided)|"
    r"\b(?:the )?(?:writing staff|producers?|showrunners?|animators?)\b|executive producer|"
    r"Castellaneta|Julie Kavner|Nancy Cartwright|Yeardley Smith|Hank Azaria|Harry Shearer|"
    r"Pamela Hayden|Tress MacNeille|Maggie Roswell|Marcia Wallace|Russi Taylor|"
    r"\bAl Jean\b|Mike Reiss|James L\. Brooks|Sam Simon|Matt Selman|David Mirkin|Mike Scully|"
    r"Bill Oakley|Josh Weinstein|\bEmmys?\b|Annie Award|\branked\b|\bcritics?\b|merchandis|"
    r"DVD|audio commentar|\binterview|broadcast|\bair(?:ed|ing|s)\b|premiered|"
    r"Tracey Ullman|TV Guide|Entertainment Weekly|Hollywood Walk|catchphrase.*dictionary|"
    r"Oxford English Dictionary|the character(?:'s)? (?:was|is|has been) (?:named|inspired|based|conceived|originally)",
    re.I)

_PARENS = re.compile(r"\s*\(((?:[^()]|\([^()]*\))*)\)")


def strip_production_parens(text: str, production: re.Pattern | None = None) -> str:
    """'(nee Gurney, voiced by Julie Kavner)' -> '(nee Gurney)': an aside about
    the cast must not take the whole sentence with it. Within each ';' part,
    everything from the comma clause that matches PRODUCTION on is removed."""
    production = production or PRODUCTION

    def clean(m):
        parts = []
        for part in m.group(1).split(";"):
            hit = production.search(part)
            if hit:
                part = part[:max(part.rfind(",", 0, hit.start()), 0)]
            if part.strip():
                parts.append(part.strip())
        if len(parts) == 0:
            return ""
        return m.group(0)[:m.group(0).index("(")] + "(" + "; ".join(parts) + ")"
    return _PARENS.sub(clean, text)


_ORDINALS = ("thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth "
             "twentieth thirtieth").split()
_LATE_WORDS = re.compile(
    r"\b(?:" + "|".join(_ORDINALS) + r"|(?:twenty|thirty)[- ]\w+(?:st|nd|rd|th))[- ]season|"
    r"The Simpsons Movie|\b20(?:0[2-9]|[1-9]\d)\b", re.I)
_SEASON_NUM = re.compile(r"\bseasons?\s+(\d{1,2})\b|\b(\d{1,2})(?:st|nd|rd|th)[- ]season", re.I)
_QUOTED = re.compile(r'"([^"]{3,80}?)[,.!?]?"')


class Episodes:
    """Titles of the episodes that are in (up to MAX_SEASON) and of the later ones."""

    def __init__(self, early: dict[str, int], late: list[str] = ()):
        self.early = {_norm(t): s for t, s in early.items()}
        self.late = {_norm(t) for t in late} - set(self.early)

    def season_of(self, title: str | None) -> int | None:
        return self.early.get(_norm(title or ""))

    def is_late(self, title: str) -> bool:
        key = _norm(title)
        return bool(key) and key in self.late

    def mentioned(self, text: str) -> list[str]:
        """Indexed episodes quoted in the text."""
        return [t for t in _QUOTED.findall(text) if self.season_of(t) is not None]


def late_reason(text: str, eps: Episodes) -> str | None:
    """Why the text talks about something after the cutoff (None if it does not)."""
    m = _LATE_WORDS.search(text)
    if m:
        return m.group(0)
    for a, b in _SEASON_NUM.findall(text):
        if int(a or b) > MAX_SEASON:
            return f"season {a or b}"
    return next((t for t in _QUOTED.findall(text) if eps.is_late(t)), None)


def late_reference(ref: str, eps: Episodes) -> bool:
    """A footnote that cites a later EPISODE (the year of a book or an
    article says nothing about the fiction, so it does not count)."""
    if any(eps.is_late(t) for t in _QUOTED.findall(ref)):
        return True
    return "The Simpsons" in ref and any(int(a or b) > MAX_SEASON
                                         for a, b in _SEASON_NUM.findall(ref))


def split_sentences(text: str) -> list[str]:
    protected = re.sub(r"\b(Mr|Mrs|Ms|Dr|Jr|Sr|Sra|Srta|Dra|St|Lt|Sgt|Prof|Rev|vs|L|J)\.", "\\1\x00", text)
    parts = re.split(r'(?:(?<=[.!?])|(?<=[.!?]["»]))\s+(?=[A-ZÁÉÍÓÚÑ¿¡«"(\'])', protected)
    return [p.replace("\x00", ".").strip() for p in parts if p.strip()]


class Rules(NamedTuple):
    """The language-dependent part of the filters."""
    skip: re.Pattern            # section headings left out
    production: re.Pattern      # sentences about the making of the show
    late: Callable              # (text, eps) -> reason or None
    late_ref: Callable          # (footnote, eps) -> bool
    show: str                   # name of the show as footnotes write it


EN = Rules(SKIP_SECTION, PRODUCTION, late_reason, late_reference, "The Simpsons")


def filter_paragraph(par: dict, eps: Episodes,
                     rules: Rules = EN) -> tuple[str, list[tuple[str, str]]]:
    """(kept text, [(reason, dropped sentence)]). A paragraph whose episode
    citations are all later ones is dropped whole."""
    cited = [r for r in par.get("refs", []) if '"' in r and rules.show in r]
    if cited and all(rules.late_ref(r, eps) for r in cited):
        return "", [("cites only later episodes", par["text"])]
    kept, dropped = [], []
    for s in split_sentences(strip_production_parens(par["text"], rules.production)):
        late = rules.late(s, eps)
        if late:
            dropped.append((f"later: {late}", s))
        elif rules.production.search(s):
            dropped.append(("production", s))
        else:
            kept.append(s)
    return " ".join(kept), dropped


def filter_sections(secs: list[dict], eps: Episodes,
                    rules: Rules = EN) -> tuple[list[dict], list]:
    out, dropped = [], []
    for sec in secs:
        if any(rules.skip.search(h) for h in sec["path"]):
            continue
        if sec["path"] and rules.late(" ".join(sec["path"]), eps):
            continue
        texts = []
        for par in sec["paragraphs"]:
            text, gone = filter_paragraph(par, eps, rules)
            dropped += gone
            if len(text.split()) >= 4:
                texts.append(text)
        if texts:
            out.append({"section": " > ".join(sec["path"]) or "Overview",
                        "text": "\n".join(texts), "links": sec["links"]})
    return out, dropped


def debut_status(name_row: dict, eps: Episodes) -> tuple[bool | None, str]:
    """(included?, why) for a row of the character table; None = cannot tell."""
    title, date = name_row.get("debut_episode"), name_row.get("air_date")
    season = eps.season_of(title)
    if season is not None:
        return season <= MAX_SEASON, f"debut episode in season {season}"
    if date is not None:
        return date < CUTOFF, f"first aired {date.isoformat()}"
    if title and eps.is_late(title):
        return False, "debut episode is a later one"
    return None, f"no air date and unknown debut episode {title!r}"
