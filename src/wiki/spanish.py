"""Spanish versions of the filters: sections, sentences about the production,
later content and the debut of a character."""
import datetime as dt
import re

from . import filters

SKIP = re.compile(
    r"creaci|concep|diseñ|doblaje|\bvo(?:z|ces)\b|desarrollo|recepci|cr[ií]tic|cultur|"
    r"mercha|comercial|referencia|enlaces|v[eé]ase|^notas|bibliograf|premio|videojueg|"
    r"producci|censura|controvers|pol[eé]mica|popularidad|impacto|legado|otros medios|"
    r"fuentes|curiosidades", re.I)

PRODUCTION = re.compile(
    r"\bdobla(?:je|do|da|dor|dora|dores)?\b|\bdobla\b|presta(?:ba)? (?:su |la )?voz|"
    r"\bvoz (?:original|en (?:inglés|español|Hispanoamérica|España|Latinoamérica))|"
    r"\bpone (?:la )?voz|\bla voz de .{1,40}\bes\b|act(?:or|riz|ores) de voz|"
    r"\binterpretad[oa] por|Castellaneta|Julie Kavner|Nancy Cartwright|Yeardley Smith|"
    r"Hank Azaria|Harry Shearer|Pamela Hayden|Tress MacNeille|Groening|\bguionistas?\b|"
    r"\bproductor(?:es|a)?\b|\banimadores\b|James L\. Brooks|Al Jean|Mike Scully|"
    r"\bEmmys?\b|\bpremios? (?:Annie|Emmy)|\bcr[ií]tic[oa]s\b|\bemiti|\bemisi[oó]n|"
    r"\bestren|audiocomentario|\bDVD\b|\bentrevista|mercha|Tracey Ullman|"
    r"\b(?:cadena|canal) Fox\b|\brevista\b", re.I)

_SEASONS = ("primera segunda tercera cuarta quinta sexta séptima octava novena décima "
            "undécima duodécima").split()
_LATE = re.compile(
    r"\b(?:decim\w{3,}|decimo\s\w+|vig[eé]sim\w+(?:\s\w+)?|trig[eé]sim\w+(?:\s\w+)?)\s+"
    r"temporada|Los Simpson:? la pel[ií]cula|\b20(?:0[2-9]|[1-9]\d)\b", re.I)
_SEASON_NUM = re.compile(r"\btemp(?:orada|\.)\s*(\d{1,2})\b|\b(\d{1,2})\.?[ªº]\s*temporada", re.I)
_QUOTED = re.compile(r'["«]([^"«»]{3,80}?)[,.]?["»]')
_DEBUT = re.compile(r"primera aparici[oó]n|\bdebut|apareci[oó] por primera vez|"
                    r"aparece por primera vez", re.I)
_MONTHS = ("enero febrero marzo abril mayo junio julio agosto septiembre octubre "
           "noviembre diciembre").split()


def quoted(text: str) -> list[str]:
    return _QUOTED.findall(text)


def _season_numbers(text: str) -> list[int]:
    return [int(a or b) for a, b in _SEASON_NUM.findall(text)]


def late_reason(text: str, eps) -> str | None:
    m = _LATE.search(text)
    if m:
        return m.group(0)
    for n in _season_numbers(text):
        if n > filters.MAX_SEASON:
            return f"temporada {n}"
    return next((t for t in quoted(text) if eps.is_late(t)), None)


def late_reference(ref: str, eps) -> bool:
    if any(eps.is_late(t) for t in quoted(ref)):
        return True
    return "Simpson" in ref and any(n > filters.MAX_SEASON for n in _season_numbers(ref))


RULES = filters.Rules(SKIP, PRODUCTION, late_reason, late_reference, "Los Simpson")


def parse_date(text: str) -> dt.date | None:
    m = re.search(rf"\b(\d{{1,2}}) de ({'|'.join(_MONTHS)}) de (\d{{4}})", text, re.I)
    if not m:
        return None
    try:
        return dt.date(int(m.group(3)), _MONTHS.index(m.group(2).lower()) + 1, int(m.group(1)))
    except ValueError:
        return None


def debut_status(secs: list[dict], box: dict, eps) -> tuple[bool | None, str]:
    """(included?, why) from what the article says about the first appearance."""
    texts = [v["text"] for k, vals in box.items() if _DEBUT.search(k) for v in vals]
    for sec in secs:
        for par in sec["paragraphs"]:
            texts += [s for s in filters.split_sentences(par["text"]) if _DEBUT.search(s)]
    for text in texts:                       # the first statement that settles it
        for title in quoted(text):
            season = eps.season_of(title)
            if season is not None:
                return season <= filters.MAX_SEASON, f"debut in {title!r}, season {season}"
            if eps.is_late(title):
                return False, f"debut in the later episode {title!r}"
        numbers = _season_numbers(text) + [
            i for i, w in enumerate(_SEASONS, 1) if re.search(rf"\b{w} temporada", text, re.I)]
        if numbers:
            return numbers[0] <= filters.MAX_SEASON, f"debut in season {numbers[0]}"
        date = parse_date(text)
        if date:
            return date < filters.CUTOFF, f"debut on {date.isoformat()}"
        if late_reason(text, eps):
            return False, f"debut sentence mentions {late_reason(text, eps)!r}"
    return None, "the article does not say clearly when the character first appears"
