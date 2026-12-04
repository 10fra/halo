"""Extract strictly text-grounded correspondence header fields from WeGA TEI XML."""
from __future__ import annotations

import datetime
import re
import xml.etree.ElementTree as ET
from typing import Iterator

from tei_spec import normalize_whitespace

TEI_NS = "{http://www.tei-c.org/ns/1.0}"

DROP_ELEMENTS = frozenset({
    "note",
    "notatedMusic",
    "graphic",
    "figure",
    "fw",
    "milestone",
    "del",
    "gap",
    "supplied",
})
CHOICE_PREFERENCE = ("abbr", "sic", "orig")

MONTH_MAP = [
    (1, r"(?:jan\w*|jän\w*|jen\w*)"),
    (2, r"(?:feb\w*|hornung)"),
    (3, r"(?:mär\w*|maer\w*|mar\w*|merz)"),
    (4, r"(?:apr\w*)"),
    (5, r"(?:mai|may)"),
    (6, r"(?:jun\w*)"),
    (7, r"(?:jul\w*)"),
    (8, r"(?:aug\w*)"),
    (9, r"(?:sep\w*|7b(?:er|r)?\.?|viiib(?:er|r)?\.?)"),
    (10, r"(?:okt\w*|oct\w*|8b(?:er|r)?\.?)"),
    (11, r"(?:nov\w*|9b(?:er|r)?\.?)"),
    (12, r"(?:dez\w*|dec\w*|xb(?:er|r)?\.?|10b(?:er|r)?\.?)"),
]
_MONTH_ALT = "|".join(f"(?P<m{m}>{pat})" for m, pat in MONTH_MAP)

_PAT_DMY_WORD = re.compile(
    rf"(?<!\d)(?P<d>[1-3]?\d)\s*(?:ten|sten|te|st|t\.?|\.)?\s*(?:{_MONTH_ALT})[.:]?\s*,?\s*"
    rf"(?:(?:früh|morgens|abends|nachts|mittags|nachmittags)[.,]?\s*)?(?P<y4>18\d{{2}})(?!\d)",
    re.IGNORECASE,
)
_PAT_DMY_NUM = re.compile(
    r"(?<!\d)(?P<d>[1-3]?\d)\s*[/.\-]\s*(?P<m>0?[1-9]|1[0-2])\s*[/.\-\s]\s*(?:'?(?P<y2>\d{2})|(?P<y4>18\d{2}))(?!\d)"
)
_PAT_DMY_WORD_Y2 = re.compile(
    rf"(?<!\d)(?P<d>[1-3]?\d)\s*(?:ten|sten|te|st|t\.?|\.)?\s*(?:{_MONTH_ALT})[.:]?\s*,?\s*'?(?P<y2>\d{{2}})(?:\.|\b)",
    re.IGNORECASE,
)

_TITLE_ONLY_RE = re.compile(
    r"^(?:(?:mein|meine|meinem|meinen|lieber|liebe|theurer|theure|verehrter|verehrteste[rn]?|hochgeehrte[rn]?|"
    r"hochwürdige[rn]?|wohlgebohr?ne[rn]?|hochwohlgebohr?ne[rn]?|ew\.?|euer|eure|ihre|ihr|seiner|sr\.?|"
    r"herrn?|frau|fräulein|madame|mad\.?|mademoiselle|mlle\.?|dem\.?|monsieur|mr\.?|"
    r"graf|gräfin|baron|baronin|freiherr|freifrau|fürst|fürstin|herzog|herzogin|prinz|prinzessin|"
    r"könig|königin|kaiser|hoheit|durchlaucht|excellenz|exzellenz|gnaden|majestät|"
    r"doktor|doctor|dr\.?|professor|prof\.?|hofrath?|direktor|director|musikdirektor|kapellmeister(?:in)?|"
    r"intendant|minister|rath?|secretair|sekretär|freund(?:in)?|bruder|schwester|vater|mutter|onkel|tante|"
    r"vetter|cousin[e]?|college|kollege|gönner|herrschaften|und|des|der|dem|den|zu|von|an)\b[\s.,:;!?\-]*)+$",
    re.IGNORECASE,
)

_ABBREV_STEMS = frozenset({
    "fried", "friedr", "heinr", "hinr", "christ", "theod", "wilh", "aug", "georg",
    "joh", "johann", "carol", "ludw", "math", "ferd", "ferdin", "gottl", "gottfr",
    "rob", "ed", "fr", "hr", "prof", "dr", "mad", "mlle", "sr", "ew",
})
_NAME_PARTICLES = frozenset({"von", "van", "zu", "zum", "zur", "de", "du", "der", "den", "la", "le", "und", "sen", "jun"})


def local_name(tag: str) -> str:
    return tag[len(TEI_NS):] if tag.startswith(TEI_NS) else tag


def collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def iter_visible(el: ET.Element, target_tags: frozenset[str] | None = None) -> Iterator[ET.Element]:
    """Iterate over visible (non-dropped) elements in diplomatic reading order."""
    name = local_name(el.tag)
    if name in DROP_ELEMENTS:
        return
    if name == "choice":
        kids = {local_name(k.tag): k for k in el}
        for pick in CHOICE_PREFERENCE:
            if pick in kids:
                yield from iter_visible(kids[pick], target_tags)
                return
        if len(el):
            yield from iter_visible(el[0], target_tags)
        return
    if name == "app":
        lem = el.find(f"{TEI_NS}lem")
        if lem is not None:
            yield from iter_visible(lem, target_tags)
        return
    if target_tags is None or name in target_tags:
        yield el
    for child in el:
        yield from iter_visible(child, target_tags)


def plain_element_text(el: ET.Element) -> str:
    """Extract diplomatic plain text for header grounding inspection."""
    name = local_name(el.tag)
    if name in DROP_ELEMENTS:
        return ""
    if name in ("pb", "cb"):
        return "" if el.get("break") == "no" else " "
    if name in ("lb", "space"):
        return " "
    if name == "choice":
        kids = {local_name(k.tag): k for k in el}
        for pick in CHOICE_PREFERENCE:
            if pick in kids:
                return plain_element_text(kids[pick])
        return plain_element_text(el[0]) if len(el) else ""
    if name == "app":
        lem = el.find(f"{TEI_NS}lem")
        return plain_element_text(lem) if lem is not None else ""
    parts = [collapse_ws(el.text) if el.text else ""]
    for child in el:
        parts.append(plain_element_text(child))
        if child.tail:
            parts.append(collapse_ws(child.tail))
    return "".join(parts)


def clean_surface_name(text: str) -> str:
    text = normalize_whitespace(text).strip(",;!? ")
    if text.endswith(":"):
        last = text.rsplit(" ", 1)[-1]
        if len(last[:-1]) > 3:
            text = text[:-1].strip()
    if text.endswith("."):
        last = text.rsplit(" ", 1)[-1]
        core = last[:-1]
        has_vowel = bool(re.search(r"[aeiouäöüyAEIOUÄÖÜY]", core))
        if len(core) > 3 and has_vowel and core.lower() not in _ABBREV_STEMS:
            text = text[:-1].strip()
    return text


def parse_text_date(text: str) -> str:
    """Parse an explicit full 19th-century date (day, month, year) from dateline text."""
    for pat in (_PAT_DMY_WORD, _PAT_DMY_NUM, _PAT_DMY_WORD_Y2):
        m = pat.search(text)
        if not m:
            continue
        day = int(m.group("d"))
        month = int(m.group("m")) if pat is _PAT_DMY_NUM else next(i for i in range(1, 13) if m.group(f"m{i}"))
        year = int(m.group("y4")) if m.groupdict().get("y4") else 1800 + int(m.group("y2"))
        if not (1800 <= year <= 1899):
            continue
        try:
            datetime.date(year, month, day)
        except ValueError:
            continue
        return f"{year:04d}-{month:02d}-{day:02d}"
    return ""


def _name_candidates(header_name: str) -> list[str]:
    candidates: list[str] = []
    for part in header_name.split(","):
        for tok in part.split():
            tok_clean = tok.strip(".,;:() ")
            if len(tok_clean) >= 3 and tok_clean.lower() not in _NAME_PARTICLES and not _TITLE_ONLY_RE.match(tok_clean):
                candidates.append(tok_clean)
    return candidates


def _match_person_in_containers(
    body: ET.Element,
    container_tags: tuple[str, ...],
    authority_refs: set[str],
    header_names: list[str],
    allow_plain_fallback: bool,
) -> str:
    for ct in container_tags:
        for cont in iter_visible(body, frozenset({ct})):
            for el in iter_visible(cont, frozenset({"persName", "orgName"})):
                ref = el.get("ref", "").rsplit("/", 1)[-1]
                txt = clean_surface_name(plain_element_text(el))
                if not txt or _TITLE_ONLY_RE.match(txt):
                    continue
                if authority_refs and ref in authority_refs:
                    return txt

    if header_names:
        for ct in container_tags[:2]:
            for cont in iter_visible(body, frozenset({ct})):
                for el in iter_visible(cont, frozenset({"persName", "orgName"})):
                    if el.get("ref"):
                        continue
                    txt = clean_surface_name(plain_element_text(el))
                    if not txt or _TITLE_ONLY_RE.match(txt):
                        continue
                    for hn in header_names:
                        surname = hn.split(",")[0].split()[-1].strip()
                        if len(surname) >= 3 and surname.lower() in txt.lower():
                            return txt

    if allow_plain_fallback and header_names:
        for ct in ("signed", "closer"):
            for cont in iter_visible(body, frozenset({ct})):
                vis_text = normalize_whitespace(plain_element_text(cont))
                for hn in header_names:
                    for cand in _name_candidates(hn):
                        m = re.search(rf"\b({re.escape(cand)})\b", vis_text)
                        if m:
                            return m.group(1)
    return ""


def extract_grounded_header(root: ET.Element, body: ET.Element) -> dict[str, str]:
    """Extract header fields strictly when explicitly stated in visible letter body text."""
    sent = root.find(f".//{TEI_NS}correspAction[@type='sent']")
    recv = root.find(f".//{TEI_NS}correspAction[@type='received']")

    s_date_el = sent.find(f"{TEI_NS}date") if sent is not None else None
    raw_when = s_date_el.get("when", "") if s_date_el is not None else ""

    s_pers_els = (sent.findall(f"{TEI_NS}persName") + sent.findall(f"{TEI_NS}orgName")) if sent is not None else []
    s_refs = {el.get("ref", "").rsplit("/", 1)[-1] for el in s_pers_els if el.get("ref")}
    s_names = [n for n in (normalize_whitespace("".join(el.itertext())) for el in s_pers_els) if n]

    s_place_els = (sent.findall(f"{TEI_NS}settlement") + sent.findall(f"{TEI_NS}placeName")) if sent is not None else []
    p_refs = {el.get("ref", "").rsplit("/", 1)[-1] for el in s_place_els if el.get("ref")}
    p_names = [n for n in (normalize_whitespace("".join(el.itertext())) for el in s_place_els) if n]

    r_pers_els = (recv.findall(f"{TEI_NS}persName") + recv.findall(f"{TEI_NS}orgName")) if recv is not None else []
    r_refs = {el.get("ref", "").rsplit("/", 1)[-1] for el in r_pers_els if el.get("ref")}
    r_names = [n for n in (normalize_whitespace("".join(el.itertext())) for el in r_pers_els) if n]

    r_place_els = (recv.findall(f"{TEI_NS}settlement") + recv.findall(f"{TEI_NS}placeName")) if recv is not None else []
    r_place_refs = {el.get("ref", "").rsplit("/", 1)[-1] for el in r_place_els if el.get("ref")}

    date_containers = list(iter_visible(body, frozenset({"dateline"})))
    opener_closer = list(iter_visible(body, frozenset({"opener", "closer"})))
    for cont in opener_closer:
        date_containers.extend(iter_visible(cont, frozenset({"date"})))
    place_containers = date_containers + opener_closer

    grounded_when = ""
    first_parsed = ""
    for dc in place_containers:
        parsed = parse_text_date(normalize_whitespace(plain_element_text(dc)))
        if not parsed:
            continue
        if not first_parsed:
            first_parsed = parsed
        if raw_when and parsed == raw_when:
            grounded_when = parsed
            break
    if not grounded_when and first_parsed:
        grounded_when = first_parsed

    grounded_place = ""
    for dc in place_containers:
        for el in iter_visible(dc, frozenset({"settlement", "placeName"})):
            ref = el.get("ref", "").rsplit("/", 1)[-1]
            txt = clean_surface_name(plain_element_text(el))
            if not txt:
                continue
            if p_refs and ref in p_refs:
                grounded_place = txt
                break
            if not ref and p_names and any(
                pn.split("/")[0].split("(")[0].strip().lower() in txt.lower() for pn in p_names
            ):
                grounded_place = txt
                break
        if grounded_place:
            break
    if not grounded_place and p_names:
        for dc in place_containers:
            dt = normalize_whitespace(plain_element_text(dc))
            for pn in p_names:
                base = pn.split("/")[0].split("(")[0].strip()
                if len(base) >= 3:
                    m = re.search(rf"\b({re.escape(base)})\b", dt, re.IGNORECASE)
                    if m:
                        grounded_place = m.group(1)
                        break
            if grounded_place:
                break
    if not grounded_place:
        for dc in date_containers:
            for sic_el in iter_visible(dc, frozenset({"sic"})):
                for el in iter_visible(sic_el, frozenset({"settlement", "placeName"})):
                    ref = el.get("ref", "").rsplit("/", 1)[-1]
                    txt = clean_surface_name(plain_element_text(el))
                    if txt and (not ref or ref not in r_place_refs):
                        grounded_place = txt
                        break
                if grounded_place:
                    break
            if grounded_place:
                break

    grounded_sender = _match_person_in_containers(
        body, ("signed", "closer", "postscript"), s_refs, s_names, allow_plain_fallback=True
    )
    grounded_addressee = _match_person_in_containers(
        body, ("address", "salute", "opener", "dateline", "closer"), r_refs, r_names, allow_plain_fallback=False
    )

    return {
        "when": grounded_when,
        "place": grounded_place,
        "sender": grounded_sender,
        "addressee": grounded_addressee,
    }
