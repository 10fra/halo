"""Parse WeGA TEI XML letters into clean plain text and reduced TEI targets."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from tei_spec import (
    ALLOWED_ELEMENTS,
    BODY_BLOCK_ELEMENTS,
    ENTITY_ELEMENTS,
    STRUCT_WITH_SIGNED,
    escape_xml_text,
    extract_body_items,
    format_tei_document,
    normalize_whitespace,
    plain_lines_from_tei_body,
    plain_text_from_tei_body,
    strip_tei_body,
)
from wega_header import (
    CHOICE_PREFERENCE,
    DROP_ELEMENTS,
    TEI_NS,
    collapse_ws,
    extract_grounded_header,
    local_name,
)

XML_ID_ATTR = "{http://www.w3.org/XML/1998/namespace}id"

KEEP_STRUCT = frozenset({
    "address",
    "addrLine",
    "opener",
    "closer",
    "dateline",
    "salute",
    "signed",
    "p",
    "postscript",
})
LINE_BREAK_BLOCKS = frozenset({"head", "l", "item", "row", "ab", "lg", "list", "table", "quote"})
ENTITY_MAP = {"persName": "persName", "settlement": "placeName", "placeName": "placeName"}


@dataclass
class ParsedLetter:
    letter_id: str
    source_file: str
    year: int
    addressee_keys: list[str]
    addressee_names: list[str]
    input_text: str
    target_tei: str
    gold_header: dict[str, str]
    gold_items: list[list[str]]


def _append_text(parent: ET.Element, text: str) -> None:
    if not text:
        return
    if len(parent) == 0:
        parent.text = (parent.text or "") + text
    else:
        parent[-1].tail = (parent[-1].tail or "") + text


def _append_lb(parent: ET.Element) -> None:
    lb = ET.SubElement(parent, "lb")
    lb.tail = ""


def _build_reduced_body_tree(src_body: ET.Element) -> ET.Element:
    """Convert WeGA <body> into a clean reduced-TEI <div> ElementTree."""
    div = ET.Element("div")

    def walk_into(src_el: ET.Element, target_parent: ET.Element, in_entity: bool, in_p: bool) -> None:
        name = local_name(src_el.tag)
        if name in DROP_ELEMENTS:
            return
        if name in ("pb", "cb"):
            if src_el.get("break") != "no":
                _append_text(target_parent, " ")
            return
        if name == "space":
            _append_text(target_parent, " ")
            return
        if name == "lb":
            _append_lb(target_parent)
            return
        if name == "choice":
            kids = {local_name(k.tag): k for k in src_el}
            for pick in CHOICE_PREFERENCE:
                if pick in kids:
                    walk_into(kids[pick], target_parent, in_entity, in_p)
                    return
            if len(src_el):
                walk_into(src_el[0], target_parent, in_entity, in_p)
            return
        if name == "app":
            lem = src_el.find(f"{TEI_NS}lem")
            if lem is not None:
                walk_into(lem, target_parent, in_entity, in_p)
            return

        mapped_entity = ENTITY_MAP.get(name)
        emit_tag: str | None = None
        next_in_entity = in_entity
        next_in_p = in_p

        if mapped_entity is not None:
            if not in_entity:
                emit_tag = mapped_entity
                next_in_entity = True
        elif name in KEEP_STRUCT:
            if name == "p" and in_p:
                _append_lb(target_parent)
            else:
                emit_tag = name
                if name == "p":
                    next_in_p = True

        if emit_tag is not None:
            dest = ET.SubElement(target_parent, emit_tag)
        else:
            dest = target_parent
            if name in LINE_BREAK_BLOCKS:
                _append_lb(dest)
            elif name == "cell":
                _append_text(dest, " ")

        if src_el.text:
            _append_text(dest, collapse_ws(src_el.text))
        for child in src_el:
            walk_into(child, dest, next_in_entity, next_in_p)
            if child.tail:
                _append_text(dest, collapse_ws(child.tail))

        if emit_tag is None:
            if name in LINE_BREAK_BLOCKS:
                _append_lb(dest)
            elif name == "cell":
                _append_text(dest, " ")

    if src_body.text:
        _append_text(div, collapse_ws(src_body.text))
    for child in src_body:
        walk_into(child, div, in_entity=False, in_p=False)
        if child.tail:
            _append_text(div, collapse_ws(child.tail))

    _wrap_loose_children_in_p(div)
    for ps in div.findall(".//postscript"):
        _wrap_loose_children_in_p(ps)
    _clean_tree(div)
    return div


def _wrap_loose_children_in_p(container: ET.Element) -> None:
    """Wrap any non-block inline text/elements directly inside <div> or <postscript> in <p>."""
    new_children: list[ET.Element] = []
    buf_p: ET.Element | None = None

    def flush() -> None:
        nonlocal buf_p
        if buf_p is not None:
            new_children.append(buf_p)
            buf_p = None

    def ensure_p() -> ET.Element:
        nonlocal buf_p
        if buf_p is None:
            buf_p = ET.Element("p")
        return buf_p

    if container.text and container.text.strip():
        _append_text(ensure_p(), container.text)
    container.text = ""

    for child in list(container):
        tail = child.tail or ""
        child.tail = ""
        if child.tag in KEEP_STRUCT:
            flush()
            new_children.append(child)
        else:
            ensure_p().append(child)
        if tail.strip():
            _append_text(ensure_p(), tail)
        elif tail and buf_p is not None:
            _append_text(buf_p, tail)

    flush()
    container[:] = new_children


def _has_text(el: ET.Element) -> bool:
    if el.text and el.text.strip():
        return True
    for c in el:
        if _has_text(c) or (c.tail and c.tail.strip()):
            return True
    return False


def _clean_tree(el: ET.Element) -> None:
    """Prune empty elements, push inline edge whitespace out, normalize spaces and <lb/>."""
    for child in list(el):
        if child.tag != "lb":
            _clean_tree(child)

    kept: list[ET.Element] = []
    for child in list(el):
        if child.tag != "lb" and not _has_text(child):
            tail = child.tail or ""
            if tail:
                if kept:
                    kept[-1].tail = (kept[-1].tail or "") + tail
                else:
                    el.text = (el.text or "") + tail
            continue
        kept.append(child)
    el[:] = kept

    for idx, child in enumerate(el):
        if child.tag in ENTITY_ELEMENTS:
            if child.text and child.text.startswith(" "):
                child.text = child.text.lstrip(" ")
                if idx == 0:
                    el.text = (el.text or "") + " "
                else:
                    el[idx - 1].tail = (el[idx - 1].tail or "") + " "
            if len(child) == 0 and child.text and child.text.endswith(" "):
                child.text = child.text.rstrip(" ")
                child.tail = " " + (child.tail or "")
            elif len(child) > 0 and child[-1].tail and child[-1].tail.endswith(" "):
                child[-1].tail = child[-1].tail.rstrip(" ")
                child.tail = " " + (child.tail or "")

    if el.text:
        el.text = re.sub(r" +", " ", el.text)
    for child in el:
        if child.tail:
            child.tail = re.sub(r" +", " ", child.tail)

    if el.tag in BODY_BLOCK_ELEMENTS:
        if el.text:
            el.text = el.text.lstrip(" ")
        while len(el) > 0 and el[0].tag == "lb" and not (el.text and el.text.strip()):
            tail = el[0].tail or ""
            el.remove(el[0])
            el.text = tail.lstrip(" ")
        while len(el) > 0 and el[-1].tag == "lb" and not (el[-1].tail and el[-1].tail.strip()):
            el.remove(el[-1])
        cleaned: list[ET.Element] = []
        for child in list(el):
            if child.tag == "lb":
                if cleaned:
                    cleaned[-1].tail = (cleaned[-1].tail or "").rstrip(" ")
                    if cleaned[-1].tag == "lb" and not cleaned[-1].tail:
                        cleaned[-1].tail = (child.tail or "").lstrip(" ")
                        continue
                else:
                    el.text = (el.text or "").rstrip(" ")
                child.tail = (child.tail or "").lstrip(" ")
            cleaned.append(child)
        el[:] = cleaned
        if len(el) > 0:
            # Pull immediate closing punctuation (e.g. "</signed>.") inside the preceding block.
            for child in el:
                if child.tag in KEEP_STRUCT and child.tail:
                    m_punct = re.match(r"^([.,;:!?]+)(.*)$", child.tail)
                    if m_punct:
                        _append_text(child, m_punct.group(1))
                        child.tail = m_punct.group(2).lstrip(" ")
            if el[0].tag in KEEP_STRUCT and el.text and not el.text.strip():
                el.text = ""
            for idx, child in enumerate(el):
                if child.tag in KEEP_STRUCT and child.tail and not child.tail.strip():
                    child.tail = ""
                if idx + 1 < len(el) and el[idx + 1].tag in KEEP_STRUCT and child.tail:
                    child.tail = child.tail.rstrip(" ")
            if el[0].tag in KEEP_STRUCT and el.text:
                el.text = el.text.rstrip(" ")
            if el[-1].tail:
                el[-1].tail = el[-1].tail.rstrip(" ")
        elif el.text:
            el.text = el.text.strip(" ")


def _serialize_element(el: ET.Element) -> str:
    """Serialize a clean reduced-TEI element deterministically with newlines around block boundaries."""
    if el.tag == "lb":
        return "<lb/>"
    parts: list[str] = []
    if el.text:
        parts.append(escape_xml_text(el.text))
    n_children = len(el)
    for idx, child in enumerate(el):
        is_block_child = child.tag in KEEP_STRUCT
        if is_block_child and parts and not parts[-1].endswith("\n"):
            parts.append("\n")
        parts.append(_serialize_element(child))
        tail = child.tail or ""
        has_following = bool(tail.strip()) or (idx + 1 < n_children)
        if is_block_child and has_following:
            parts.append("\n")
            tail = tail.lstrip(" ")
        if tail:
            parts.append(escape_xml_text(tail))
    inner = "".join(parts)
    if el.tag == "div":
        return inner.strip("\n")
    return f"<{el.tag}>{inner}</{el.tag}>"


def _extract_addressees(root: ET.Element, letter_id: str) -> tuple[list[str], list[str]]:
    """Extract all recipient authority keys (ref/key) and names from correspAction[@type='received']."""
    recv = root.find(f".//{TEI_NS}correspAction[@type='received']")
    keys: list[str] = []
    names: list[str] = []
    if recv is not None:
        for node in recv.iter():
            tag = local_name(node.tag)
            if tag not in ("persName", "orgName", "rs", "name"):
                continue
            if tag == "rs" and (node.get("type") or "") not in ("", "person", "persons", "org", "orgs"):
                continue
            # For <name> wrapper containing inner <persName>/<orgName>, extract inner nodes instead.
            if tag == "name" and any(local_name(c.tag) in ("persName", "orgName", "rs") for c in node):
                continue
            found_auth = False
            for attr in ("ref", "key"):
                raw_attr = (node.get(attr) or "").strip()
                if raw_attr:
                    for part in raw_attr.split():
                        tok = part.rsplit("/", 1)[-1].strip()
                        if tok:
                            keys.append(tok)
                            found_auth = True
            txt = normalize_whitespace("".join(node.itertext()))
            if txt:
                names.append(txt)
                if not found_auth:
                    keys.append(f"TEXT:{txt.lower()}")
    if not keys:
        keys = [f"UNKNOWN:{letter_id}"]
    return sorted(set(keys)), sorted(set(names))


def parse_wega_letter(xml_path: str, min_chars: int = 400, max_chars: int = 6000) -> ParsedLetter | None:
    """Parse one WeGA XML letter file; return None if ineligible."""
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return None

    lang = root.find(f".//{TEI_NS}langUsage/{TEI_NS}language")
    if lang is None or lang.get("ident") != "de":
        return None

    body = root.find(f".//{TEI_NS}text/{TEI_NS}body")
    if body is None:
        return None

    sent = root.find(f".//{TEI_NS}correspAction[@type='sent']")
    date_el = sent.find(f"{TEI_NS}date") if sent is not None else None
    when_any = ""
    if date_el is not None:
        when_any = (
            date_el.get("when")
            or date_el.get("from")
            or date_el.get("notBefore")
            or date_el.get("notAfter")
            or ""
        )
    yr_str = when_any[:4]
    if not (yr_str.isdigit() and 1800 <= int(yr_str) <= 1899):
        return None

    letter_id = root.get(XML_ID_ATTR) or xml_path.rsplit("/", 1)[-1][:-4]
    reduced_div = _build_reduced_body_tree(body)
    body_inner_xml = _serialize_element(reduced_div)
    if not body_inner_xml.strip():
        return None

    grounded_header = extract_grounded_header(root, body)
    target_tei = format_tei_document(grounded_header, body_inner_xml)

    parsed_root = ET.fromstring(target_tei)
    used_tags = {el.tag for el in parsed_root.iter()}
    assert used_tags <= ALLOWED_ELEMENTS, f"{letter_id}: disallowed tags {used_tags - ALLOWED_ELEMENTS}"
    parsed_body = parsed_root.find(".//body")
    assert parsed_body is not None, f"{letter_id}: missing <body>"

    input_text = strip_tei_body(parsed_body)
    if not (min_chars <= len(input_text) <= max_chars):
        return None

    assert strip_tei_body(parsed_body) == input_text, f"{letter_id}: stripped body != input"
    assert plain_text_from_tei_body(parsed_body) == normalize_whitespace(input_text), (
        f"{letter_id}: plain XML extraction words != input"
    )
    assert plain_lines_from_tei_body(parsed_body) == input_text, (
        f"{letter_id}: plain XML extraction lines != input"
    )
    gold_items = [[tag, txt] for tag, txt in extract_body_items(parsed_body, STRUCT_WITH_SIGNED | ENTITY_ELEMENTS)]
    addressee_keys, addressee_names = _extract_addressees(root, letter_id)

    return ParsedLetter(
        letter_id=letter_id,
        source_file=xml_path.rsplit("/letters/", 1)[-1],
        year=int(yr_str),
        addressee_keys=addressee_keys,
        addressee_names=addressee_names,
        input_text=input_text,
        target_tei=target_tei,
        gold_header=grounded_header,
        gold_items=gold_items,
    )
