"""Shared TEI encoding specification, prompt, and text-extraction helpers.

Used by both the dataset builder and the frozen evaluation script so the
system prompt, allowed tag subset, and body text-stripping rules stay identical.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

ALLOWED_ELEMENTS = frozenset({
    "TEI",
    "teiHeader",
    "profileDesc",
    "correspDesc",
    "correspAction",
    "persName",
    "placeName",
    "date",
    "text",
    "body",
    "div",
    "address",
    "addrLine",
    "opener",
    "closer",
    "dateline",
    "salute",
    "signed",
    "p",
    "postscript",
    "lb",
})

BODY_BLOCK_ELEMENTS = frozenset({
    "body",
    "div",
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

STRUCT_NO_SIGNED = frozenset({"addrLine", "dateline", "salute"})
STRUCT_WITH_SIGNED = frozenset({"addrLine", "dateline", "salute", "signed"})
ENTITY_ELEMENTS = frozenset({"persName", "placeName"})

SYSTEM_PROMPT = """You encode transcribed 19th-century German letters as TEI XML.
Rules:
1. Output one <TEI> element and nothing else. No namespace, no comments, no code fences.
2. Use only these elements: TEI, teiHeader, profileDesc, correspDesc, correspAction, persName, placeName,
   date, text, body, div, address, addrLine, opener, closer, dateline, salute, signed, p, postscript, lb.
3. Header: <teiHeader><profileDesc><correspDesc> with <correspAction type="sent"> (<persName> of the writer,
   <placeName> where written, <date when="YYYY-MM-DD"/>) and <correspAction type="received"> (<persName> of
   the addressee). Include a field only when the letter text explicitly states it; copy names and places
   as written in the letter without expanding abbreviations or adding unstated parts. Omit any unstated field
   and omit an empty <correspAction>.
4. Body: <text><body><div> holding all blocks in the exact order they appear in the transcription (never move
   address, dateline, or other blocks). Use <address> with <addrLine>, <opener> with <dateline> and/or
   <salute>, <p> for body paragraphs, <closer> with closing text and optional <dateline>, and <postscript>
   with <p>. Follow WeGA conventions for <closer>: place the valediction and writer's signature directly inside
   <closer> (marking the writer's name with <persName>) rather than wrapping it in <signed>; use <signed> only
   for a separate standalone signature line.
5. Inside the body, mark people with <persName> and places with <placeName>.
6. Copy every character of the transcription verbatim: preserve historical spelling, punctuation, capitalization,
   and abbreviations. Do not correct, modernize, add, reorder, or drop any word. Represent line breaks inside
   a block with <lb/>."""


def normalize_whitespace(text: str) -> str:
    """Collapse all whitespace sequences to single spaces and strip ends."""
    return " ".join(text.split())


def escape_xml_text(text: str) -> str:
    """Escape text for XML content."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def escape_xml_attr(text: str) -> str:
    """Escape text for double-quoted XML attribute values."""
    return escape_xml_text(text).replace('"', "&quot;")


def strip_tei_body(body_el: ET.Element) -> str:
    """Extract canonical multi-line plain transcription from a TEI <body> element.

    XML source indentation collapses to single spaces; <lb/> and block element
    boundaries emit line breaks.
    """
    def walk(el: ET.Element) -> str:
        if el.tag == "lb":
            return "\n"
        parts: list[str] = []
        if el.text:
            parts.append(re.sub(r"\s+", " ", el.text))
        for child in el:
            parts.append(walk(child))
            if child.tail:
                parts.append(re.sub(r"\s+", " ", child.tail))
        joined = "".join(parts)
        if el.tag in BODY_BLOCK_ELEMENTS:
            lines = [re.sub(r" +", " ", ln).strip() for ln in joined.split("\n")]
            non_empty = [ln for ln in lines if ln]
            return "\n" + "\n".join(non_empty) + "\n" if non_empty else ""
        return joined

    raw = walk(body_el)
    lines = [re.sub(r" +", " ", ln).strip() for ln in raw.split("\n")]
    return "\n".join(ln for ln in lines if ln)


def plain_lines_from_tei_body(body_el: ET.Element) -> str:
    """Extract lines from <body> using ONLY <lb/> and literal XML newlines (no synthetic block breaks)."""
    def walk(el: ET.Element) -> str:
        if el.tag == "lb":
            return "\n"
        parts: list[str] = [el.text or ""]
        for child in el:
            parts.append(walk(child))
            if child.tail:
                parts.append(child.tail)
        return "".join(parts)

    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in walk(body_el).split("\n")]
    return "\n".join(ln for ln in lines if ln)


def plain_text_from_tei_body(body_el: ET.Element) -> str:
    """Extract normalized words from <body> using ONLY <lb/> and existing XML whitespace."""
    return normalize_whitespace(plain_lines_from_tei_body(body_el))


def extract_body_items(body_el: ET.Element, tags: frozenset[str]) -> list[tuple[str, str]]:
    """Extract (tag, normalized_text) spans from a TEI <body> for scoring."""
    items: list[tuple[str, str]] = []
    for el in body_el.iter():
        if el.tag in tags:
            txt = normalize_whitespace(strip_tei_body(el))
            if txt:
                items.append((el.tag, txt))
    return items


def extract_tei_header(root: ET.Element) -> dict[str, str]:
    """Extract normalized header fields from a parsed <TEI> document."""
    sent = root.find(".//correspAction[@type='sent']")
    recv = root.find(".//correspAction[@type='received']")

    def text_of(parent: ET.Element | None, tag: str) -> str:
        if parent is None:
            return ""
        node = parent.find(tag)
        if node is None:
            return ""
        return normalize_whitespace("".join(node.itertext()))

    when = ""
    if sent is not None:
        date_el = sent.find("date")
        if date_el is not None:
            when = (date_el.get("when") or "").strip()

    return {
        "when": when,
        "place": text_of(sent, "placeName"),
        "sender": text_of(sent, "persName"),
        "addressee": text_of(recv, "persName"),
    }


def format_tei_document(header: dict[str, str], body_inner_xml: str) -> str:
    """Assemble a canonical <TEI> document from grounded header fields and body inner XML."""
    sent_parts: list[str] = []
    if header.get("sender"):
        sent_parts.append(f"<persName>{escape_xml_text(header['sender'])}</persName>")
    if header.get("place"):
        sent_parts.append(f"<placeName>{escape_xml_text(header['place'])}</placeName>")
    if header.get("when"):
        sent_parts.append(f'<date when="{escape_xml_attr(header["when"])}"/>')

    actions: list[str] = []
    if sent_parts:
        actions.append(f'<correspAction type="sent">{"".join(sent_parts)}</correspAction>')
    if header.get("addressee"):
        actions.append(
            f'<correspAction type="received"><persName>{escape_xml_text(header["addressee"])}</persName></correspAction>'
        )

    corresp = f"<correspDesc>{''.join(actions)}</correspDesc>" if actions else "<correspDesc/>"
    return (
        f"<TEI><teiHeader><profileDesc>{corresp}</profileDesc></teiHeader>\n"
        f"<text><body><div>\n{body_inner_xml}\n</div></body></text></TEI>"
    )


def build_chat_messages(input_text: str, example: dict | None = None) -> list[dict[str, str]]:
    """Build chat messages for inference (optionally with one worked example)."""
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if example is not None:
        messages.append({"role": "user", "content": example["input"]})
        messages.append({"role": "assistant", "content": example["target"]})
    messages.append({"role": "user", "content": input_text})
    return messages
