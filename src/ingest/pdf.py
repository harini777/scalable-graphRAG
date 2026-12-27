"""Extract page-local, section-aware chunks from research paper PDFs."""

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
import re
from statistics import median
from typing import Iterator

import pymupdf
from transformers import PreTrainedTokenizerBase

TARGET_TOKENS = 400
OVERLAP_TOKENS = 60
MAX_TOKENS = 512

NUMBER = r"(?:\d+(?:\.\d+)*\.?|[A-Z]\.?)"
SECTION_NUMBER = re.compile(rf"^{NUMBER}\s+")
WRAPPED_WORD = re.compile(r"(?<=[^\W\d_])[-‐]\n(?=[a-z])")
REFERENCE_TITLE = re.compile(r"(?:references|bibliography|works cited)", re.IGNORECASE)
APPENDIX_TITLE = re.compile(r"(?:appendix|appendices|supplementary material)\b", re.IGNORECASE)
COMMON_SECTIONS = re.compile(
    r"(?:abstract|introduction|background|related work|methods?|methodology|experiments?|"
    r"(?:experimental )?results|discussion|limitations|conclusions?|acknowledg(?:e)?ments?)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TextBlock:
    text: str
    box: tuple[float, float, float, float]
    size: float
    bold: bool


@dataclass(frozen=True)
class PageText:
    width: float
    height: float
    blocks: list[TextBlock]


@dataclass(frozen=True)
class PDFChunk:
    page: int
    section: str
    text: str
    token_count: int


def _read_page(page: pymupdf.Page) -> PageText:
    flags = pymupdf.TEXTFLAGS_DICT & ~(pymupdf.TEXT_PRESERVE_IMAGES | pymupdf.TEXT_PRESERVE_LIGATURES)
    blocks = []
    for block in page.get_text("dict", flags=flags)["blocks"]:
        lines = []
        spans = []
        for line in block["lines"]:
            if line["dir"][0] < 0.9:
                continue
            lines.append("".join(span["text"] for span in line["spans"]).strip())
            spans.extend(span for span in line["spans"] if span["text"].strip())
        text = "\n".join(line for line in lines if line)
        if text:
            blocks.append(TextBlock(
                text, block["bbox"], median(span["size"] for span in spans),
                all(span["flags"] & pymupdf.TEXT_FONT_BOLD for span in spans),
            ))
    # The text coordinates are unrotated in PyMuPDF.
    rect = page.rect * page.derotation_matrix
    return PageText(rect.width, rect.height, blocks)


def _margin_key(block: TextBlock, height: float) -> tuple[str, str] | None:
    _, top, _, bottom = block.box
    if bottom <= height * 0.12:
        position = "top"
    elif top >= height * 0.88:
        position = "bottom"
    else:
        return None
    text = " ".join(block.text.casefold().split())
    if len(text) > 180:
        return None
    return position, re.sub(r"\d+", "#", text)


def _reading_order(blocks: list[TextBlock], width: float) -> Iterator[TextBlock]:
    """Read left then right between blocks that span the column gutter."""
    middle = width / 2
    gutter = width * 0.02
    left = []
    right = []
    for block in sorted(blocks, key=lambda item: (item.box[1], item.box[0])):
        if block.box[2] <= middle + gutter:
            left.append(block)
        elif block.box[0] >= middle - gutter:
            right.append(block)
        else:
            yield from left
            yield from right
            left.clear()
            right.clear()
            yield block
    yield from left
    yield from right


def _page_sections(pages: list[PageText]) -> Iterator[tuple[int, str, str]]:
    margin_counts = Counter(
        key for page in pages
        for key in {_margin_key(block, page.height) for block in page.blocks} - {None}
    )
    repeated = {
        key for key, count in margin_counts.items()
        if count >= max(2, math.ceil(len(pages) / 3))
    }
    section = "Front matter"
    in_references = False
    for number, page in enumerate(pages, start=1):
        body = [
            block for block in page.blocks
            if _margin_key(block, page.height) not in repeated
            and not (_margin_key(block, page.height) and block.text.isdecimal())
        ]
        paragraphs = []
        body_sizes = [block.size for block in body if len(block.text) > 150]
        body_size = median(body_sizes) if body_sizes else 0
        for block in _reading_order(body, page.width):
            lines = block.text.splitlines()
            if len(lines) > 1 and re.fullmatch(NUMBER, lines[0]):
                lines[:2] = [" ".join(lines[:2])]
            first_line = " ".join(lines[0].split())
            label = SECTION_NUMBER.sub("", first_line).rstrip(":")
            standalone = len(lines) == 1
            is_reference = REFERENCE_TITLE.fullmatch(label)
            is_appendix = standalone and APPENDIX_TITLE.match(label) and len(label) <= 110
            styled_heading = (
                standalone and len(first_line) <= 110
                and (block.bold or (body_size and block.size >= body_size + 0.8))
            )
            numbered = SECTION_NUMBER.match(first_line)
            common = COMMON_SECTIONS.fullmatch(label)
            if is_reference or is_appendix:
                if paragraphs:
                    yield number, section, "\n\n".join(paragraphs)
                    paragraphs.clear()
                in_references = bool(is_reference)
                section = first_line
            elif in_references and styled_heading and re.match(r"^[A-Z]\.?\s+\S", first_line):
                in_references = False
                section = first_line
            elif not in_references and (common or (styled_heading and numbered)):
                if paragraphs:
                    yield number, section, "\n\n".join(paragraphs)
                    paragraphs.clear()
                section = first_line
                if not standalone:
                    paragraphs.append(WRAPPED_WORD.sub("", "\n".join(lines[1:])).replace("\n", " "))
            elif not in_references:
                paragraphs.append(WRAPPED_WORD.sub("", "\n".join(lines)).replace("\n", " "))
        if paragraphs:
            yield number, section, "\n\n".join(paragraphs)


def extract_chunks(path: Path, tokenizer: PreTrainedTokenizerBase) -> Iterator[PDFChunk]:
    with pymupdf.open(path) as document:
        if not document.is_pdf or document.needs_pass:
            raise ValueError("expected a readable, unencrypted PDF")
        pages = [_read_page(page) for page in document]

    for page, section, text in _page_sections(pages):
        offsets = tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True,
            truncation=False, verbose=False,
        )["offset_mapping"]
        start = 0
        while start < len(offsets):
            end = min(start + TARGET_TOKENS, len(offsets))
            while end > start:
                excerpt = text[offsets[start][0]:offsets[end - 1][1]].strip()
                token_count = len(tokenizer.encode(excerpt, truncation=False, verbose=False))
                if excerpt and token_count <= MAX_TOKENS:
                    yield PDFChunk(page, section, excerpt, token_count)
                    break
                end -= 1
            if end == len(offsets):
                break
            start = max(start + 1, end - OVERLAP_TOKENS)
