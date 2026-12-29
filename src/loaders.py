"""Read PDF, HTML and TXT files into (page, heading, text) blocks."""

import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader

from src.text import clean, western_digits

log = logging.getLogger(__name__)
SUPPORTED = {".pdf", ".html", ".htm", ".txt"}

# A heading must be the whole line, so "Article 6(1) applies..." in body text is not one.
_NUM = r"\(?\s*(?:\d+|[IVXLC]+)\s*\)?"
_ARTICLE = re.compile(rf"^(?:Article|Section)\s+{_NUM}\s*[:.\-–]?$|^(?:ال)?ماد[ةه]\s*{_NUM}(?:\s*مكرر[اً]*)?\s*[:.\-–]*$", re.I)
_ORDINAL_ARTICLE = re.compile(r"^\(?\s*المادة\s+(?:ال)\S+(?:\s+عشرة?)?\s*\)?\s*[:.\-–]*$")
_CHAPTER = re.compile(rf"^(?:Chapter|Part)\s+{_NUM}\s*[:.\-–]?$|^\(?\s*(?:الفصل|الباب)\s+(?:ال)\S+(?:\s+عشر)?\s*\)?\s*[:.\-–]*$", re.I)
_MARKDOWN = re.compile(r"^#{1,4}\s+(.+)$")


@dataclass
class Block:
    page: int
    section: str
    text: str


def _is_title(line: str) -> bool:
    """The line right after 'Article 5' is its title if it is short and not a sentence."""
    return 0 < len(line) <= 90 and line[0].isalpha() and line[-1] not in ".;,:؛،"


def _split_headings(pages: list[tuple[int, str]]) -> Iterator[Block]:
    """Walk the lines, carrying the current chapter and article across pages."""
    chapter = article = ""
    for page, text in pages:
        lines = [ln.strip() for ln in text.split("\n")]
        body: list[str] = []
        i = 0
        while i < len(lines):
            line, probe = lines[i], western_digits(lines[i])
            md = _MARKDOWN.match(line)
            is_article = bool(_ARTICLE.match(probe) or _ORDINAL_ARTICLE.match(line))
            is_chapter = bool(_CHAPTER.match(probe))
            if md or is_article or is_chapter:
                if any(body):
                    yield Block(page, " > ".join(filter(None, [chapter, article])), "\n".join(body))
                body = []
                heading = md.group(1) if md else line.strip("():.-– ") if is_chapter else line
                heading = re.sub(r"\s+", " ", heading).strip(" :.-–")
                following = next((j for j in range(i + 1, len(lines)) if lines[j]), None)
                if not md and following is not None and _is_title(lines[following]):
                    nxt = western_digits(lines[following])
                    if not (_ARTICLE.match(nxt) or _CHAPTER.match(nxt)):
                        heading += f": {lines[following]}"
                        i = following
                if is_chapter:
                    chapter, article = heading, ""
                else:
                    article = heading
            else:
                body.append(line)
            i += 1
        if any(body):
            yield Block(page, " > ".join(filter(None, [chapter, article])), "\n".join(body))


def _load_pdf(path: Path) -> list[Block]:
    pages = [(n, clean(p.extract_text() or "")) for n, p in enumerate(PdfReader(path).pages, 1)]
    empty = [n for n, text in pages if len(text) < 20]
    if empty:
        log.warning(
            "%s: %d of %d pages have no text layer (scanned?) and are NOT searchable. "
            "Run OCR first, see scripts/fetch_docs.md.", path.name, len(empty), len(pages),
        )
    return list(_split_headings([p for p in pages if len(p[1]) >= 20]))


def _load_html(path: Path) -> list[Block]:
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    title = clean(soup.h1.get_text(" ") if soup.h1 else soup.title.get_text(" ") if soup.title else "")
    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg", "template"]):
        tag.decompose()
    # Prefer the real content over menus: the longest <article>, then <main>, then <body>.
    root = max(soup.find_all("article"), key=lambda t: len(t.get_text()), default=None)
    if root is None or len(root.get_text(strip=True)) < 300:
        root = soup.main or soup.body or soup
    for br in root.find_all("br"):
        br.replace_with("\n")
    for h in root.find_all(["h1", "h2", "h3", "h4"]):
        h.replace_with(f"\n# {' '.join(h.get_text(' ').split())}\n")
    for block in root.find_all(["p", "li", "div", "tr", "section", "ul", "ol", "table"]):
        block.insert_before("\n")
        block.insert_after("\n")
    text = re.sub(r"\n\s*\n+", "\n", clean(root.get_text()))
    blocks = list(_split_headings([(1, text)]))  # HTML has no pages: everything is page 1
    for b in blocks:
        b.section = " > ".join(filter(None, [title, b.section]))
    return blocks


def _load_txt(path: Path) -> list[Block]:
    # A form feed marks a page break (pdftotext and most OCR tools write one).
    pages = path.read_text(encoding="utf-8-sig").split("\f")
    return list(_split_headings([(n, clean(p)) for n, p in enumerate(pages, 1) if p.strip()]))


def load(path: Path) -> list[Block]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix in {".html", ".htm"}:
        return _load_html(path)
    if suffix == ".txt":
        return _load_txt(path)
    raise ValueError(f"Unsupported file type: {path.name}")
