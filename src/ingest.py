"""Build the search index: python -m src.ingest [--dry-run]"""

import argparse
import hashlib
import logging
import re
import sys
from collections import Counter
from pathlib import Path

from src.config import Settings, get_settings
from src.loaders import SUPPORTED, load
from src.safety import find_injection
from src.schemas import Chunk
from src.text import detect_language, normalize

log = logging.getLogger(__name__)
_SENTENCE = re.compile(r"(?<=[.!?؟؛;])\s+|\n+")


def split_text(text: str, size: int, overlap: int) -> list[tuple[str, int]]:
    """Pack whole sentences into chunks of up to `size` characters.

    Returns (chunk, overlap_length) pairs, where overlap_length is how many leading
    characters repeat the end of the previous chunk.
    """
    pieces: list[str] = []
    for sentence in filter(None, (s.strip() for s in _SENTENCE.split(text))):
        while len(sentence) > size:  # no punctuation: cut at a space
            cut = sentence.rfind(" ", size // 2, size)
            cut = cut if cut > 0 else size
            pieces.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if sentence:
            pieces.append(sentence)

    chunks: list[tuple[str, int]] = []
    current, carried = "", 0
    for piece in pieces:
        if current and len(current) + 1 + len(piece) > size:
            chunks.append((current, carried))
            room = min(overlap, size - len(piece) - 1)
            tail = ""
            if room > 0:
                tail = current[-room:]
                if len(current) > room:  # do not start in the middle of a word
                    tail = tail.partition(" ")[2]
            carried = len(tail) + 1 if tail else 0
            current = f"{tail}\n{piece}" if tail else piece
        else:
            current = f"{current}\n{piece}" if current else piece
    if current:
        chunks.append((current, carried))
    return chunks


def chunk_file(path: Path, settings: Settings) -> list[Chunk]:
    chunks: list[Chunk] = []
    for block in load(path):
        for text, carried in split_text(block.text, settings.chunk_chars, settings.chunk_overlap):
            if len(text) < 15:  # stray page numbers and bullets
                continue
            n = len(chunks)
            chunks.append(Chunk(
                id=hashlib.sha256(f"{path.name}|{n}|{text}".encode()).hexdigest()[:24],
                source=path.name,
                page=block.page,
                section=block.section[:300],
                language=detect_language(text),
                text=text,
                search_text=normalize(f"{block.section}\n{text}"),
                position=n,
                overlap=carried,
                flagged=find_injection(f"{block.section}\n{text}") is not None,
            ))
    return chunks


def chunk_directory(settings: Settings) -> list[Chunk]:
    files = sorted(p for p in settings.docs_dir.glob("*") if p.suffix.lower() in SUPPORTED)
    if not files:
        raise SystemExit(f"No documents in {settings.docs_dir}. Follow scripts/fetch_docs.md first.")
    chunks: list[Chunk] = []
    for path in files:
        found = chunk_file(path, settings)
        flagged = sum(c.flagged for c in found)
        log.info("%-38s %4d chunks  %s%s", path.name, len(found),
                 dict(Counter(c.language for c in found)),
                 f"  QUARANTINED: {flagged}" if flagged else "")
        chunks += found
    if not chunks:
        raise SystemExit("The documents contain no extractable text.")
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="parse and chunk only")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    settings = get_settings()
    chunks = chunk_directory(settings)
    if args.dry_run:
        print(f"Dry run: {len(chunks)} chunks, nothing indexed.")
        return

    from src.embeddings import get_embedder
    from src.vectorstore import get_vector_store

    # Embed first, then replace the index, so a failed embedding run keeps the old one.
    vectors = get_embedder(settings).embed_documents([c.search_text for c in chunks])
    get_vector_store(settings).replace_all(chunks, vectors)
    print(f"Indexed {len(chunks)} chunks.")


if __name__ == "__main__":
    main()
