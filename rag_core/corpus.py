"""Loads the shared corpus: Markdown documents, tables and image captions."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .types import Chunk

DATA = Path(__file__).resolve().parent.parent / "data"


def load_documents(data_dir: Path = DATA) -> dict[str, str]:
    """doc_id -> full Markdown text."""
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted((data_dir / "docs").glob("*.md"))}


def _title(md: str, fallback: str) -> str:
    m = re.search(r"^#\s+(.+)$", md, flags=re.M)
    return m.group(1).strip() if m else fallback


def chunk_documents(docs: dict[str, str], max_words: int = 90) -> list[Chunk]:
    """Split each document by `##` section, then into chunks of at most `max_words` words.

    Section headings are repeated in every chunk so a chunk still makes sense on its own.
    Markdown tables become their own `table` chunks.
    """
    chunks: list[Chunk] = []
    for doc_id, md in docs.items():
        title = _title(md, doc_id)
        sections = re.split(r"^##\s+", md, flags=re.M)
        n = 0
        for i, sec in enumerate(sections):
            if i == 0:
                body = re.sub(r"^#\s+.+$", "", sec, flags=re.M).strip()
                heading = title
            else:
                heading_line, _, body = sec.partition("\n")
                heading = f"{title} > {heading_line.strip()}"
                body = body.strip()
            if not body:
                continue
            table_lines = [ln for ln in body.splitlines() if ln.strip().startswith("|")]
            text_lines = [ln for ln in body.splitlines() if not ln.strip().startswith("|")]
            if table_lines:
                rows = [ln for ln in table_lines if not re.match(r"^\|\s*-", ln.strip())]
                chunks.append(Chunk(f"{doc_id}#{n}", doc_id, heading, f"{heading}\n" + "\n".join(rows), kind="table"))
                n += 1
            words = " ".join(text_lines).split()
            for start in range(0, len(words), max_words):
                part = " ".join(words[start:start + max_words]).strip()
                if part:
                    chunks.append(Chunk(f"{doc_id}#{n}", doc_id, heading, f"{heading}\n{part}"))
                    n += 1
    return chunks


def load_image_chunks(data_dir: Path = DATA, captioner=None) -> list[Chunk]:
    """One chunk per image. With a vision `captioner` the caption is generated; otherwise the
    stored caption in data/images/captions.json is used (it was written from the image itself)."""
    meta = json.loads((data_dir / "images" / "captions.json").read_text(encoding="utf-8"))
    out = []
    for name, info in meta.items():
        path = data_dir / "images" / name
        caption = captioner(path) if captioner else info["caption"]
        out.append(Chunk(f"image:{name}", info["doc_id"], info["title"],
                         f"{info['title']} (image)\n{caption}", kind="image", image=str(path)))
    return out
