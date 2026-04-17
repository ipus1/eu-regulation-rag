import os
import re
from pathlib import Path

from dotenv import load_dotenv
import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

load_dotenv()

MAX_CHUNK_CHARS = 1000
OVERLAP_CHARS = 100

PDF_DIR = Path(__file__).parent.parent / "data" / "raw"

PDF_METADATA = {
    "GDPR_EN.pdf":      ("GDPR", "en"),
    "GDPR_RO.pdf":      ("GDPR", "ro"),
    "EU_AI_Act_EN.pdf": ("EU_AI_Act", "en"),
    "EU_AI_Act_RO.pdf": ("EU_AI_Act", "ro"),
}

# Anchored to line start to avoid matching inline references like "...see Chapter III..."
CHAPTER_RE = re.compile(r"^(?:CHAPTER|CAPITOLUL)\s+([IVXLCDM]+)", re.MULTILINE | re.IGNORECASE)
SECTION_RE = re.compile(r"^(?:Section|Sec[tț]iunea)\s+(\d+)",     re.MULTILINE | re.IGNORECASE)
ARTICLE_RE = re.compile(r"^(?:Article|Articolul)\s+(\d+)",        re.MULTILINE)
RECITAL_RE = re.compile(r"(?=^\(\d+\)\s)",                        re.MULTILINE)
POINT_RE   = re.compile(r"(?=^\d+\.\s)",                          re.MULTILINE)

# (chapter, section, article, paragraph, part, content)
Chunk = tuple[str, int | None, int, int, int | None, str]


def extract_text(pdf_path: Path) -> str:
    reader = PdfReader(pdf_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def split_text_into_chunks(text: str) -> list[Chunk]:
    """Returns list of (chapter, section, article, paragraph, part, content)."""
    boundaries = []

    for m in CHAPTER_RE.finditer(text):
        boundaries.append(("chapter", m.group(1).upper(), m.start()))
    for m in SECTION_RE.finditer(text):
        boundaries.append(("section", int(m.group(1)), m.start()))
    for m in ARTICLE_RE.finditer(text):
        boundaries.append(("article", int(m.group(1)), m.start()))

    boundaries.sort(key=lambda x: x[2])
    boundaries.append(("end", None, len(text)))

    all_chunks: list[Chunk] = []
    current_chapter: str = "0"
    current_section: int | None = None

    first_article_pos = next((b[2] for b in boundaries if b[0] == "article"), len(text))
    preamble = text[:first_article_pos]
    if preamble.strip():
        for article, paragraph, content in _split_preamble(preamble):
            for a, p, part, cnt in _apply_size_limit(article, paragraph, content):
                all_chunks.append(("0", None, a, p, part, cnt))

    for i, (btype, bval, bpos) in enumerate(boundaries[:-1]):
        next_pos = boundaries[i + 1][2]
        segment  = text[bpos:next_pos]

        if btype == "chapter":
            current_chapter = bval
            current_section = None
        elif btype == "section":
            current_section = bval
        elif btype == "article":
            lines = segment.strip().split("\n", 2)
            title = lines[1].strip() if len(lines) > 1 else ""
            body  = lines[2]         if len(lines) > 2 else segment

            for article, paragraph, content in _split_into_points(bval, title, body):
                for a, p, part, cnt in _apply_size_limit(article, paragraph, content):
                    all_chunks.append((current_chapter, current_section, a, p, part, cnt))

    return all_chunks


def _split_preamble(text: str) -> list[tuple[int, int, str]]:
    """Returns (article=0, paragraph, content) tuples."""
    # Recitals take priority: try (1), (2), ... pattern first
    parts = RECITAL_RE.split(text)
    if len(parts) > 1:
        chunks = []
        if parts[0].strip():
            chunks.append((0, 0, parts[0].strip()))
        for part in parts[1:]:
            m = re.match(r"\((\d+)\)", part)
            if m:
                chunks.append((0, int(m.group(1)), part.strip()))
        return chunks

    # Fallback: try numbered points 1., 2., ...
    parts = POINT_RE.split(text)
    if len(parts) > 1:
        chunks = []
        if parts[0].strip():
            chunks.append((0, 0, parts[0].strip()))
        for part in parts[1:]:
            m = re.match(r"(\d+)\.\s", part)
            if m:
                chunks.append((0, int(m.group(1)), part.strip()))
        return chunks

    return [(0, 0, text.strip())]


def _split_into_points(article_num: int, title: str, body: str) -> list[tuple[int, int, str]]:
    """Returns (article, paragraph, content) tuples."""
    header = f"Article {article_num} — {title}" if title else f"Article {article_num}"
    parts  = POINT_RE.split(body)

    if len(parts) <= 1:
        return [(article_num, 0, f"{header}\n{body}".strip())]

    chunks   = []
    preamble = parts[0].strip()

    for part in parts[1:]:
        m = re.match(r"(\d+)\.\s", part)
        if not m:
            continue
        content = "\n".join(filter(None, [header, preamble, part.strip()]))
        chunks.append((article_num, int(m.group(1)), content))

    return chunks or [(article_num, 0, f"{header}\n{body}".strip())]


def _apply_size_limit(article: int, paragraph: int, text: str) -> list[tuple[int, int, int | None, str]]:
    """Returns (article, paragraph, part, content) tuples. part is None if no split needed."""
    if len(text) <= MAX_CHUNK_CHARS:
        return [(article, paragraph, None, text)]

    windows = []
    start = 0
    while start < len(text):
        windows.append(text[start : start + MAX_CHUNK_CHARS])
        start += MAX_CHUNK_CHARS - OVERLAP_CHARS

    if len(windows) == 1:
        return [(article, paragraph, None, windows[0])]
    return [(article, paragraph, i + 1, w) for i, w in enumerate(windows)]


def setup_db(conn):
    with conn.cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id        SERIAL PRIMARY KEY,
                source    TEXT    NOT NULL,
                language  TEXT    NOT NULL,
                chapter   TEXT    NOT NULL,
                section   INTEGER,
                article   INTEGER NOT NULL,
                paragraph INTEGER NOT NULL,
                part      INTEGER,
                content   TEXT    NOT NULL,
                embedding vector(384)
            )
        """)
    conn.commit()


def ingest():
    print("Loading embedding model...")
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    # First connection: only enables the extension and commits it.
    # register_vector looks up the vector OID at call time, so the extension
    # must exist in a committed state before the connection it runs on is opened.
    bootstrap = psycopg2.connect(os.environ["DATABASE_URL"])
    with bootstrap.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    bootstrap.commit()
    bootstrap.close()

    conn = psycopg2.connect(os.environ["DATABASE_URL"])
    register_vector(conn)
    setup_db(conn)

    for filename, (source, language) in PDF_METADATA.items():
        pdf_path = PDF_DIR / filename
        if not pdf_path.exists():
            print(f"Skipping {filename} — not found")
            continue

        print(f"\nProcessing {filename}...")
        text   = extract_text(pdf_path)
        chunks = split_text_into_chunks(text)
        print(f"  {len(chunks)} chunks — embedding...")

        texts      = [content for *_, content in chunks]
        embeddings = model.encode(texts, show_progress_bar=True)

        with conn.cursor() as cur:
            for (chapter, section, article, paragraph, part, content), embedding in zip(chunks, embeddings):
                cur.execute(
                    """
                    INSERT INTO chunks
                        (source, language, chapter, section, article, paragraph, part, content, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (source, language, chapter, section, article, paragraph, part, content, embedding.tolist()),
                )
        conn.commit()
        print(f"  Stored.")

    conn.close()
    print("\nIngestion complete.")


if __name__ == "__main__":
    ingest()
