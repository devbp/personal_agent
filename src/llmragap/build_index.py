"""Build the chat's document snapshot from the candidate's PDFs. Run it on your computer.

Reads every PDF in documents/ (CV, certificates, references, ...), splits each into
overlapping chunks, checks the chunks for prompt injection (SafeGuard: free patterns, plus
a small classifier model for chunks that mention AI or instructions), embeds the rest
through OpenRouter and writes src/llmragap/data/profile_index.json. The chat API (locally
or on Vercel) searches that file. Run it again after changing documents, then redeploy.

    uv run --extra local python -m llmragap.build_index
    uv run --extra local python -m llmragap.build_index --docs path/to/pdfs --no-safety-check

Needs OPENROUTER_API_KEY in .env. The whole folder is embedded each time (a CV costs well
under a cent).
"""

import argparse
import sys
from pathlib import Path

import pypdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from llmragap.app_config import DEFAULT_EMBEDDING_MODEL, PROJECT_ROOT
from llmragap.profile_index import SNAPSHOT_PATH, UsageTracker, openrouter_embeddings, write_snapshot
from llmragap.safeguard import SafeGuard

DOCS_DIR = PROJECT_ROOT / "documents"  # not in git and not uploaded to Vercel
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBED_BATCH_SIZE = 50


def load_chunks(pdf_paths: list[Path], chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[Document]:
    """Every PDF's pages split into overlapping chunks, with stable ids ("cv.pdf::chunk-3")
    and metadata {"source": file name, "page": 0-based page, "start_index"}."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap, add_start_index=True)
    chunks = []
    for path in pdf_paths:
        pages = [
            Document(page_content=page.extract_text() or "", metadata={"source": path.name, "page": i})
            for i, page in enumerate(pypdf.PdfReader(path).pages)
        ]
        for n, chunk in enumerate(c for c in splitter.split_documents(pages) if c.page_content.strip()):
            chunk.id = f"{path.name}::chunk-{n}"
            chunks.append(chunk)
    return chunks


def screen(chunks: list[Document], guard: SafeGuard) -> tuple[list[Document], float]:
    """Drop chunks that look like prompt injection; return (kept chunks, classifier cost).

    Raises if the check itself fails, so nothing unchecked is written.
    """
    verdicts = guard.check_documents([c.page_content for c in chunks])
    kept = []
    for chunk, verdict in zip(chunks, verdicts):
        if verdict.blocked:
            page = chunk.metadata.get("page", 0) + 1
            print(f"  Not stored: {chunk.metadata['source']} p. {page} ({verdict.label}, {verdict.reason})")
            print(f"    {chunk.page_content[:200]!r}")
        else:
            kept.append(chunk)
    return kept, sum(v.cost_usd for v in verdicts)


def build(docs_dir: Path, output: Path, embedding_model: str, safety_check: bool = True) -> int:
    """Build the snapshot from the PDFs in docs_dir; return the number of chunks written."""
    pdfs = sorted(docs_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDF files in {docs_dir}. Put the CV and other documents there first.")
    print(f"Reading {len(pdfs)} PDF(s) from {docs_dir}: {', '.join(p.name for p in pdfs)}")
    chunks = load_chunks(pdfs)
    print(f"  {len(chunks)} chunks")

    check_cost = 0.0
    if safety_check:
        print("Checking the chunks for prompt injection...")
        chunks, check_cost = screen(chunks, SafeGuard())
    else:
        print("Safety check skipped (--no-safety-check): only do this for files you trust.")
    if not chunks:
        raise SystemExit("No chunks left to store; the snapshot was not changed.")

    print(f"Embedding {len(chunks)} chunks with {embedding_model}...")
    usage = UsageTracker()
    embeddings = openrouter_embeddings(embedding_model, usage)
    vectors: list[list[float]] = []
    for start in range(0, len(chunks), EMBED_BATCH_SIZE):
        vectors += embeddings.embed_documents([c.page_content for c in chunks[start:start + EMBED_BATCH_SIZE]])

    write_snapshot(
        embedding_model,
        [c.id for c in chunks],
        [c.page_content for c in chunks],
        [c.metadata for c in chunks],
        vectors,
        path=output,
    )
    total = usage.totals["cost_usd"] + check_cost
    print(
        f"Wrote {len(chunks)} chunks to {output} "
        f"(embedding {usage.totals['tokens']:,} tokens; cost ${total:.6f} incl. safety check ${check_cost:.6f})."
    )
    print("Redeploy (vercel deploy --prod) to publish the new documents.")
    return len(chunks)


def main() -> None:
    """Command line: build the snapshot from a folder of PDFs."""
    parser = argparse.ArgumentParser(description="Build the chat's document snapshot from PDFs.")
    parser.add_argument("--docs", type=Path, default=DOCS_DIR, help=f"folder with the PDFs (default: {DOCS_DIR})")
    parser.add_argument("--output", type=Path, default=SNAPSHOT_PATH, help="snapshot file to write")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL, help="OpenRouter embedding model id")
    parser.add_argument("--no-safety-check", action="store_true", help="store chunks without the injection check")
    args = parser.parse_args()
    try:
        build(args.docs, args.output, args.embedding_model, safety_check=not args.no_safety_check)
    except Exception as e:  # network / model errors: a short message instead of a traceback
        if isinstance(e, SystemExit):
            raise
        sys.exit(f"Failed: {e}")


if __name__ == "__main__":
    main()
