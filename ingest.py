"""Document ingestion pipeline for the Coding Club Agentic RAG Assistant.

Loads Markdown (.md) and PDF (.pdf) files from ``./club_docs``, splits them
into overlapping chunks, generates embeddings with NVIDIA NIM
(``nvidia/nv-embedqa-e5-v5``), and persists them into a local Chroma vector
store at ``./chroma_db``.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

DOCS_DIR = Path("./club_docs")
CHROMA_DIR = Path("./chroma_db")
COLLECTION_NAME = "club_knowledge"
NVIDIA_EMBEDDING_MODEL = "nvidia/nv-embedqa-e5-v5"
GEMINI_EMBEDDING_MODEL = "models/gemini-embedding-001"
EMBEDDING_META_FILE = "embedding_meta.json"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def load_documents(docs_dir: Path) -> list[Document]:
    """Recursively load all ``.md`` and ``.pdf`` files from ``docs_dir``.

    Args:
        docs_dir: Directory containing club documentation files.

    Returns:
        A list of loaded LangChain ``Document`` objects.

    Raises:
        FileNotFoundError: If ``docs_dir`` does not exist.
    """
    if not docs_dir.exists() or not docs_dir.is_dir():
        raise FileNotFoundError(
            f"Documentation directory '{docs_dir.resolve()}' does not exist. "
            "Create it and add .md or .pdf files before running ingest.py."
        )

    documents: list[Document] = []
    supported_files = sorted(
        path
        for path in docs_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".md", ".pdf"}
    )

    if not supported_files:
        logger.warning("No .md or .pdf files found in '%s'.", docs_dir.resolve())
        return documents

    for file_path in supported_files:
        suffix = file_path.suffix.lower()
        try:
            if suffix == ".md":
                loader = TextLoader(str(file_path), encoding="utf-8")
            else:
                loader = PyPDFLoader(str(file_path))

            loaded = loader.load()
            for doc in loaded:
                doc.metadata.setdefault("source", str(file_path))
            documents.extend(loaded)
            logger.info("Loaded %d document(s) from '%s'.", len(loaded), file_path)
        except Exception as exc:
            logger.error("Failed to load '%s': %s", file_path, exc)

    return documents


def split_documents(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Split documents into overlapping text chunks.

    Args:
        documents: Raw documents to split.
        chunk_size: Maximum character length per chunk.
        chunk_overlap: Character overlap between consecutive chunks.

    Returns:
        A list of chunked ``Document`` objects.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)


_PLACEHOLDER_PREFIXES = ("nvapi-your-", "your-google-", "sk-or-your-")


def _has_valid_key(env_var: str) -> bool:
    """Return True if ``env_var`` is set to a non-empty, non-placeholder value."""
    val = os.getenv(env_var, "").strip()
    return bool(val) and not val.startswith(_PLACEHOLDER_PREFIXES)


def _resolve_embeddings() -> tuple[Embeddings, dict[str, str]]:
    """Select a working embedding model (NVIDIA NIM, falling back to Gemini)."""
    if _has_valid_key("NVIDIA_API_KEY"):
        try:
            nvidia_emb = NVIDIAEmbeddings(model=NVIDIA_EMBEDDING_MODEL)
            nvidia_emb.embed_query("healthcheck")
            return nvidia_emb, {"provider": "nvidia", "model": NVIDIA_EMBEDDING_MODEL}
        except Exception as exc:
            logger.warning(
                "NVIDIAEmbeddings (%s) unavailable (%s); checking Gemini fallback.",
                NVIDIA_EMBEDDING_MODEL,
                str(exc).splitlines()[0],
            )

    if _has_valid_key("GOOGLE_API_KEY"):
        gemini_emb = GoogleGenerativeAIEmbeddings(model=GEMINI_EMBEDDING_MODEL)
        gemini_emb.embed_query("healthcheck")
        return gemini_emb, {"provider": "gemini", "model": GEMINI_EMBEDDING_MODEL}

    raise EnvironmentError(
        "No working embedding provider available. Set a valid NVIDIA_API_KEY or GOOGLE_API_KEY in .env."
    )


def ingest(
    docs_dir: Path = DOCS_DIR,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
) -> int:
    """Run the full ingestion pipeline and persist chunks to Chroma.

    Args:
        docs_dir: Directory containing ``.md`` and ``.pdf`` source files.
        chroma_dir: Target directory for the persisted Chroma database.
        collection_name: Name of the Chroma collection.

    Returns:
        The number of chunks indexed into Chroma.
    """
    load_dotenv()

    if not _has_valid_key("NVIDIA_API_KEY") and not _has_valid_key("GOOGLE_API_KEY"):
        raise EnvironmentError(
            "Neither NVIDIA_API_KEY nor GOOGLE_API_KEY is set to a valid key. Configure .env first."
        )

    documents = load_documents(docs_dir)
    if not documents:
        logger.warning("Aborting ingestion: no documents were loaded.")
        return 0

    chunks = split_documents(documents)
    if not chunks:
        logger.warning("Aborting ingestion: document splitting produced 0 chunks.")
        return 0

    logger.info(
        "Split %d document(s) into %d chunk(s) (size=%d, overlap=%d).",
        len(documents),
        len(chunks),
        CHUNK_SIZE,
        CHUNK_OVERLAP,
    )

    embeddings, emb_meta = _resolve_embeddings()
    logger.info("Using %s embeddings (%s).", emb_meta["provider"], emb_meta["model"])

    # Build into a sibling temporary directory first so an error never destroys
    # an existing vector store, then swap atomically.
    chroma_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{chroma_dir.name}.tmp-", dir=chroma_dir.parent))
    backup_dir: Path | None = None
    try:
        Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=str(tmp_dir),
            collection_name=collection_name,
        )
        (tmp_dir / EMBEDDING_META_FILE).write_text(json.dumps(emb_meta), encoding="utf-8")

        if chroma_dir.exists():
            backup_path = Path(
                tempfile.mkdtemp(prefix=f".{chroma_dir.name}.bak-", dir=chroma_dir.parent)
            )
            backup_path.rmdir()
            os.replace(chroma_dir, backup_path)
            backup_dir = backup_path

        os.replace(tmp_dir, chroma_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not chroma_dir.exists():
            os.replace(backup_dir, chroma_dir)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    else:
        if backup_dir is not None:
            shutil.rmtree(backup_dir, ignore_errors=True)

    logger.info(
        "Successfully persisted %d chunk(s) to '%s' (collection='%s').",
        len(chunks),
        chroma_dir.resolve(),
        collection_name,
    )
    return len(chunks)


def main() -> None:
    """CLI entry point for document ingestion."""
    try:
        count = ingest()
        if count == 0:
            sys.exit(1)
    except Exception as exc:
        logger.error("Ingestion failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
