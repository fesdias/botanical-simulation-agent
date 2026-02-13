"""
Agent 0: Academic Sources Agent

Loads and exposes the academic literature database used by Agent 1 (Botanical Logic Architect).
Reads from a data folder (default: academic_sources/) — PDF and TXT documents plus
optional species_config.json — and returns documents and config for downstream agents.

No LLM is used in this agent; it only loads files. To extract structured data from
raw text, add an LLM step (e.g. in Agent 1 or a separate extraction step) that consumes
get_all_sources_text() or load_documents() and outputs species_config or build params.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Default data path for this agent (project root / academic_sources)
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "academic_sources"

# Config filename that provides structured overrides for growth logic
SPECIES_CONFIG_FILENAME = "species_config.json"

# Supported document extensions
TEXT_EXTENSIONS = {".txt"}
PDF_EXTENSIONS = {".pdf"}


def get_data_path(sources_dir: str | Path | None = None) -> Path:
    """Return the path to the Academic Sources data directory."""
    if sources_dir is None:
        return DEFAULT_DATA_DIR
    return Path(sources_dir)


def _read_text_file(path: Path) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def _read_pdf_file(path: Path) -> str:
    try:
        from pypdf import PdfReader
        reader = PdfReader(path)
        parts = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                parts.append(text)
        return "\n\n".join(parts) if parts else ""
    except ImportError:
        return ""
    except Exception:
        return ""


def load_documents(sources_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """
    Load all supported documents from the Academic Sources data folder.

    Returns a list of dicts:
      - path: full path to file
      - name: file name
      - content: extracted text (empty if PDF and pypdf not available)
      - type: "text" | "pdf"
    """
    base = get_data_path(sources_dir)
    if not base.is_dir():
        return []

    out = []
    for path in sorted(base.iterdir()):
        if path.is_dir() or path.name.startswith("."):
            continue
        suf = path.suffix.lower()
        if suf in TEXT_EXTENSIONS:
            try:
                content = _read_text_file(path)
            except Exception:
                content = ""
            out.append({"path": str(path), "name": path.name, "content": content, "type": "text"})
        elif suf in PDF_EXTENSIONS:
            content = _read_pdf_file(path)
            out.append({"path": str(path), "name": path.name, "content": content, "type": "pdf"})
    return out


def load_species_config(sources_dir: str | Path | None = None) -> dict[str, Any] | None:
    """
    Load optional species_config.json from the Academic Sources data folder.
    Returns None if file is missing or invalid.
    """
    base = get_data_path(sources_dir)
    config_path = base / SPECIES_CONFIG_FILENAME
    if not config_path.is_file():
        return None
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def get_all_sources_text(sources_dir: str | Path | None = None) -> str:
    """
    Concatenate text content of all documents. Useful for passing the full
    corpus to an LLM (e.g. for extracting species_config or build params).
    """
    docs = load_documents(sources_dir)
    parts = []
    for d in docs:
        if d.get("content"):
            parts.append(f"--- {d['name']} ---\n{d['content']}")
    return "\n\n".join(parts) if parts else ""


# Backward compatibility: same name as before when this was "academic_db"
get_academic_database_path = get_data_path


def get_payload_for_agent1(sources_dir: str | Path | None = None) -> dict[str, Any]:
    """
    Return everything Agent 1 needs: a single payload with all data and info.

    Agent 0 is the sole data provider for Agent 1. This payload contains:
    - documents: list of {path, name, content, type} (all loaded literature)
    - all_text: full concatenated text from all documents (for LLM)
    - species_config: optional species_config.json from the folder
    - data_path: path to the data directory
    - source_names: list of file names (for metadata)
    - has_literature: True if there is any document text for the LLM to interpret
    """
    base = get_data_path(sources_dir)
    documents = load_documents(sources_dir)
    config = load_species_config(sources_dir)
    all_text = get_all_sources_text(sources_dir)
    return {
        "documents": documents,
        "all_text": all_text,
        "species_config": config,
        "data_path": str(base),
        "source_names": [d["name"] for d in documents],
        "has_literature": bool(all_text.strip()),
    }


def run_agent0(sources_dir: str | Path | None = None) -> dict[str, Any]:
    """
    Run Agent 0: load and return the full payload for Agent 1.

    Returns the same structure as get_payload_for_agent1() — all data and info
    that Agent 1 will need (documents, all_text, species_config, etc.).
    """
    return get_payload_for_agent1(sources_dir)
