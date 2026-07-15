from __future__ import annotations

import html
import re
import sys
from pathlib import Path

from ingest.schema import Document, new_id


TEXT_EXT_TYPES = {
    ".txt": "text",
    ".md": "markdown",
    ".rst": "text",
    ".csv": "text",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".html": "html",
    ".htm": "html",
}

SUPPORTED_DOC_EXTS = {
    ".pdf",
    ".docx",
    ".xlsx",
    ".pptx",
    *TEXT_EXT_TYPES.keys(),
}


def is_supported(path) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_DOC_EXTS


def parse_file(path, source="", source_type="files", base_dir=None) -> list[Document]:
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        return parse_pdf(path, source=source, source_type=source_type, base_dir=base_dir)
    if ext == ".docx":
        return parse_docx(path, source=source, source_type=source_type, base_dir=base_dir)
    if ext == ".xlsx":
        return parse_xlsx(path, source=source, source_type=source_type, base_dir=base_dir)
    if ext == ".pptx":
        return parse_pptx(path, source=source, source_type=source_type, base_dir=base_dir)
    if ext in TEXT_EXT_TYPES:
        return parse_text(path, source=source, source_type=source_type, base_dir=base_dir)
    return []


def parse_pdf(path, source="", source_type="files", base_dir=None) -> list[Document]:
    try:
        import fitz
    except ImportError:
        _warn("fitz is not installed, skipping PDF parsing")
        return []

    try:
        with fitz.open(str(path)) as pdf:
            content = "\n".join(page.get_text() for page in pdf)
    except Exception:
        return []
    return [_document(path, source, source_type, base_dir, "pdf", content)]


def parse_docx(path, source="", source_type="files", base_dir=None) -> list[Document]:
    try:
        import docx
    except ImportError:
        _warn("docx is not installed, skipping DOCX parsing")
        return []

    try:
        document = docx.Document(str(path))
        parts = [paragraph.text for paragraph in document.paragraphs if paragraph.text]
        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    parts.append("\t".join(cells))
        content = "\n".join(parts)
    except Exception:
        return []
    return [_document(path, source, source_type, base_dir, "docx", content)]


def parse_xlsx(path, source="", source_type="files", base_dir=None) -> list[Document]:
    try:
        from openpyxl import load_workbook
    except ImportError:
        _warn("openpyxl is not installed, skipping XLSX parsing")
        return []

    workbook = None
    try:
        workbook = load_workbook(str(path), read_only=True, data_only=True)
        parts = []
        for sheet in workbook.worksheets:
            parts.append(f"[{sheet.title}]")
            for row in sheet.iter_rows(values_only=True):
                values = ["" if value is None else str(value) for value in row]
                if any(values):
                    parts.append("\t".join(values).rstrip())
        content = "\n".join(parts)
    except Exception:
        return []
    finally:
        if workbook is not None:
            workbook.close()
    return [_document(path, source, source_type, base_dir, "xlsx", content)]


def parse_pptx(path, source="", source_type="files", base_dir=None) -> list[Document]:
    try:
        from pptx import Presentation
    except ImportError:
        _warn("pptx is not installed, skipping PPTX parsing")
        return []

    try:
        presentation = Presentation(str(path))
        parts = []
        for index, slide in enumerate(presentation.slides, start=1):
            slide_parts = []
            for shape in slide.shapes:
                if getattr(shape, "has_text_frame", False) and shape.text:
                    slide_parts.append(shape.text)
            if slide_parts:
                parts.append(f"[Slide {index}]")
                parts.extend(slide_parts)
        content = "\n".join(parts)
    except Exception:
        return []
    return [_document(path, source, source_type, base_dir, "pptx", content)]


def parse_text(path, source="", source_type="files", base_dir=None) -> list[Document]:
    file_path = Path(path)
    doc_type = TEXT_EXT_TYPES.get(file_path.suffix.lower(), "text")
    try:
        content = file_path.read_text(encoding="utf-8", errors="replace")
        if doc_type == "html":
            content = html.unescape(re.sub(r"<[^>]+>", " ", content))
            content = re.sub(r"\s+", " ", content).strip()
    except Exception:
        return []
    return [_document(path, source, source_type, base_dir, doc_type, content)]


def _document(path, source, source_type, base_dir, doc_type, content) -> Document:
    file_path = Path(path)
    relpath = _rel_path(file_path, base_dir)
    return Document(
        id=new_id(source, relpath),
        source=source,
        source_type=source_type,
        path=relpath,
        title=file_path.stem,
        type=doc_type,
        content=content,
    )


def _rel_path(path: Path, base_dir) -> str:
    if base_dir is None:
        return path.name
    try:
        return str(path.relative_to(Path(base_dir)))
    except ValueError:
        try:
            return str(path.resolve().relative_to(Path(base_dir).resolve()))
        except Exception:
            return path.name


def _warn(message: str) -> None:
    print(f"Warning: {message}", file=sys.stderr)
