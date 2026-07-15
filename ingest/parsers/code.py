from __future__ import annotations

from pathlib import Path

from ingest.schema import Document, new_id


MAX_CODE_BYTES = 1_500_000

EXT_LANG = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".jsx": "javascript",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    ".rb": "ruby",
    ".php": "php",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cc": "cpp",
    ".cs": "csharp",
    ".kt": "kotlin",
    ".swift": "swift",
    ".scala": "scala",
    ".sh": "shell",
    ".bash": "shell",
    ".sql": "sql",
    ".r": "r",
    ".m": "objective-c",
    ".lua": "lua",
    ".pl": "perl",
    ".ps1": "powershell",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".ini": "ini",
    ".dockerfile": "dockerfile",
    ".tf": "terraform",
    ".gradle": "gradle",
    ".xml": "xml",
}

SPECIAL_CODE_FILES = {
    "dockerfile": "dockerfile",
    "makefile": "makefile",
}

SUPPORTED_CODE_EXTS = set(EXT_LANG) | {"Dockerfile", "Makefile"}


def is_code(path) -> bool:
    file_path = Path(path)
    return file_path.name.lower() in SPECIAL_CODE_FILES or file_path.suffix.lower() in EXT_LANG


def language_for(path) -> str:
    file_path = Path(path)
    special = SPECIAL_CODE_FILES.get(file_path.name.lower())
    if special:
        return special
    return EXT_LANG.get(file_path.suffix.lower(), "")


def parse_code_file(path, source="", source_type="folder", base_dir=None) -> list[Document]:
    file_path = Path(path)
    language = language_for(file_path)
    if not language:
        return []
    try:
        if file_path.stat().st_size > MAX_CODE_BYTES:
            return []
        content = file_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return []

    relpath = _rel_path(file_path, base_dir)
    return [
        Document(
            id=new_id(source, relpath),
            source=source,
            source_type=source_type,
            path=relpath,
            title=file_path.stem,
            type="code",
            language=language,
            content=content,
        )
    ]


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
