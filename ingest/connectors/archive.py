from __future__ import annotations

import shutil
import tarfile
import tempfile
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

from ingest.base import SourceConnector
from ingest.connectors.folder import documents_from_dir, safe_slug
from ingest.registry import register
from ingest.schema import Document

REPO_ROOT = Path(__file__).resolve().parents[2]


def _temp_dir(prefix: str) -> str:
    parent = REPO_ROOT / ".agent_tmp"
    parent.mkdir(exist_ok=True)
    return tempfile.mkdtemp(prefix=prefix, dir=parent)


def _is_safe_member(name: str) -> bool:
    posix = PurePosixPath(name.replace("\\", "/"))
    windows = PureWindowsPath(name)
    if posix.is_absolute() or windows.is_absolute() or windows.drive:
        return False
    return ".." not in posix.parts and name not in ("", ".", "/")


def _safe_target(root: Path, name: str) -> Path | None:
    if not _is_safe_member(name):
        return None
    root_resolved = root.resolve()
    target = (root / name).resolve()
    if target == root_resolved or root_resolved in target.parents:
        return target
    return None


def _extract_zip(path: Path, dest: Path) -> None:
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            if _safe_target(dest, member.filename) is not None:
                archive.extract(member, dest)


def _extract_tar(path: Path, dest: Path) -> None:
    with tarfile.open(path) as archive:
        for member in archive.getmembers():
            if member.issym() or member.islnk():
                continue
            if _safe_target(dest, member.name) is not None:
                archive.extract(member, dest)


def _extract_7z(path: Path, dest: Path) -> None:
    import py7zr

    with py7zr.SevenZipFile(path) as archive:
        safe_names = [name for name in archive.getnames() if _safe_target(dest, name) is not None]
        if safe_names:
            archive.extract(path=dest, targets=safe_names)


def _archive_stem(path: Path) -> str:
    name = path.name
    for suffix in (".tar.gz", ".tar.bz2", ".tar.xz", ".tgz", ".tbz2", ".txz"):
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


@register
class ArchiveConnector(SourceConnector):
    name = "Archive (zip/tar/7z)"
    source_type = "archive"
    enabled = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.path = Path(kwargs.get("path", ""))

    def extract(self) -> list[Document]:
        if not self.path.is_file():
            raise ValueError(f"Archive path does not exist or is not a file: {self.path}")
        temp_dir = Path(_temp_dir("ingest_archive_"))
        try:
            lower_name = self.path.name.lower()
            if lower_name.endswith(".zip"):
                _extract_zip(self.path, temp_dir)
            elif lower_name.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz")):
                _extract_tar(self.path, temp_dir)
            elif lower_name.endswith(".7z"):
                _extract_7z(self.path, temp_dir)
            else:
                raise ValueError(f"Unsupported archive type: {self.path}")
            return documents_from_dir(
                temp_dir,
                source=self.path.name,
                source_type=self.source_type,
                base_dir=temp_dir,
            )
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def output_slug(self) -> str:
        return safe_slug(_archive_stem(self.path), default="archive")
