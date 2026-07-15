from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from ingest.base import SourceConnector
from ingest.connectors.folder import documents_from_dir, safe_slug
from ingest.registry import register
from ingest.schema import Document

REPO_ROOT = Path(__file__).resolve().parents[2]


def _temp_dir(prefix: str) -> str:
    """Create a temp clone directory on a native filesystem.

    The app runs inside WSL from a repo on /mnt/c (Windows drvfs), where git
    cannot chmod its lock files (Operation not permitted), so cloning under the
    repo fails. Use the system temp dir (ext4 on WSL), which supports chmod.
    An explicit override can be set via AGENT_TMP.
    """
    override = os.environ.get("AGENT_TMP", "").strip()
    if override:
        parent = Path(override).expanduser()
        parent.mkdir(parents=True, exist_ok=True)
        return tempfile.mkdtemp(prefix=prefix, dir=str(parent))
    return tempfile.mkdtemp(prefix=prefix)


def _repo_name(repo: str) -> str:
    parsed = urlparse(repo)
    raw = Path(parsed.path if parsed.scheme else repo).name
    if raw.endswith(".git"):
        raw = raw[:-4]
    return raw or "repository"


@register
class GitConnector(SourceConnector):
    name = "Git repository"
    source_type = "git"
    enabled = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.repo = str(kwargs.get("repo", ""))
        self.branch = kwargs.get("branch")
        self.commit = ""
        self.repository = _repo_name(self.repo)

    def extract(self) -> list[Document]:
        import git

        repo_path = Path(self.repo).expanduser()
        temp_dir: Path | None = None
        try:
            if repo_path.is_dir() and (repo_path / ".git").exists():
                repository = git.Repo(str(repo_path))
                work_tree = Path(repository.working_tree_dir or repo_path)
                if self.branch:
                    repository.git.checkout(self.branch)
            else:
                temp_dir = Path(_temp_dir("ingest_git_"))
                clone_kwargs = {"depth": 1}
                if self.branch:
                    clone_kwargs["branch"] = self.branch
                # Never block on an interactive credential prompt: fail fast so a
                # private or misspelled repo returns an error instead of hanging.
                clone_env = dict(os.environ)
                clone_env.update({
                    "GIT_TERMINAL_PROMPT": "0",
                    "GIT_ASKPASS": "",
                    "SSH_ASKPASS": "",
                    "GCM_INTERACTIVE": "never",
                })
                clone_kwargs["env"] = clone_env
                print(f"==> Cloning repository {self.repo}...", flush=True)
                try:
                    repository = git.Repo.clone_from(self.repo, str(temp_dir), **clone_kwargs)
                except Exception as exc:
                    message = str(exc)
                    if "could not read Username" in message or "Authentication failed" in message or "terminal prompts disabled" in message:
                        raise RuntimeError(
                            f"Could not clone {self.repo!r}: the repository is private "
                            "or does not exist. Use a public repository URL, or add "
                            "credentials to the URL (https://TOKEN@github.com/owner/repo)."
                        ) from exc
                    raise RuntimeError(f"Failed to clone git repository {self.repo!r}: {exc}") from exc
                work_tree = Path(repository.working_tree_dir or temp_dir)

            self.commit = repository.head.commit.hexsha
            documents = documents_from_dir(
                work_tree,
                source=self.repo,
                source_type=self.source_type,
                base_dir=work_tree,
            )
            for document in documents:
                document.repository = self.repository
                document.commit = self.commit
            return documents
        finally:
            if temp_dir is not None:
                shutil.rmtree(temp_dir, ignore_errors=True)

    def output_slug(self) -> str:
        return safe_slug(self.repository, default="repository")

    def metadata(self) -> dict:
        data = super().metadata()
        data.update({"repo": self.repo, "branch": self.branch, "commit": self.commit})
        return data
