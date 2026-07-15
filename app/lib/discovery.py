"""Repo paths, model registry, and artifact / GPU discovery.

Single source of truth for where things live so every page agrees. Import as:

    from lib import discovery as D
    D.REPO_ROOT, D.MODELS, D.artifact_status(), D.gpu_info()
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

# app/lib/discovery.py -> repo root is two parents up from this file's dir.
REPO_ROOT = Path(__file__).resolve().parents[2]

SCRIPTS = REPO_ROOT / "scripts"
CONFIGS = REPO_ROOT / "configs"
DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_PROCESSED = REPO_ROOT / "data" / "processed"
INGEST = REPO_ROOT / "data" / "ingest"
SCRAPED = DATA_RAW / "scraped"
SAVES = REPO_ROOT / "saves"
MERGED = REPO_ROOT / "merged"
ONNX = REPO_ROOT / "onnx"
EVAL_RESULTS = REPO_ROOT / "eval" / "results"
REPORTS = REPO_ROOT / "reports"
ARCHIVE = REPORTS / "archive"
LOGS = REPO_ROOT / "logs"

TRAIN_JSONL = DATA_PROCESSED / "train.jsonl"
VAL_JSONL = DATA_PROCESSED / "val.jsonl"
PYTHON = sys.executable or "python"

# Model registry: keeps tag -> artifact paths + metadata consistent with the
# numbered scripts (10/11 train, 20 merge, 40 export).
MODELS: dict[str, dict] = {
    "qwen3": {
        "label": "Qwen3-8B", "base": "Qwen/Qwen3-8B", "params": "8B",
        "license": "Apache-2.0", "template": "qwen",
        "config": CONFIGS / "qwen3_qdora.yaml",
        "smoke_config": CONFIGS / "qwen3_smoke.yaml",
        "train_script": SCRIPTS / "10_train_qwen3.sh",
        "save": SAVES / "qwen3-8b-qdora",
        "merged": MERGED / "qwen3-8b",
        "onnx": ONNX / "qwen3-8b",
    },
    "phi4": {
        "label": "Phi-4", "base": "microsoft/phi-4", "params": "~14B",
        "license": "MIT", "template": "phi",
        "config": CONFIGS / "phi4_qdora.yaml",
        "smoke_config": None,
        "train_script": SCRIPTS / "11_train_phi4.sh",
        "save": SAVES / "phi4-qdora",
        "merged": MERGED / "phi4",
        "onnx": ONNX / "phi4",
    },
}
TAGS = list(MODELS.keys())


def ensure_scripts_on_path() -> None:
    """Make `scripts/` importable (for report_utils) from any page."""
    p = str(SCRIPTS)
    if p not in sys.path:
        sys.path.insert(0, p)


# ---------------------------------------------------------------------------
# small filesystem helpers
# ---------------------------------------------------------------------------
def human_size(num: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(num) < 1024.0:
            return f"{num:3.1f} {unit}"
        num /= 1024.0
    return f"{num:.1f} PB"


def dir_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for f in path.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total


def path_info(path: Path) -> dict:
    """{exists, size (human), size_bytes} for a file or directory."""
    path = Path(path)
    if not path.exists():
        return {"exists": False, "size": "-", "size_bytes": 0}
    size = path.stat().st_size if path.is_file() else dir_size(path)
    return {"exists": True, "size": human_size(size), "size_bytes": size}


def count_lines(path: Path) -> int:
    path = Path(path)
    if not path.exists():
        return 0
    n = 0
    with path.open(encoding="utf-8-sig", errors="replace") as fh:
        for _ in fh:
            n += 1
    return n


def read_jsonl_head(path: Path, n: int = 5) -> list[dict]:
    rows: list[dict] = []
    path = Path(path)
    if not path.exists():
        return rows
    with path.open(encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
            if len(rows) >= n:
                break
    return rows


def read_json(path: Path) -> dict | None:
    path = Path(path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None


def list_dirs(parent: Path) -> list[Path]:
    parent = Path(parent)
    if not parent.exists():
        return []
    return sorted([p for p in parent.iterdir() if p.is_dir()])


def list_onnx_models() -> list[Path]:
    """ONNX dirs that actually contain a graph (exclude *-fp32 staging)."""
    out = []
    for d in list_dirs(ONNX):
        if d.name.endswith("-fp32"):
            continue
        if any(d.glob("*.onnx")):
            out.append(d)
    return out


def list_merged_models() -> list[Path]:
    out = []
    for d in list_dirs(MERGED):
        if any(d.glob("config.json")) or any(d.glob("*.safetensors")):
            out.append(d)
    return out


def list_scraped_domains() -> list[dict]:
    """One entry per scraped base-domain folder, newest activity first."""
    domains = []
    for d in list_dirs(SCRAPED):
        files = sorted(d.glob("scrape_*.jsonl"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
        if not files:
            continue
        rows = sum(count_lines(f) for f in files)
        domains.append({
            "domain": d.name,
            "path": d,
            "files": files,
            "file_count": len(files),
            "rows": rows,
            "size": path_info(d)["size"],
            "mtime": max(f.stat().st_mtime for f in files),
        })
    domains.sort(key=lambda e: e["mtime"], reverse=True)
    return domains


def list_ingested() -> list[dict]:
    """One entry per ingested source slug, newest activity first."""
    ingested = []
    for source_type in list_dirs(INGEST):
        for d in list_dirs(source_type):
            documents = d / "documents.jsonl"
            if not documents.exists():
                continue
            alpaca = d / "alpaca.jsonl"
            files = [p for p in d.iterdir() if p.is_file()]
            ingested.append({
                "source_type": source_type.name,
                "slug": d.name,
                "path": d,
                "documents": count_lines(documents),
                "alpaca": count_lines(alpaca) if alpaca.exists() else 0,
                "has_alpaca": alpaca.exists(),
                "size": path_info(d)["size"],
                "mtime": max((p.stat().st_mtime for p in files), default=0.0),
                "meta": read_json(d / "meta.json") or {},
            })
    ingested.sort(key=lambda e: e["mtime"], reverse=True)
    return ingested


def ingested_dir(source_type: str, slug: str) -> Path:
    """Resolve the directory of an ingested source from its type and slug."""
    return INGEST / source_type / slug


def delete_ingested(path) -> bool:
    """Delete an ingested run directory. Guarded so it can only remove a
    directory located under the INGEST root. Returns True on success."""
    target = Path(path).resolve()
    root = INGEST.resolve()
    if target == root or root not in target.parents:
        return False
    if not target.is_dir():
        return False
    shutil.rmtree(target, ignore_errors=True)
    return not target.exists()


def ingest_connectors() -> list[dict]:
    try:
        from ingest import registry  # noqa: PLC0415
    except ImportError:
        try:
            sys.path.insert(0, str(REPO_ROOT))
            from ingest import registry  # noqa: PLC0415
        except ImportError:
            return []
    try:
        return registry.list_connectors()
    except ImportError:
        return []


# ---------------------------------------------------------------------------
# high-level status
# ---------------------------------------------------------------------------
def artifact_status() -> dict:
    """Presence/size of the key pipeline artifacts, for the dashboard."""
    status: dict = {
        "data": {
            "train": {**path_info(TRAIN_JSONL), "rows": count_lines(TRAIN_JSONL)},
            "val": {**path_info(VAL_JSONL), "rows": count_lines(VAL_JSONL)},
        },
        "models": {},
        "reports": {},
    }
    for tag, m in MODELS.items():
        status["models"][tag] = {
            "adapter": path_info(m["save"]),
            "merged": path_info(m["merged"]),
            "onnx": path_info(m["onnx"]),
            "metrics": path_info(EVAL_RESULTS / f"{tag}_metrics.json"),
            "scored": path_info(EVAL_RESULTS / f"{tag}_scored.jsonl"),
        }
    status["reports"] = {
        "judge": path_info(EVAL_RESULTS / "judge_results.json"),
        "pdf": path_info(EVAL_RESULTS / "comparison_report.pdf"),
        "markdown": path_info(EVAL_RESULTS / "report.md"),
    }
    return status


def gpu_info() -> dict:
    """nvidia-smi summary + torch CUDA availability (best-effort)."""
    info: dict = {"nvidia_smi": None, "gpus": [], "torch": None}
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run(
                [smi, "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10)
            if out.returncode == 0:
                info["nvidia_smi"] = out.stdout.strip()
                for line in out.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 4:
                        info["gpus"].append({
                            "name": parts[0],
                            "mem_total_mb": parts[1],
                            "mem_used_mb": parts[2],
                            "util_pct": parts[3],
                        })
        except (subprocess.SubprocessError, OSError):
            pass
    try:
        import torch  # noqa: PLC0415

        info["torch"] = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device": (torch.cuda.get_device_name(0)
                       if torch.cuda.is_available() else None),
            "capability": (".".join(map(str, torch.cuda.get_device_capability(0)))
                           if torch.cuda.is_available() else None),
        }
    except Exception:  # noqa: BLE001
        info["torch"] = None

    torch_info = info["torch"] or {}
    info["available"] = bool(torch_info.get("cuda_available"))
    if info["available"]:
        name = torch_info.get("device") or (info["gpus"][0]["name"]
                                             if info["gpus"] else "GPU")
        mem = info["gpus"][0]["mem_total_mb"] + " MiB" if info["gpus"] else "?"
        parts = [name, mem]
        if torch_info.get("version"):
            parts.append(f"torch {torch_info['version']}")
        if torch_info.get("capability"):
            parts.append(f"sm {torch_info['capability']}")
        info["summary"] = "CUDA ready: " + " | ".join(parts)
    elif info["gpus"]:
        # nvidia-smi sees a GPU but torch cannot use CUDA (wrong build/driver).
        info["summary"] = (
            f"GPU detected ({info['gpus'][0]['name']}) but PyTorch cannot use "
            "CUDA. Install a CUDA-enabled torch build for this GPU.")
    else:
        info["summary"] = ("No CUDA GPU detected - training needs the RTX 5090.")
    return info
