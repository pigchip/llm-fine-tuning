from __future__ import annotations

import importlib
import pkgutil
from typing import Type

from ingest.base import SourceConnector

CONNECTORS: dict[str, Type[SourceConnector]] = {}
_BUILTINS_LOADED = False


def register(cls: Type[SourceConnector]) -> Type[SourceConnector]:
    source_type = getattr(cls, "source_type", "")
    if not source_type:
        raise ValueError(f"{cls.__name__} must define source_type")
    CONNECTORS[source_type] = cls
    return cls


def load_builtin_connectors() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    try:
        connectors_pkg = importlib.import_module("ingest.connectors")
    except ImportError:
        return

    for module_info in pkgutil.iter_modules(connectors_pkg.__path__):
        module_name = f"{connectors_pkg.__name__}.{module_info.name}"
        try:
            importlib.import_module(module_name)
        except ImportError:
            continue


def get_connector(source_type: str) -> Type[SourceConnector]:
    load_builtin_connectors()
    try:
        return CONNECTORS[source_type]
    except KeyError as exc:
        available = ", ".join(sorted(CONNECTORS)) or "none"
        raise KeyError(
            f"No connector registered for source_type {source_type!r}. "
            f"Available source types: {available}."
        ) from exc


def list_connectors() -> list[dict]:
    load_builtin_connectors()
    return [
        {
            "source_type": source_type,
            "name": getattr(cls, "name", ""),
            "enabled": getattr(cls, "enabled", True),
            "coming_soon": getattr(cls, "coming_soon", False),
        }
        for source_type, cls in sorted(CONNECTORS.items())
    ]
