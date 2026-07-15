from __future__ import annotations

from ingest.schema import Document


class SourceConnector:
    name: str = ""
    source_type: str = ""
    enabled: bool = True
    coming_soon: bool = False

    def __init__(self, **kwargs):
        self.options = dict(kwargs)

    def scan(self) -> list[Document]:
        raise NotImplementedError(f"{self.__class__.__name__}.scan() is not implemented")

    def extract(self) -> list[Document]:
        return self.scan()

    def summarize(self) -> dict:
        docs = self.extract()
        return {
            "name": self.name,
            "source_type": self.source_type,
            "count": len(docs),
            "documents": len(docs),
        }

    def metadata(self) -> dict:
        return {
            "name": self.name,
            "source_type": self.source_type,
            "enabled": self.enabled,
            "coming_soon": self.coming_soon,
        }

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"name={self.name!r}, source_type={self.source_type!r}, "
            f"enabled={self.enabled!r}, coming_soon={self.coming_soon!r})"
        )
