from __future__ import annotations

from ingest.base import SourceConnector
from ingest.registry import register


@register
class AzureDevOpsConnector(SourceConnector):
    """Azure DevOps ingestion for Repositories, Wiki, Work Items, Pull Requests, Pipelines, and Boards via the azure-devops SDK + Git."""

    name = "Azure DevOps"
    source_type = "azure_devops"
    enabled = False
    coming_soon = True

    def scan(self) -> list:
        raise NotImplementedError("The Azure DevOps connector is coming soon and is not enabled yet.")

    def extract(self) -> list:
        raise NotImplementedError("The Azure DevOps connector is coming soon and is not enabled yet.")
