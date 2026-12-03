"""Group and index document passages from their embeddings."""

from .build import build_index
from .clustering import group_passages
from .index import ChapterIndex, Document, IndexSettings, Passage

__all__ = ["ChapterIndex", "Document", "IndexSettings", "Passage", "build_index", "group_passages"]
