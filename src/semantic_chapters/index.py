"""Validate and search a document's saved chapter summaries."""

from typing import Annotated, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from .clustering import _unit_vectors

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Positive = Annotated[int, Field(gt=0, strict=True)]
Component = Annotated[float, Field(strict=True, allow_inf_nan=False)]
Embedding = Annotated[tuple[Component, ...], Field(min_length=1)]
ChunkIds = Annotated[tuple[Text, ...], Field(min_length=1)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class Document(Record):
    document_id: Text
    source_language: Text
    output_language: Text
    document_category: Text


class Passage(Record):
    chunk_id: Text
    text: Text
    embedding: Embedding


class IndexSettings(Record):
    chapter_count: Positive
    min_size: Positive
    max_size: Positive
    keyword_limit: Positive
    chunks_per_keyword: Positive


class Keyword(Record):
    text: Text
    embedding: Embedding
    chunk_ids: ChunkIds


class Chapter(Record):
    number: Positive
    title: Text
    summary: Text
    embedding: Embedding
    chunk_ids: ChunkIds
    keywords: Annotated[tuple[Keyword, ...], Field(min_length=1)]


class SummaryMatch(Record):
    chapter: Chapter
    score: Component


class ChapterIndex(Record):
    """JSON-serializable summaries and their original chunk memberships."""

    document: Document
    embedding_model: Text
    chapters: Annotated[tuple[Chapter, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def check_membership(self) -> Self:
        chunk_ids = set()
        dimension = len(self.chapters[0].embedding)
        for number, chapter in enumerate(self.chapters, start=1):
            if chapter.number != number:
                raise ValueError("chapter numbers must follow document order")

            member_ids = set(chapter.chunk_ids)
            if len(member_ids) != len(chapter.chunk_ids) or chunk_ids & member_ids:
                raise ValueError("each chunk ID must belong to exactly one chapter")
            chunk_ids.update(member_ids)

            terms = [keyword.text.casefold() for keyword in chapter.keywords]
            if len(set(terms)) != len(terms):
                raise ValueError("keyword terms must be unique within a chapter")
            for keyword in chapter.keywords:
                refs = set(keyword.chunk_ids)
                if len(refs) != len(keyword.chunk_ids) or not refs <= member_ids:
                    raise ValueError("keyword chunk IDs must be unique members of its chapter")
            vectors = [chapter.embedding, *(keyword.embedding for keyword in chapter.keywords)]
            if any(len(vector) != dimension or not any(vector) for vector in vectors):
                raise ValueError("summary and keyword embeddings must be nonzero and share one dimension")
        return self

    def search_summaries(
        self, query_embedding: Embedding, *, embedding_model: str, limit: int,
    ) -> list[SummaryMatch]:
        """Rank chapter summaries and return their original chunk IDs."""
        if embedding_model != self.embedding_model:
            raise ValueError("query and chapter embeddings must use the same model")
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        if len(query_embedding) != len(self.chapters[0].embedding):
            raise ValueError("query and chapter embeddings must have the same dimension")

        query = _unit_vectors([query_embedding], 1)[0]
        summaries = _unit_vectors([chapter.embedding for chapter in self.chapters], len(self.chapters))
        scores = np.clip(summaries @ query, -1.0, 1.0)
        order = np.argsort(-scores, kind="stable")[:limit]
        return [SummaryMatch(chapter=self.chapters[i], score=float(scores[i])) for i in order]
