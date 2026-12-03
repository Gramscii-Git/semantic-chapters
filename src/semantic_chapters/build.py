"""Build searchable chapter summaries and connect keywords to source passages."""

import json
from collections.abc import Callable, Sequence
from importlib.resources import files
from string import Formatter
from typing import Annotated

import numpy as np
from pydantic import Field

from .clustering import _unit_vectors, group_passages
from .index import (
    Chapter,
    ChapterIndex,
    Document,
    IndexSettings,
    Keyword,
    Passage,
    Record,
    Text,
)


class _SummaryResponse(Record):
    title: Text
    summary: Text


class _KeywordResponse(Record):
    keywords: Annotated[tuple[Text, ...], Field(min_length=1)]


def _load_prompt(name: str, parameters: set[str]) -> str:
    prompt = files("semantic_chapters").joinpath("prompts", name).read_text(encoding="utf-8")
    fields = [
        (field, spec, conversion) for _, field, spec, conversion in Formatter().parse(prompt)
        if field is not None
    ]
    if {field for field, _, _ in fields} != parameters or any(
        spec or conversion is not None for _, spec, conversion in fields
    ):
        raise ValueError(f"{name} must declare exactly these placeholders: {', '.join(sorted(parameters))}")
    return prompt


def build_index(
    passages: Sequence[Passage],
    *,
    document: Document,
    settings: IndexSettings,
    embedding_model: str,
    generate: Callable[[str], str],
    embed: Callable[[list[str]], Sequence[Sequence[float]] | np.ndarray],
) -> ChapterIndex:
    """Group passages, generate summaries and keywords, and index their embeddings."""
    if not isinstance(embedding_model, str) or not embedding_model.strip():
        raise ValueError("embedding_model must identify the encoder used for all vectors")
    context = document.model_dump(exclude={"document_id"})
    common_fields = set(context)
    summarize = _load_prompt("chapter_summary.md", common_fields | {"passages_json"})
    extract = _load_prompt("chapter_keywords.md", common_fields | {"summary_json", "keyword_limit"})

    ids = [passage.chunk_id for passage in passages]
    vectors = [passage.embedding for passage in passages]
    groups = group_passages(
        ids, vectors, chapter_count=settings.chapter_count,
        min_size=settings.min_size, max_size=settings.max_size,
    )
    by_id = dict(zip(ids, passages, strict=True))
    unit_vectors = _unit_vectors(vectors, len(ids))
    position = {item: index for index, item in enumerate(ids)}
    chapters = []
    for number, members in enumerate(groups, start=1):
        content = json.dumps([
            {"chunk_id": item, "text": by_id[item].text} for item in members
        ], ensure_ascii=False)
        try:
            summary = _SummaryResponse.model_validate_json(generate(summarize.format(
                **context, passages_json=content,
            )))
            keywords = _KeywordResponse.model_validate_json(generate(extract.format(
                **context, keyword_limit=settings.keyword_limit, summary_json=summary.model_dump_json(),
            ))).keywords
            if len(keywords) > settings.keyword_limit:
                raise ValueError("keyword response exceeds the requested limit")
            if len({word.casefold() for word in keywords}) != len(keywords):
                raise ValueError("keyword response contains duplicates")

            embedded = _unit_vectors(embed([summary.summary, *keywords]), len(keywords) + 1)
            if embedded.shape[1] != unit_vectors.shape[1]:
                raise ValueError("summary and keyword vectors must share the source embedding dimension")
        except ValueError as error:
            raise ValueError(f"chapter {number}: {error}") from error

        chunk_vectors = unit_vectors[[position[item] for item in members]]
        keyword_records = []
        for keyword, vector in zip(keywords, embedded[1:], strict=True):
            scores = chunk_vectors @ vector
            top = np.argsort(-scores, kind="stable")[:settings.chunks_per_keyword]
            keyword_records.append(Keyword(
                text=keyword, embedding=tuple(vector), chunk_ids=tuple(members[index] for index in top),
            ))
        chapters.append(Chapter(
            number=number, title=summary.title, summary=summary.summary,
            embedding=tuple(embedded[0]), chunk_ids=tuple(members), keywords=tuple(keyword_records),
        ))
    return ChapterIndex(document=document, embedding_model=embedding_model, chapters=tuple(chapters))
