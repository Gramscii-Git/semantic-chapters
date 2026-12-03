"""Build verified topic summaries and checkpoint completed work."""

import hashlib
import json
from collections.abc import Iterator, Sequence
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

import numpy as np
from pydantic import Field, StrictBool, TypeAdapter

from .checkpoint import Checkpoint, open_checkpoint
from .clustering import Grouping, group_passages, unit_vectors
from .generation import (
    GenerationRequest,
    InputBudgetError,
    ModelOutputError,
    Runtime,
    checked_output,
    fits,
    load_prompt,
)
from .index import (
    Claim,
    Document,
    GroundedSummary,
    IndexSettings,
    Keyword,
    Passage,
    Positive,
    Reassignment,
    Record,
    Section,
    Text,
    Topic,
    TopicIndex,
)


class _KeywordResponse(Record):
    keywords: Annotated[tuple[Text, ...], Field(min_length=1)]


class _Verdict(Record):
    title_supported: StrictBool
    unsupported_claims: tuple[Positive, ...]


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class _Requests:
    def __init__(self, document: Document, settings: IndexSettings, runtime: Runtime):
        self.context = document.model_dump(exclude={"document_id"})
        self.settings = settings
        self.models = {
            field: TypeAdapter(Text).validate_python(getattr(runtime, field))
            for field in ("generation_model", "verification_model", "embedding_model")
        }
        common = set(self.context) | {"feedback"}
        self.prompts = {
            "summary": load_prompt("chapter_summary.md", common | {"passages_json"}),
            "keywords": load_prompt("chapter_keywords.md", common | {"summary_json", "keyword_limit"}),
            "verification": load_prompt("verify_summary.md", common | {"summary_json", "passages_json"}),
        }
        self.schemas = {
            "summary": GroundedSummary.model_json_schema(),
            "keywords": _KeywordResponse.model_json_schema(),
            "verification": _Verdict.model_json_schema(),
        }
        self.schemas["keywords"]["properties"]["keywords"]["maxItems"] = settings.keyword_limit

    def request(self, task: str, feedback: str, **fields: str | int) -> GenerationRequest:
        model = self.models["verification_model" if task == "verification" else "generation_model"]
        return GenerationRequest(
            model=model, task=task, prompt=self.prompts[task].format(**self.context, feedback=feedback, **fields),
            schema=self.schemas[task], max_output_tokens=self.settings.max_output_tokens,
        )


def build_index(
    passages: Sequence[Passage],
    *,
    document: Document,
    settings: IndexSettings,
    runtime: Runtime,
    checkpoint: Path,
) -> TopicIndex:
    """Group and verify passages, preserving completed topics across invocations."""
    requests = _Requests(document, settings, runtime)
    builder = _IndexBuild(passages, settings, runtime, requests)
    manifest = {
        "version": version("gramscii-semantic-chapters"),
        "document": document.model_dump(),
        "settings": settings.model_dump(),
        "models": requests.models,
        "prompts": requests.prompts,
        "groups": builder.grouping.groups,
        "passages": [item.model_dump() for item in passages],
    }
    with open_checkpoint(checkpoint, manifest) as saved:
        topics = tuple(
            saved.remember(f"topic:{number}", Topic, partial(builder.topic, number, ids, saved))
            for number, ids in enumerate(builder.grouping.groups, start=1)
        )
    return TopicIndex(
        document=document, embedding_model=requests.models["embedding_model"],
        generation_model=requests.models["generation_model"], verification_model=requests.models["verification_model"],
        silhouette=builder.grouping.silhouette, topics=topics,
        reassignments=tuple(
            Reassignment(chunk_id=item, from_topic=before, to_topic=after)
            for item, before, after in builder.grouping.reassignments
        ),
    )


class _IndexBuild:
    def __init__(self, passages, settings: IndexSettings, runtime: Runtime, requests: _Requests):
        self.settings, self.runtime, self.requests = settings, runtime, requests
        ids = [item.chunk_id for item in passages]
        embeddings = [item.embedding for item in passages]
        self.grouping: Grouping = group_passages(
            ids, embeddings, max_topics=settings.max_topics,
            min_size=settings.min_size, max_size=settings.max_size,
        )
        self.passages = dict(zip(ids, passages, strict=True))
        self.vectors = dict(zip(ids, unit_vectors(embeddings, len(ids)), strict=True))

    def topic(self, number: int, ids: tuple[str, ...], saved: Checkpoint) -> Topic:
        batches = list(self.batches(ids))
        sections = []
        for batch, members in enumerate(batches, start=1):
            members_key = hashlib.sha256(_json(members).encode()).hexdigest()
            key = f"topic:{number}:section:{batch}:{members_key}"
            try:
                sections.append(saved.remember(key, Section, partial(self.section, key, members, saved)))
            except (ModelOutputError, InputBudgetError) as error:
                raise type(error)(f"topic {number}, section {batch}: {error}") from error
        centroid = np.mean([self.vectors[item] for item in ids], axis=0)
        representative = max(
            sections, key=lambda section: np.mean([self.vectors[item] for item in section.chunk_ids], axis=0) @ centroid,
        )
        return Topic(number=number, title=representative.summary.title, chunk_ids=ids, sections=tuple(sections))

    def batches(self, ids: tuple[str, ...]) -> Iterator[tuple[str, ...]]:
        batch: tuple[str, ...] = ()
        for item in ids:
            candidate = (*batch, item)
            if self.batch_fits(candidate):
                batch = candidate
                continue
            if batch:
                yield batch
            batch = (item,)
            if not self.batch_fits(batch):
                raise InputBudgetError(f"source chunk {item!r} cannot fit; split it before indexing")
        if batch:
            yield batch

    def batch_fits(self, ids: tuple[str, ...]) -> bool:
        passages = self.source_json(ids)
        summary = self.requests.request("summary", "", passages_json=passages)
        verification = self.requests.request("verification", "", passages_json=passages, summary_json="")
        return fits(self.runtime, summary, self.settings.context_window) and fits(
            self.runtime, verification, self.settings.context_window, reserve=self.settings.max_output_tokens,
        )

    def source_json(self, ids: tuple[str, ...]) -> str:
        return _json([{"chunk_id": item, "text": self.passages[item].text} for item in ids])

    def section(self, key: str, ids: tuple[str, ...], saved: Checkpoint) -> Section:
        passages = self.source_json(ids)
        draft = saved.remember(
            f"{key}:verified", GroundedSummary,
            lambda: checked_output(
                self.runtime, self.settings,
                lambda feedback: self.requests.request("summary", feedback, passages_json=passages),
                GroundedSummary, lambda value: self.verify(value, ids, passages),
            ),
        )
        summary_json = _json({"title": draft.title, "claims": [claim.text for claim in draft.claims]})
        terms = saved.remember(
            f"{key}:keywords", _KeywordResponse,
            lambda: checked_output(
                self.runtime, self.settings, lambda feedback: self.requests.request(
                    "keywords", feedback, summary_json=summary_json, keyword_limit=self.settings.keyword_limit,
                ),
                _KeywordResponse, self.check_keywords,
            ),
        ).keywords
        enriched = "\n".join([draft.title, *(claim.text for claim in draft.claims), *terms])
        inputs = [enriched, *terms]
        for item in inputs:
            count = self.runtime.count_embedding_tokens(item)
            if type(count) is not int or count < 0:
                raise ValueError("the embedding tokenizer must return a nonnegative integer")
            if count > self.settings.embedding_context_window:
                raise InputBudgetError("summary or keyword exceeds the configured embedding context")

        embedded = unit_vectors(self.runtime.embed(inputs), len(inputs))
        chunk_vectors = np.asarray([self.vectors[item] for item in ids])
        if embedded.shape[1] != chunk_vectors.shape[1]:
            raise ValueError("summary, keyword, and source embeddings must share one dimension")
        keywords = []
        for term, vector in zip(terms, embedded[1:], strict=True):
            scores = chunk_vectors @ vector
            top = np.argsort(-scores, kind="stable")[:self.settings.chunks_per_keyword]
            keywords.append(Keyword(text=term, chunk_ids=tuple(ids[index] for index in top)))
        return Section(summary=draft, embedding=tuple(embedded[0]), chunk_ids=ids, keywords=tuple(keywords))

    def check_keywords(self, response: _KeywordResponse) -> None:
        if len(response.keywords) > self.settings.keyword_limit:
            raise ModelOutputError("return no more than the requested number of keywords")
        if len({word.casefold() for word in response.keywords}) != len(response.keywords):
            raise ModelOutputError("return distinct keywords")

    def verify(self, summary: GroundedSummary, ids: tuple[str, ...], passages: str) -> None:
        member_ids = set(ids)
        for number, claim in enumerate(summary.claims, start=1):
            for evidence in claim.evidence:
                if evidence.chunk_id not in member_ids or evidence.quote not in self.passages[evidence.chunk_id].text:
                    raise ModelOutputError(f"claim {number} requires a verbatim quote from its cited source chunk")

        pending: tuple[Claim, ...] = ()
        for claim in summary.claims:
            candidate = (*pending, claim)
            if fits(self.runtime, self.verification_request(summary.title, candidate, passages, ""),
                    self.settings.context_window):
                pending = candidate
                continue
            if pending:
                self.verify_batch(summary.title, pending, passages)
            pending = (claim,)
            if not fits(self.runtime, self.verification_request(summary.title, pending, passages, ""),
                        self.settings.context_window):
                raise ModelOutputError("a claim and its evidence exceed the verification budget; shorten them")
        if pending:
            self.verify_batch(summary.title, pending, passages)

    def verification_request(
        self, title: str, claims: tuple[Claim, ...], passages: str, feedback: str,
    ) -> GenerationRequest:
        candidate = GroundedSummary(title=title, claims=claims)
        return self.requests.request(
            "verification", feedback, summary_json=candidate.model_dump_json(), passages_json=passages,
        )

    def verify_batch(self, title: str, claims: tuple[Claim, ...], passages: str) -> None:
        def check_indices(verdict: _Verdict) -> None:
            indices = verdict.unsupported_claims
            if len(set(indices)) != len(indices) or any(index > len(claims) for index in indices):
                raise ModelOutputError("return unique one-based claim indices from the candidate")

        verdict = checked_output(
            self.runtime, self.settings,
            lambda feedback: self.verification_request(title, claims, passages, feedback),
            _Verdict, check_indices,
        )
        if not verdict.title_supported or verdict.unsupported_claims:
            raise ModelOutputError(
                f"verification rejected title_supported={verdict.title_supported}, claims={verdict.unsupported_claims}"
            )
