"""Validate and search a document's saved topic summaries."""

import base64
import binascii
from collections.abc import Sequence
from typing import Annotated, Literal, Self

import numpy as np
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StringConstraints,
    model_validator,
)

from .clustering import unit_vectors

Text = Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1)]
Positive = Annotated[int, Field(gt=0, strict=True)]
Count = Annotated[int, Field(ge=0, strict=True)]
Component = Annotated[float, Field(strict=True, allow_inf_nan=False)]
Similarity = Annotated[Component, Field(ge=-1, le=1)]
Embedding = Annotated[tuple[Component, ...], Field(min_length=1)]


def _opaque_id(value: str) -> str:
    if not value.strip():
        raise ValueError("ID must contain a nonwhitespace character")
    return value


OpaqueID = Annotated[str, StringConstraints(strict=True), AfterValidator(_opaque_id)]
ChunkIds = Annotated[tuple[OpaqueID, ...], Field(min_length=1)]
SourceText = Annotated[str, StringConstraints(strict=True), AfterValidator(_opaque_id)]  # kept exactly as written


def encode_vector(vector) -> str:
    """A vector as base64 of its little-endian float32 components: a quarter of its size as JSON numbers, and enough
    for a cosine."""
    return base64.b64encode(np.asarray(vector, dtype="<f4").tobytes()).decode("ascii")


def decode_vectors(encoded: Sequence[str], dimension: int) -> np.ndarray:
    """Encoded vectors as unit rows."""
    try:
        rows = [np.frombuffer(base64.b64decode(item, validate=True), dtype="<f4") for item in encoded]
    except (binascii.Error, ValueError) as error:
        raise ValueError("an encoded vector is not base64 of float32 components") from error
    if any(len(row) != dimension for row in rows):
        raise ValueError(f"encoded vectors must have the dimension {dimension}")
    matrix = np.asarray(rows, dtype=np.float64).reshape(len(rows), dimension)
    norms = np.linalg.norm(matrix, axis=1)
    if not np.isfinite(matrix).all() or (norms == 0).any():
        raise ValueError("encoded vectors must be finite and nonzero")
    return matrix / norms[:, None]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class Document(Record):
    document_id: OpaqueID
    source_language: Text
    output_language: Text
    document_category: Text


class Passage(Record):
    chunk_id: OpaqueID
    text: SourceText
    embedding: Embedding


class IndexSettings(Record):
    max_topics: Positive
    keyword_limit: Positive
    chunks_per_keyword: Positive
    max_attempts: Positive
    context_window: Positive
    max_output_tokens: Positive
    embedding_context_window: Positive
    min_size: Positive | None = None
    max_size: Positive | None = None
    min_quote_length: Positive = 16  # characters a quote holds at least: a shorter sentence is joined to the next
    unverified: Literal["stop", "mark"] = "stop"  # what a section whose summary cannot be verified does to the build
    claim_embeddings: StrictBool = True  # store a vector for each claim, which claim search needs

    @model_validator(mode="after")
    def check_limits(self) -> Self:
        if 2 * self.max_output_tokens >= self.context_window:
            raise ValueError("context_window must leave room for source text and both verification token reserves")
        return self


class Evidence(Record):
    chunk_id: OpaqueID
    quote: Annotated[str, StringConstraints(strict=True), AfterValidator(_opaque_id)]


class Claim(Record):
    text: Text
    evidence: Annotated[tuple[Evidence, ...], Field(min_length=1)]


class GroundedSummary(Record):
    title: Text
    claims: Annotated[tuple[Claim, ...], Field(min_length=1)]


class Keyword(Record):
    text: Text
    chunk_ids: ChunkIds


class Section(Record):
    summary: GroundedSummary | None  # None when it could not be verified
    embedding: Embedding  # of its summary and keywords, or the mean of its chunks' when it has no summary
    chunk_ids: ChunkIds
    keywords: tuple[Keyword, ...]
    unverified: Text | None = None  # why it has no summary
    # one encoded vector for each claim, in order (encode_vector); None when the index does not store them
    claim_embeddings: tuple[Text, ...] | None = None
    dropped_claims: Count = 0  # claims of its summary left out because the verifier kept rejecting them

    @model_validator(mode="after")
    def check_verification(self) -> Self:
        if (self.summary is None) != (self.unverified is not None) or (self.summary is None) == bool(self.keywords):
            raise ValueError("a section has a verified summary and keywords, or the reason it has neither")
        if self.claim_embeddings is not None and (
            self.summary is None or len(self.claim_embeddings) != len(self.summary.claims)
        ):
            raise ValueError("a section holds one claim embedding for each claim of its summary")
        return self

    @property
    def uncited_chunk_ids(self) -> tuple[str, ...]:
        """The chunks no claim cites, all of them without a summary: claim search never returns them."""
        cited = {item.chunk_id for claim in (self.summary.claims if self.summary else ()) for item in claim.evidence}
        return tuple(item for item in self.chunk_ids if item not in cited)


class Topic(Record):
    number: Positive
    title: Text | None  # None when none of its sections could be verified
    chunk_ids: ChunkIds
    sections: Annotated[tuple[Section, ...], Field(min_length=1)]
    shared_chunk_ids: tuple[OpaqueID, ...] = ()  # chunks of other topics that lie at least as close to this one

    @property
    def summary(self) -> str:
        return " ".join(dict.fromkeys(
            claim.text for section in self.sections if section.summary for claim in section.summary.claims
        ))


class Reassignment(Record):
    chunk_id: OpaqueID
    from_topic: Positive
    to_topic: Positive


class SummaryMatch(Record):
    topic: Topic
    score: Similarity


class ClaimMatch(Record):
    score: Similarity
    topic: Positive  # the topic's number
    section: Positive  # the section's place in its topic, from 1
    claim: Claim


NO_CLAIM_EMBEDDINGS = "this index holds no claim embeddings: search its summaries, or add them with embed-claims"


class TopicIndex(Record):
    """JSON-serializable topics, evidence, and source memberships."""

    document: Document
    embedding_model: Text
    generation_model: Text
    verification_model: Text
    silhouette: Similarity
    reassignments: tuple[Reassignment, ...]
    topics: Annotated[tuple[Topic, ...], Field(min_length=1)]
    # how the build wrote texts for the embedder (Runtime.embedding_space): queries must be written the same way
    embedding_space: Annotated[str, StringConstraints(strict=True)] = ""

    @model_validator(mode="after")
    def check_membership(self) -> Self:
        membership = {}
        dimension = len(self.topics[0].sections[0].embedding)
        for number, topic in enumerate(self.topics, start=1):
            titles = {section.summary.title for section in topic.sections if section.summary}
            if topic.number != number or (topic.title not in titles if titles else topic.title is not None):
                raise ValueError("topic number or representative title is inconsistent")
            if tuple(item for section in topic.sections for item in section.chunk_ids) != topic.chunk_ids:
                raise ValueError("sections must cover exactly the topic's chunks in order")
            for item in topic.chunk_ids:
                if item in membership:
                    raise ValueError("each chunk ID must belong to exactly one section")
                membership[item] = number
            for section in topic.sections:
                _check_section(section, dimension)

        changed = set()
        for change in self.reassignments:
            if (
                change.chunk_id in changed or membership.get(change.chunk_id) != change.to_topic
                or change.from_topic == change.to_topic or change.from_topic > len(self.topics)
            ):
                raise ValueError("invalid topic reassignment")
            changed.add(change.chunk_id)
        for topic in self.topics:
            shared = topic.shared_chunk_ids
            if len(set(shared)) != len(shared) or any(membership.get(item, topic.number) == topic.number
                                                      for item in shared):
                raise ValueError("shared chunks must be distinct chunks of other topics")
        return self

    @property
    def holds_claim_embeddings(self) -> bool:
        return any(section.claim_embeddings is not None for topic in self.topics for section in topic.sections)

    def search_summaries(
        self, query_embedding: Embedding, *, embedding_model: str, limit: int, min_score: float,
        rank: Literal["auto", "sections", "claims", "both"] = "auto",
    ) -> list[SummaryMatch]:
        """Rank topics by the closeness of their best section vector, of their best claim, or the mean of the two
        ("both"), and return those above the caller's floor; "auto" is "both" when the index holds claim vectors and
        "sections" otherwise. A section without claim vectors stands for its claims with its own vector."""
        if rank not in ("auto", "sections", "claims", "both"):
            raise ValueError('rank must be "auto", "sections", "claims" or "both"')
        if rank == "auto":  # on the Italy bench the mean finds facts as the claims do, and themes as the sections do
            rank = "both" if self.holds_claim_embeddings else "sections"
        query = self._query(query_embedding, embedding_model, limit, min_score)
        if rank != "sections" and not self.holds_claim_embeddings:
            raise ValueError(NO_CLAIM_EMBEDDINGS)
        scores = []
        for topic in self.topics:
            sections, claims = [], []
            for section in topic.sections:
                own = float(unit_vectors([section.embedding], 1)[0] @ query)
                sections.append(own)
                claims.append(own if section.claim_embeddings is None else float(
                    (decode_vectors(section.claim_embeddings, len(query)) @ query).max(),
                ))
            score = {"sections": max(sections), "claims": max(claims), "both": (max(sections) + max(claims)) / 2}[rank]
            scores.append(float(np.clip(score, -1.0, 1.0)))
        order = np.argsort(-np.asarray(scores), kind="stable")
        return [
            SummaryMatch(topic=self.topics[i], score=scores[i])
            for i in order[:limit] if scores[i] >= min_score
        ]

    def search_claims(
        self, query_embedding: Embedding, *, embedding_model: str, limit: int, min_score: float,
    ) -> list[ClaimMatch]:
        """The claims closest to the query, from the whole index, above the caller's floor; equal scores keep the
        document's order."""
        query = self._query(query_embedding, embedding_model, limit, min_score)
        if not self.holds_claim_embeddings:
            raise ValueError(NO_CLAIM_EMBEDDINGS)
        found = []
        for topic in self.topics:
            for place, section in enumerate(topic.sections, start=1):
                if section.claim_embeddings is None:
                    continue
                scores = np.clip(decode_vectors(section.claim_embeddings, len(query)) @ query, -1.0, 1.0)
                found.extend((float(score), topic.number, place, claim)
                             for score, claim in zip(scores, section.summary.claims, strict=True))
        order = np.argsort(-np.asarray([item[0] for item in found]), kind="stable")
        return [
            ClaimMatch(score=found[i][0], topic=found[i][1], section=found[i][2], claim=found[i][3])
            for i in order[:limit] if found[i][0] >= min_score
        ]

    def _query(self, query_embedding: Embedding, embedding_model: str, limit: int, min_score: float) -> np.ndarray:
        """The query as a unit vector, once the search's arguments are checked."""
        if not isinstance(embedding_model, str) or embedding_model.strip() != self.embedding_model:
            raise ValueError("query and topic embeddings must use the same model")
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        if isinstance(min_score, bool) or not -1 <= min_score <= 1:
            raise ValueError("min_score must be between -1 and 1")
        if len(query_embedding) != len(self.topics[0].sections[0].embedding):
            raise ValueError("query and topic embeddings must have the same dimension")
        return unit_vectors([query_embedding], 1)[0]

def _check_section(section: Section, dimension: int) -> None:
    member_ids = set(section.chunk_ids)
    terms = [keyword.text.casefold() for keyword in section.keywords]
    if len(set(terms)) != len(terms):
        raise ValueError("keyword terms must be unique within a section")
    claims = section.summary.claims if section.summary else ()
    if any(evidence.chunk_id not in member_ids for claim in claims for evidence in claim.evidence):
        raise ValueError("summary evidence must reference chunks in its section")
    for keyword in section.keywords:
        refs = set(keyword.chunk_ids)
        if len(refs) != len(keyword.chunk_ids) or not refs <= member_ids:
            raise ValueError("keyword chunk IDs must be unique members of its section")
    if len(section.embedding) != dimension or not any(section.embedding):
        raise ValueError("summary embeddings must be nonzero and share one dimension")
    if section.claim_embeddings is not None:
        decode_vectors(section.claim_embeddings, dimension)
