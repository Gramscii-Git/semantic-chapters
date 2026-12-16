"""Measure how well an index finds the passages that answer known questions."""

from collections.abc import Sequence
from typing import Annotated

import numpy as np
from pydantic import Field

from .clustering import unit_vectors
from .index import ChunkIds, Passage, Record, Text, TopicIndex

THRESHOLDS = (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7)  # the min_score values a run reports on


class Question(Record):
    question: Text
    chunk_ids: ChunkIds  # the chunks that hold the answer: finding any of them counts


class Questions(Record):
    questions: Annotated[tuple[Question, ...], Field(min_length=1)]


def evaluate(
    index: TopicIndex, questions: Sequence[Question], query_embeddings, *,
    passages: Sequence[Passage] | None = None, thresholds: Sequence[float] = THRESHOLDS,
) -> dict:
    """Where the answer to each question first appears when the index is searched for it: in its topics, and in the
    passages themselves when they are given, so the index can be compared with searching the passages directly. A
    rank is the position of the first result that holds one of the question's chunks. With claim vectors, the chunks
    cited by the closest claims are ranked too, and so are the topics, by their closest claim."""
    _check_held(questions, {item for topic in index.topics for item in topic.chunk_ids}, "the index does not hold")
    if passages is not None:  # passages of another document would leave answers unfindable, in silence
        _check_held(questions, {item.chunk_id for item in passages}, "the passages do not hold")
    if len(query_embeddings) != len(questions):
        raise ValueError("evaluation needs one query embedding for each question")
    dimension = len(index.topics[0].sections[0].embedding)
    if any(len(vector) != dimension for vector in query_embeddings):
        raise ValueError(f"query embeddings must have the index's dimension, {dimension}")
    queries = unit_vectors(query_embeddings, len(questions))

    first_topics, topic_ranks = [], []
    for question, query in zip(questions, queries, strict=True):
        matches = index.search_summaries(
            tuple(query), embedding_model=index.embedding_model, limit=len(index.topics), min_score=-1,
            rank="sections",
        )
        first_topics.append(matches[0])
        topic_ranks.append(_rank([match.topic.chunk_ids for match in matches], question.chunk_ids))
    methods = {"topics": _measures(topic_ranks, [len(match.topic.chunk_ids) for match in first_topics])}

    if passages is not None:
        vectors = unit_vectors([item.embedding for item in passages], len(passages))
        if vectors.shape[1] != dimension:
            raise ValueError(f"passage embeddings must have the index's dimension, {dimension}")
        ranks = []
        for question, query in zip(questions, queries, strict=True):
            order = np.argsort(-(vectors @ query), kind="stable")
            ranks.append(_rank([(passages[i].chunk_id,) for i in order], question.chunk_ids))
        methods["passages"] = _measures(ranks, [1] * len(questions))

    if index.holds_claim_embeddings:
        claims = sum(len(section.claim_embeddings or ()) for topic in index.topics for section in topic.sections)
        ranks = []
        for question, query in zip(questions, queries, strict=True):
            matches = index.search_claims(
                tuple(query), embedding_model=index.embedding_model, limit=claims, min_score=-1,
            )
            # the chunks the claims cite, in the order of their best claim; a chunk no claim cites is never found
            cited = dict.fromkeys(evidence.chunk_id for match in matches for evidence in match.claim.evidence)
            ranks.append(_rank([(item,) for item in cited], question.chunk_ids))
        methods["claims"] = _measures(ranks, [1] * len(questions))

        firsts, ranks = [], []
        for question, query in zip(questions, queries, strict=True):
            matches = index.search_summaries(
                tuple(query), embedding_model=index.embedding_model, limit=len(index.topics), min_score=-1,
                rank="claims",
            )
            firsts.append(len(matches[0].topic.chunk_ids))
            ranks.append(_rank([match.topic.chunk_ids for match in matches], question.chunk_ids))
        methods["topics_by_claim"] = _measures(ranks, firsts)

    return {
        "questions": len(questions),
        "methods": methods,
        "thresholds": [
            {
                "min_score": score,
                "answered": sum(match.score >= score for match in first_topics),
                "correct": sum(match.score >= score and rank == 1
                               for match, rank in zip(first_topics, topic_ranks, strict=True)),
            }
            for score in thresholds
        ],
    }


def _check_held(questions: Sequence[Question], held: set[str], where: str) -> None:
    for number, question in enumerate(questions, start=1):
        if missing := [item for item in question.chunk_ids if item not in held]:
            raise ValueError(f"question {number} names chunk IDs {where}: {', '.join(missing)}")


def _rank(results: Sequence[Sequence[str]], expected: Sequence[str]) -> int | None:
    """The 1-based position of the first result holding an expected chunk, None when none does."""
    wanted = set(expected)
    return next((place for place, chunks in enumerate(results, start=1) if wanted & set(chunks)), None)


def _measures(ranks: Sequence[int | None], read_first: Sequence[int]) -> dict:
    """Hits in the first and first three results, mean reciprocal rank (a missed answer counts 0), and how many
    passages the first result gives to read, on average."""
    count = len(ranks)
    return {
        "hit@1": round(sum(rank == 1 for rank in ranks) / count, 4),
        "hit@3": round(sum(rank is not None and rank <= 3 for rank in ranks) / count, 4),
        "mrr": round(sum(1 / rank for rank in ranks if rank) / count, 4),
        "chunks_in_first": round(sum(read_first) / count, 4),
    }
