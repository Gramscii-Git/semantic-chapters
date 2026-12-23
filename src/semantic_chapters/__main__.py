"""Group passages, build a verified topic index, search a saved index, or measure how well it finds answers."""

import argparse
import json
import os
import shutil
import sqlite3
from pathlib import Path
from typing import Annotated, Any
from uuid import uuid4

from filelock import Timeout
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from .build import EMBED_BATCH, build_index, embed_claims
from .clustering import group_passages, unit_vectors
from .endpoints import EmbeddingInputTooLong, RuntimeSettings, http_runtime
from .evaluation import Questions, evaluate
from .generation import Runtime
from .index import (
    NO_CLAIM_EMBEDDINGS,
    Document,
    Embedding,
    IndexSettings,
    OpaqueID,
    Passage,
    Positive,
    Record,
    SourceText,
    TopicIndex,
)


class BuildInput(Record):
    document: Document
    settings: IndexSettings
    passages: Annotated[tuple[Passage, ...], Field(min_length=1)]


class _Grouped(BaseModel):
    """What grouping reads of a passage: a build input's passages also carry their text."""

    model_config = ConfigDict(hide_input_in_errors=True)
    chunk_id: OpaqueID
    embedding: Embedding


class _Limits(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    max_topics: Positive
    min_size: Positive | None = None
    max_size: Positive | None = None


class GroupInput(_Limits):
    passages: Annotated[tuple[_Grouped, ...], Field(min_length=1)]


class _Passages(BaseModel):
    """The passages of a build input, or of any object that holds them with their vectors."""

    model_config = ConfigDict(hide_input_in_errors=True)
    passages: Annotated[tuple[Passage, ...], Field(min_length=1)]


class _Text(Record):
    """A passage to embed, held to what a build input accepts: a vector it already has is replaced."""

    chunk_id: OpaqueID
    text: SourceText
    embedding: Any = None


class _Texts(BaseModel):
    """An input to embed: fields beside its passages stay as they are."""

    model_config = ConfigDict(hide_input_in_errors=True)
    passages: Annotated[tuple[_Text, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def check_unique(self) -> "_Texts":
        if len({item.chunk_id for item in self.passages}) != len(self.passages):
            raise ValueError("passage chunk IDs must be unique")
        return self


class _GroupedBuild(BaseModel):
    """A build input read for grouping: its limits are those of its settings, so an error names them there."""

    model_config = ConfigDict(hide_input_in_errors=True)
    settings: _Limits
    passages: Annotated[tuple[_Grouped, ...], Field(min_length=1)]


def _write(output: Path, text: str) -> None:
    """Write the whole text or nothing: a reader never sees half a file. A new file gets the permissions any new file
    gets, where a tempfile would be closed to other users; one written again keeps its own."""
    temporary = output.parent / f".{uuid4().hex}.tmp"
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            if output.exists():
                shutil.copymode(output, temporary)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(prog="semantic-chapters", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    grouping = commands.add_parser("group", help="group precomputed passage embeddings")
    grouping.add_argument("input", type=Path)
    build = commands.add_parser("build", help="build and save a verified topic index")
    build.add_argument("input", type=Path)
    build.add_argument("--runtime", type=Path, required=True)
    build.add_argument("--checkpoint", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    search = commands.add_parser("search", help="search topics and show the claims of each that answer best")
    claims = commands.add_parser("claims", help="search the claims of the whole index")
    for parser_ in (search, claims):
        parser_.add_argument("index", type=Path)
        parser_.add_argument("query")
        parser_.add_argument("--runtime", type=Path, required=True)
        parser_.add_argument("--limit", type=int, required=True)
        parser_.add_argument("--min-score", type=float, required=True)
    search.add_argument("--claims", type=int, default=3, help="claims shown for each topic (default 3)")
    search.add_argument("--rank", choices=("sections", "claims", "both"), default="auto",
                        help="score a topic by its best section, its best claim, or the mean of the two (the default "
                             "when the index holds claim vectors)")
    search.add_argument("--full", action="store_true", help="show each topic's sections and summary too")
    evaluation = commands.add_parser("evaluate", help="measure how well an index finds the answers to known questions")
    evaluation.add_argument("index", type=Path)
    evaluation.add_argument("questions", type=Path)
    queries = evaluation.add_mutually_exclusive_group(required=True)
    queries.add_argument("--runtime", type=Path)
    queries.add_argument("--query-embeddings", type=Path, help="a JSON array of vectors, one for each question")
    evaluation.add_argument("--passages", type=Path, help="a build input, to compare with searching its passages")
    embedding = commands.add_parser("embed", help="add a vector to each passage of an input")
    embedding.add_argument("input", type=Path)
    embedding.add_argument("--runtime", type=Path, required=True)
    embedding.add_argument("--output", type=Path, required=True)
    adding = commands.add_parser("embed-claims", help="add a vector for each claim to a saved index")
    adding.add_argument("index", type=Path)
    adding.add_argument("--runtime", type=Path, required=True)
    adding.add_argument("--embedding-context-window", type=int, required=True)
    adding.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "group":
            _group(args.input)
        elif args.command == "build":
            _build(args)
        elif args.command == "evaluate":
            _evaluate(args)
        elif args.command == "embed":
            _embed(args)
        elif args.command == "embed-claims":
            _embed_claims(args)
        elif args.command == "claims":
            _claims(args)
        else:
            _search(args)
    except (OSError, KeyError, TypeError, ValueError, Timeout) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


def _group(path: Path) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("the input must be a JSON object")
    if "settings" in payload:  # a build input
        request = _GroupedBuild.model_validate(payload)
        limits = request.settings
    else:
        request = limits = GroupInput.model_validate(payload)
    result = group_passages(
        [item.chunk_id for item in request.passages], [item.embedding for item in request.passages],
        max_topics=limits.max_topics, min_size=limits.min_size, max_size=limits.max_size,
    )
    print(json.dumps({"topics": result.groups, "silhouette": result.silhouette, "reassignments": result.reassignments,
                      "shared": result.shared}))


def _check_paths(args, *names: str) -> None:
    """Distinct paths, and an output that can be written: checked before anything is paid for."""
    paths = [getattr(args, name) for name in names]
    existing = [path for path in paths if path.exists()]
    if len({path.resolve() for path in paths}) != len(paths) or any(  # samefile: one file under two spellings
        os.path.samefile(first, second) for place, first in enumerate(existing) for second in existing[place + 1:]
    ):
        raise ValueError(f"{', '.join(names[:-1])}, and {names[-1]} must use distinct paths")
    output = args.output.resolve()
    if output.is_dir():
        raise ValueError(f"the output {output} is a directory")
    if not output.parent.is_dir():
        raise ValueError(f"the output's directory {output.parent} does not exist")
    if not os.access(output.parent, os.W_OK | os.X_OK):
        raise ValueError(f"the output's directory {output.parent} is not writable")


def _build(args) -> None:
    _check_paths(args, "input", "runtime", "checkpoint", "output")
    request = BuildInput.model_validate_json(args.input.read_bytes())
    runtime = http_runtime(
        RuntimeSettings.model_validate_json(args.runtime.read_bytes()),
        context_window=request.settings.context_window,
        embedding_context_window=request.settings.embedding_context_window,
    )
    try:
        index = build_index(
            request.passages, document=request.document, settings=request.settings, runtime=runtime,
            checkpoint=args.checkpoint,
        )
    except sqlite3.Error as error:
        raise ValueError(f"checkpoint {args.checkpoint}: {error}") from error
    _write(args.output, index.model_dump_json())
    sections = [section for topic in index.topics for section in topic.sections]
    unverified = sum(section.summary is None for section in sections)
    # a low silhouette with topics_at_limit means the count came from max_topics rather than from the document
    print(json.dumps({"index": str(args.output), "topics": len(index.topics), "silhouette": index.silhouette,
                      "topics_at_limit": len(index.topics) == request.settings.max_topics,
                      "reassignments": len(index.reassignments), "unverified_sections": unverified,
                      "claims": sum(len(section.summary.claims) for section in sections if section.summary),
                      "dropped_claims": sum(section.dropped_claims for section in sections),
                      "uncited_passages": sum(len(section.uncited_chunk_ids) for section in sections)}))


def _search(args) -> None:
    if args.claims < 0:
        raise ValueError("--claims must not be negative")
    index = TopicIndex.model_validate_json(args.index.read_bytes())
    if args.rank in ("claims", "both") and not index.holds_claim_embeddings:
        raise ValueError(NO_CLAIM_EMBEDDINGS)  # before the question is paid for
    query = _embed_queries(_runtime_for(index, args.runtime), [args.query])[0]
    matches = index.search_summaries(
        query, embedding_model=index.embedding_model, limit=args.limit, min_score=args.min_score, rank=args.rank,
    )
    shown = args.claims if index.holds_claim_embeddings else 0
    every = sum(len(section.claim_embeddings or ()) for topic in index.topics for section in topic.sections)
    claims = index.search_claims(
        query, embedding_model=index.embedding_model, limit=every, min_score=-1,
    ) if shown and matches else []
    for match in matches:
        topic = match.topic
        result = {"score": match.score, "topic": topic.model_dump(
            mode="json", include={"number", "title", "chunk_ids", "shared_chunk_ids"},
        )}
        if args.full:
            result["topic"]["sections"] = topic.model_dump(
                mode="json", include={"sections"}, exclude={"sections": {"__all__": {"embedding", "claim_embeddings"}}},
            )["sections"]
            result["topic"]["summary"] = topic.summary
        if shown:
            result["claims"] = [
                {"score": item.score, "section": item.section, **item.claim.model_dump(mode="json")}
                for item in claims if item.topic == topic.number
            ][:shown]
        print(json.dumps(result, ensure_ascii=False))


def _claims(args) -> None:
    index = TopicIndex.model_validate_json(args.index.read_bytes())
    if not index.holds_claim_embeddings:
        raise ValueError(NO_CLAIM_EMBEDDINGS)  # before the question is paid for
    query = _embed_queries(_runtime_for(index, args.runtime), [args.query])[0]
    for match in index.search_claims(
        query, embedding_model=index.embedding_model, limit=args.limit, min_score=args.min_score,
    ):
        section = index.topics[match.topic - 1].sections[match.section - 1]
        print(json.dumps({"score": match.score, "topic": match.topic, "section_title": section.summary.title,
                          "section": match.section, **match.claim.model_dump(mode="json")}, ensure_ascii=False))


def _evaluate(args) -> None:
    index = TopicIndex.model_validate_json(args.index.read_bytes())
    questions = Questions.model_validate_json(args.questions.read_bytes()).questions
    if args.runtime:
        runtime = _runtime_for(index, args.runtime)
        queries = _embed_queries(runtime, [item.question for item in questions])
    else:
        queries = TypeAdapter(tuple[Embedding, ...]).validate_json(args.query_embeddings.read_bytes())
    passages = _Passages.model_validate_json(args.passages.read_bytes()).passages if args.passages else None
    print(json.dumps(evaluate(index, questions, queries, passages=passages)))


def _embed(args) -> None:
    """Each passage's text embedded whole, as a document: a passage is never cut, since its text is what quotes are
    checked against. The whole input is embedded again if the embedder stops halfway."""
    _check_paths(args, "input", "runtime", "output")
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("the input must be a JSON object")
    passages = _Texts.model_validate(payload).passages
    config = RuntimeSettings.model_validate_json(args.runtime.read_bytes())
    runtime = http_runtime(config)  # without a window: a text past the server's limit is refused before it is sent
    counts = [runtime.count_embedding_tokens(item.text) for item in passages]
    longest = max(range(len(passages)), key=counts.__getitem__)
    try:  # every passage is checked before any is paid for: the longest fits, or names the limit
        first = runtime.embed([passages[longest].text])
    except EmbeddingInputTooLong as error:
        names = ", ".join(repr(item.chunk_id) for item, count in zip(passages, counts, strict=True)
                          if count > error.limit)
        raise ValueError(f"{'passage' if ',' not in names else 'passages'} {names}: {error}") from error
    runtime = http_runtime(config, embedding_context_window=counts[longest])  # counted: no need to count again
    vectors = []
    for start in range(0, len(passages), EMBED_BATCH):
        batch = [item.text for item in passages[start:start + EMBED_BATCH]]
        embedded = [first[0] if start + place == longest else None for place in range(len(batch))]
        missing = [place for place, vector in enumerate(embedded) if vector is None]
        if missing:  # nothing when the longest passage is alone in its batch: llama.cpp refuses an empty request
            for place, vector in zip(missing, runtime.embed([batch[place] for place in missing]), strict=True):
                embedded[place] = vector
        vectors.extend(unit_vectors(embedded, len(batch)).tolist())
    for item, vector in zip(payload["passages"], vectors, strict=True):
        item["embedding"] = vector
    _write(args.output, json.dumps(payload, ensure_ascii=False))
    print(json.dumps({"output": str(args.output), "passages": len(vectors), "dimension": len(vectors[0])}))


def _embed_claims(args) -> None:
    _check_paths(args, "index", "runtime", "output")
    if args.embedding_context_window < 1:
        raise ValueError("the embedding context window must be positive")
    index = TopicIndex.model_validate_json(args.index.read_bytes())
    runtime = http_runtime(
        RuntimeSettings.model_validate_json(args.runtime.read_bytes()),
        embedding_context_window=args.embedding_context_window,
    )
    index = embed_claims(index, runtime, embedding_context_window=args.embedding_context_window)
    _write(args.output, index.model_dump_json())
    sections = [section for topic in index.topics for section in topic.sections if section.summary]
    print(json.dumps({"output": str(args.output), "sections": len(sections),
                      "claims": sum(len(section.summary.claims) for section in sections),
                      "dimension": len(index.topics[0].sections[0].embedding)}))


def _runtime_for(index: TopicIndex, path: Path) -> Runtime:
    runtime = http_runtime(RuntimeSettings.model_validate_json(path.read_bytes()))
    if runtime.embedding_model != index.embedding_model:
        raise ValueError("runtime and index must use the same embedding model")
    if runtime.embedding_space != index.embedding_space:
        raise ValueError("runtime and index must write texts for the embedder the same way")
    return runtime


def _embed_queries(runtime: Runtime, texts: list[str]) -> list[tuple[float, ...]]:
    """Each text as a unit query vector, sent to the embedder in batches."""
    embed = runtime.embed_queries or runtime.embed
    vectors = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start:start + EMBED_BATCH]
        vectors.extend(map(tuple, unit_vectors(embed(batch), len(batch))))
    return vectors


if __name__ == "__main__":
    main()
