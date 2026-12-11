"""Group passages, build a verified topic index, or search a saved index."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated

from filelock import Timeout
from pydantic import Field

from .build import build_index
from .clustering import group_passages, unit_vectors
from .endpoints import RuntimeSettings, http_runtime
from .index import Document, IndexSettings, Passage, Record, TopicIndex


class BuildInput(Record):
    document: Document
    settings: IndexSettings
    passages: Annotated[tuple[Passage, ...], Field(min_length=1)]


def _write_index(output: Path, index: TopicIndex) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(index.model_dump_json())
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    grouping = commands.add_parser("group", help="group precomputed passage embeddings")
    grouping.add_argument("input", type=Path)
    build = commands.add_parser("build", help="build and save a verified topic index")
    build.add_argument("input", type=Path)
    build.add_argument("--runtime", type=Path, required=True)
    build.add_argument("--checkpoint", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    search = commands.add_parser("search", help="search topic summaries and return source IDs")
    search.add_argument("index", type=Path)
    search.add_argument("query")
    search.add_argument("--runtime", type=Path, required=True)
    search.add_argument("--limit", type=int, required=True)
    search.add_argument("--min-score", type=float, required=True)
    args = parser.parse_args()
    try:
        if args.command == "group":
            _group(args.input)
        elif args.command == "build":
            _build(args)
        else:
            _search(args)
    except (OSError, KeyError, TypeError, ValueError, Timeout) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


def _group(path: Path) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    passages = payload["passages"]
    result = group_passages(
        [item["chunk_id"] for item in passages], [item["embedding"] for item in passages],
        max_topics=payload["max_topics"], min_size=payload.get("min_size"), max_size=payload.get("max_size"),
    )
    print(json.dumps({"topics": result.groups, "silhouette": result.silhouette, "reassignments": result.reassignments,
                      "shared": result.shared}))


def _build(args) -> None:
    paths = {getattr(args, name).resolve() for name in ("input", "runtime", "checkpoint", "output")}
    if len(paths) != 4:
        raise ValueError("input, runtime, checkpoint, and output must use distinct paths")
    request = BuildInput.model_validate_json(args.input.read_bytes())
    runtime = http_runtime(
        RuntimeSettings.model_validate_json(args.runtime.read_bytes()),
        context_window=request.settings.context_window,
        embedding_context_window=request.settings.embedding_context_window,
    )
    index = build_index(
        request.passages, document=request.document, settings=request.settings, runtime=runtime,
        checkpoint=args.checkpoint,
    )
    _write_index(args.output, index)
    unverified = sum(section.summary is None for topic in index.topics for section in topic.sections)
    # a low silhouette with topics_at_limit means the count came from max_topics rather than from the document
    print(json.dumps({"index": str(args.output), "topics": len(index.topics), "silhouette": index.silhouette,
                      "topics_at_limit": len(index.topics) == request.settings.max_topics,
                      "reassignments": len(index.reassignments), "unverified_sections": unverified}))


def _search(args) -> None:
    runtime = http_runtime(RuntimeSettings.model_validate_json(args.runtime.read_bytes()))
    index = TopicIndex.model_validate_json(args.index.read_bytes())
    if runtime.embedding_model != index.embedding_model:
        raise ValueError("runtime and index must use the same embedding model")
    runtime.count_embedding_tokens(args.query)
    query = tuple(unit_vectors(runtime.embed([args.query]), 1)[0])
    for match in index.search_summaries(
        query, embedding_model=runtime.embedding_model, limit=args.limit, min_score=args.min_score,
    ):
        result = match.model_dump(mode="json", exclude={"topic": {"sections": {"__all__": {"embedding"}}}})
        result["topic"]["summary"] = match.topic.summary
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
