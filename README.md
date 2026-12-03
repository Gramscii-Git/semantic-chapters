# Semantic Chapters

Semantic Chapters groups document passages by embedding similarity, verifies summaries against quoted source passages, and builds an index for finding the original chunk IDs. Groups represent topics. Related passages can come from different pages.

## Install

```sh
python -m pip install .
semantic-chapters group examples/passages.json
```

The grouping command uses prepared embeddings and runs locally. It evaluates feasible topic counts up to `max_topics` using cosine silhouette. It prefers the smaller count on ties. The single-topic and all-singleton partitions have a neutral score of zero. The optional `min_size` and `max_size` constrain sizes and report each changed chunk assignment. The score describes the partition before rebalancing. Grouping uses quadratic memory in the number of passages.

## Build and search from the terminal

Prepare a JSON file with the document metadata, settings, chunk IDs, passage text, and embeddings. Use [the sample build input](examples/build.json) for the shape. Configure the generation, verification, and embedding endpoints with [the sample runtime file](examples/runtime.json). The CLI uses vLLM-compatible chat completions with JSON schema, embeddings, and tokenization endpoints. Set the model names and endpoints for your deployment. If an endpoint requires authentication, set `token_env` to the name of the environment variable containing its bearer credential.

```sh
semantic-chapters build examples/build.json --runtime runtime.json \
  --checkpoint report.sqlite --output report-topics.json
semantic-chapters search report-topics.json "Did the sample complete the test?" \
  --runtime runtime.json --limit 3 --min-score 0.4
```

Use the same embedding space for input passages and search queries. Calibrate the minimum cosine score on your corpus. Search ranks vectors that contain the section title, its verified claims, and its keyword text. A keyword retains only its text and nearest source chunk IDs. Its temporary vector is used during indexing to locate those chunks.

The pipeline counts input tokens and reserves completion tokens before every generation request. Set the shared context window no higher than the smaller chat model context. Verification batching reserves room for both the candidate and the verdict. A large topic is summarized in multiple source batches. A chunk that cannot fit on its own produces an explicit error and should be split before indexing. The build checks that each cited quote occurs verbatim in its source chunk and sends the title and claims to a separate verification call. The verifier checks whether the evidence supports the claims in context. Verification is model-assisted and its accuracy depends on the models and documents.

Each successful verified summary, keyword extraction, section, and topic is persisted in the checkpoint database. Rerun with the same input, settings, model identifiers and checkpoint to continue. The build rejects a checkpoint for a different configuration. Model responses that violate the schema or grounding checks get up to the configured `max_attempts`. A fenced JSON response is accepted when its contents match the schema. Exhausted retries report the failed step. The final index is written atomically after all topics complete.

## Python API

```python
from pathlib import Path

from semantic_chapters import TopicIndex, build_index

index = build_index(
    passages, document=document, settings=settings, runtime=runtime,
    checkpoint=Path("report.sqlite"),
)
Path("report-topics.json").write_text(index.model_dump_json(), encoding="utf-8")

index = TopicIndex.model_validate_json(Path("report-topics.json").read_bytes())
query_vector = runtime.embed(["Did the sample complete the test?"])[0]
for match in index.search_summaries(
    query_vector, embedding_model=runtime.embedding_model, limit=3, min_score=0.4,
):
    print(match.topic.title, match.topic.summary, match.topic.chunk_ids)
```

The `Runtime` contract accepts generation, embedding and token counting functions. Generation receives the JSON schema and output token allowance in `GenerationRequest`. Input token counting includes the request's model-specific chat template and schema handling. Fetch and cite original passages using the returned chunk IDs.

## Development

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

GitHub Actions builds the distribution, installs its wheel, and runs lint and tests on Python 3.11 and 3.13.

## License

[MIT](LICENSE)
