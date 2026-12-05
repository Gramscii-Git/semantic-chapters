# Semantic Chapters

[![PyPI version](https://img.shields.io/pypi/v/gramscii-semantic-chapters)](https://pypi.org/project/gramscii-semantic-chapters/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)](https://pypi.org/project/gramscii-semantic-chapters/)

Semantic Chapters groups document passages by embedding similarity, verifies summaries against quoted source passages, and builds an index for finding the original chunk IDs. Groups represent topics. Related passages can come from different pages.

## Install

```sh
pip install gramscii-semantic-chapters
```

The examples are available from the repository. Download [passages.json](https://raw.githubusercontent.com/Gramscii-Git/semantic-chapters/main/examples/passages.json) into your working directory and run:

```sh
semantic-chapters group passages.json
```

The grouping command uses prepared embeddings and runs locally. It evaluates feasible topic counts up to `max_topics` using cosine silhouette. It prefers the smaller count on ties. The single-topic and all-singleton partitions have a neutral score of zero. The optional `min_size` and `max_size` constrain sizes and report each changed chunk assignment. The score describes the partition before rebalancing. Grouping uses quadratic memory in the number of passages.

## Build and search from the terminal

Prepare a JSON file with the document metadata, settings, chunk IDs, passage text, and embeddings. Use [the sample build input](https://raw.githubusercontent.com/Gramscii-Git/semantic-chapters/main/examples/build.json) for the shape. Configure the generation, verification, and embedding endpoints with [the sample runtime file](https://raw.githubusercontent.com/Gramscii-Git/semantic-chapters/main/examples/runtime.json). The CLI uses vLLM-compatible chat completions with JSON schema, embeddings, and tokenization endpoints. Set the model names and endpoints for your deployment. If an endpoint requires authentication, set `token_env` to the name of the environment variable containing its bearer credential.

Save the downloaded samples as `build.json` and `runtime.json` in your working directory, then run:

```sh
semantic-chapters build build.json --runtime runtime.json \
  --checkpoint report.sqlite --output report-topics.json
semantic-chapters search report-topics.json "Did the sample complete the test?" \
  --runtime runtime.json --limit 3 --min-score 0.4
```

Use the same embedding space for input passages and search queries. Search ranks vectors that contain the section title, its verified claims, and its keyword text. A keyword retains only its text and nearest source chunk IDs. Its temporary vector is used during indexing to locate those chunks.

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

## Indexing cost

Clustering uses cosine similarity over the embeddings already computed for the chunks. The language model runs on the resulting topic sections. Each section typically takes three generative requests. One produces the title and claims, one verifies them against excerpts, and one extracts keywords. Long topics can span several sections, and verification batches or retries can add requests. Embedding and token counting have their own cost. For example, 1,000 chunks grouped into 20 single-section topics would take 60 generative requests if every stage fits and succeeds on the first attempt.

The standard Microsoft GraphRAG indexing pipeline uses an LLM to extract entities and relationships from each text unit, then summarizes graph descriptions and communities. FastGraphRAG uses linguistic methods for extraction and still generates community reports. Semantic Chapters produces a topic index for passage retrieval. Grouping and summaries can miss relevant details, so the index keeps the original chunk IDs and cited excerpts. Measure input and output tokens as well as request counts to compare the cost of indexing the same corpus. [Microsoft GraphRAG indexing methods](https://microsoft.github.io/graphrag/index/methods/)

## Integrate with hybrid retrieval

The built-in search ranks enriched summary embeddings by cosine similarity and returns topics with their original chunk IDs. A chat application can show the topic titles as selectable search scopes. Selecting a topic supplies its chunk IDs as an allowlist for the application's passage search, within the user's existing access permissions.

A host application can also index topic summaries as the first stage of a hybrid search. Apply metadata and access filters, search by meaning and with BM25, fuse the scores, and rerank the summary candidates. A second query variant and a starting fusion weight of 70% vector and 30% BM25 are configurable choices for that host. Expand the selected summaries to their chunk IDs, then retrieve and rank the original passages for the answer and citations.

A compact summary index can narrow the candidate set. LLMs can make mistakes, and embedding-based clustering can put passages in the wrong group. That's why you should test the groups and tune similarity thresholds on real documents. To calibrate the minimum cosine score (`min_score`), use questions with known supporting chunks and compare evidence recall, answer quality and query latency against direct chunk retrieval.

## Development

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)
