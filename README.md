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

The grouping command uses prepared embeddings and runs locally. It evaluates feasible topic counts up to `max_topics` using cosine silhouette. The single-topic and all-singleton partitions have a neutral score of zero. On equal scores it prefers the partition whose passages lie closer to the other members of their group, then the smaller count, so passages with nothing in common stay apart. The optional `min_size` and `max_size` constrain sizes and report each changed chunk assignment. The score describes the partition before rebalancing. Grouping uses quadratic memory in the number of passages.

Each chunk is summarized in exactly one topic. A topic's `shared_chunk_ids` lists the chunks of other topics that lie, on average, at least as close to it as to the other members of their own topic: a passage between two themes, or one moved by the size limits, is found from both.

Average-linkage silhouette reacts strongly to outliers. On a 38-page scientific article cut into 74 passages, the best partition set the authors' affiliations apart and kept the other 73 passages as one topic, with plain and with fully projected EmbeddingGemma vectors alike. Remove front and back matter before grouping, or set `min_size` and `max_size`, and check the groups of your own documents.

## Build and search from the terminal

Prepare a JSON file with the document metadata, settings, chunk IDs, passage text, and embeddings. Use [the sample build input](https://raw.githubusercontent.com/Gramscii-Git/semantic-chapters/main/examples/build.json) for the shape. Configure the generation, verification, and embedding endpoints with [the sample runtime file](https://raw.githubusercontent.com/Gramscii-Git/semantic-chapters/main/examples/runtime.json). The CLI uses OpenAI-compatible chat completions with JSON schema and embeddings, and counts tokens with the server's own tokenizer. Set the model names and endpoints for your deployment. If an endpoint requires authentication, set `token_env` to the name of the environment variable containing its bearer credential.

Each endpoint names its server's `api`: `vllm` (the default) or `llama.cpp`. A vLLM endpoint's `tokenize_url` is its `/tokenize` route. A llama.cpp endpoint's `tokenize_url` is the `/tokenize` of the same `llama-server`; the CLI renders the chat template with that server's `/apply-template` and reads its context from `/props`. Serve a llama.cpp embedding model with `--embeddings` and a physical batch (`-ub`) as large as its context, or a long input is refused.

```json
{
  "model": "qwen3-4b", "api": "llama.cpp",
  "url": "http://127.0.0.1:8080/v1/chat/completions", "tokenize_url": "http://127.0.0.1:8080/tokenize",
  "sampling": {"temperature": 0},
  "chat_template_kwargs": {"enable_thinking": false},
  "timeout": 600, "retries": 3
}
```

`sampling` holds the generation parameters sent with each chat request, such as `temperature`, `top_p` or `seed`; without it the server's defaults apply. `request_options` holds a provider's own fields, sent as given with each request to `url`: a hosted provider that may answer with another model when the asked one is busy needs its switch here, such as Regolo's `{"disable_fallbacks": true}`. `chat_template_kwargs` is sent with each chat request and with its token count. Each attempt waits at most `timeout` seconds for an answer. A refused connection, a timeout or a busy status (408, 425, 429, 502, 503, 504) is tried again `retries` times, after 1, 2, 4 seconds and so on; any other error stops the build, which the checkpoint resumes.

Save the downloaded samples as `build.json` and `runtime.json` in your working directory, then run:

```sh
semantic-chapters build build.json --runtime runtime.json \
  --checkpoint report.sqlite --output report-topics.json
semantic-chapters search report-topics.json "Did the sample complete the test?" \
  --runtime runtime.json --limit 3 --min-score 0.4
```

Use the same embedding space for input passages and search queries. Search ranks vectors that contain the section title, its verified claims, and its keyword text. A keyword retains only its text and nearest source chunk IDs. Its temporary vector is used during indexing to locate those chunks.

The pipeline counts input tokens and reserves completion tokens before every generation request. Set the shared context window no higher than the smaller chat model context. Verification batching reserves room for both the candidate and the verdict. A large topic is summarized in multiple source batches. Each batch is the longest run of chunks that fits, found by doubling and then halving its length, so a batch of n chunks takes about 2 log2(n) token counts. A chunk that cannot fit on its own produces an explicit error and should be split before indexing.

The build checks that each cited quote occurs verbatim in its source chunk and sends the title and claims to a separate verification call. Quote and chunk are compared after Unicode compatibility normalization, with every quotation mark in one form, without hyphens, dashes and soft hyphens unless a digit follows (a minus sign stays, joined to its digit, and so does the dash of a range, as one form), without invisible formatting characters, without the line break that follows a hyphen, and with each other run of whitespace read as one space: a quote of PDF text whose line break came back as a space, or whose hyphenated word came back whole, still matches. A quote needs at least `min_quote_length` characters (16 by default), unless it is its whole chunk. The feedback for a rejected summary names every claim whose quote failed. The verifier checks whether the evidence supports the claims in context. Verification is model-assisted and its accuracy depends on the models and documents. On the 38-page article above, Qwen3-4B summarizing sections of 8 to 15 passages matched 61 of 98 quotes; every answer held some invented quotes, so no section passed whole. Qwen3.8-27B, with `max_output_tokens` 4096 in a 10240-token context, verified 23 of 25 sections and 178 claims, and a second run on the same checkpoint verified one more. Choose the generation model on your own documents.

A section whose summary fails its checks `max_attempts` times stops the build (`"unverified": "stop"`, the default). With `"unverified": "mark"` in the settings the build goes on: that section keeps its chunk IDs, holds no summary or keywords, states why in `unverified`, and is found by the mean of its chunks' embeddings. A topic takes the title of its verified section whose passages point, on average, closest to the topic's own (by cosine, so a section of one passage has no head start); a topic none of whose sections could be verified has no title. The build command reports the number of `unverified_sections`.

Each successful verified summary, keyword extraction, section, and topic is persisted in the checkpoint database. Rerun with the same input, settings, model identifiers and checkpoint to continue. The build rejects a checkpoint for a different configuration. Model responses that violate the schema or grounding checks get up to the configured `max_attempts`. An answer cut off at the output limit, or one that is not complete JSON, is asked again with fewer and shorter items. A provider that checks answers against the schema itself, such as Regolo, refuses a cut-off answer with an error instead: the build stops with the provider's reason, the checkpoint keeps what was verified, and `max_output_tokens` needs more room. A fenced JSON response is accepted when its contents match the schema. Exhausted retries report the failed step. The final index is written atomically after all topics complete.

## A real example

[Emotional Artificial Intelligence in Education: A Systematic Review and Meta-Analysis](https://doi.org/10.1007/s10648-025-10086-4) (Zhang, Liu, Jiang, Chen, Wang and Paas, Educational Psychology Review 37:106, 2025, CC BY 4.0) is 38 pages, cut into 74 passages. With EmbeddingGemma for the embeddings and Qwen3.8-27B writing and verifying the summaries, the index holds two topics:

| Topic | Title | Passages | Sections |
|---|---|---|---|
| 1 | Meta-Analysis of AI-Integrated Cognitive and Emotional Support in Education | 73 | 24, 23 verified |
| 2 | Institutional Affiliations of Authors in a Scientific Meta-Analysis | 1 | 1, verified |

The first sections of topic 1, with their chunks and keywords:

| Chunks | Section title | Keywords |
|---|---|---|
| p000 to p002 | Meta-analysis of Emotional AI Interventions on Cognitive and Affective Outcomes in Education | emotional AI interventions; knowledge acquisition effect size; Egger's test asymmetry |
| p003 to p007 | Classification and Outcomes of AI-Based Learning Support in Education | AI-based learning support; adaptive learning system; intelligent personal assistants |
| p008 to p011 | Methodological Scope and Research Objectives of a Meta-Analysis on Emotional AI in Education | meta-analysis effect size; integrated support vs emotional-only support |

A section's summary is its title and a list of claims, 187 in this index, each resting on a verbatim quote of the chunk it names. Two claims of the first section:

```json
{"text": "Integrated cognitive and emotional support produced a large effect on knowledge acquisition (g = 0.88, 95% CI [0.36, 1.40]).",
 "evidence": [{"chunk_id": "p000", "quote": "Integrated cognitive and emotional support showed a large effect on knowledge acquisition (g = 0.88, 95%\nCI [0.36, 1.40])"}]}
{"text": "Evidence for emotional-only support is limited to two studies.",
 "evidence": [{"chunk_id": "p001", "quote": "Evidence for emotional-only support is limited (two studies)."}]}
```

Topic 1 is one topic for almost the whole article: the grouping set apart only the affiliations, as described above. The claims are the index's material, not prose: an application writes its answer from the claims a search returns, with their chunk IDs as sources.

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

`tests/test_live.py` checks the token counts against real servers and is skipped unless `SEMANTIC_CHAPTERS_LIVE_RUNTIME` names a runtime file, as the CLI reads it: each count must equal the tokens the server says it read.

## License

[MIT](LICENSE)
