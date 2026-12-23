# Semantic Chapters

![semantic-chapters on Wikipedia's article on Italy, 74 passages: the build of the real example below resumes from its checkpoint with eight topics and no unverified section; jq lists topics 4 and 8 with their sections and chunk IDs, then a claim with its verbatim quote of chunk p056; a search for who designed the dome of Florence Cathedral ranks topic 4 first and returns its chunk IDs](https://raw.githubusercontent.com/Gramscii-Git/semantic-chapters/main/docs/demo.gif)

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

The grouping command uses prepared embeddings and runs locally. It evaluates feasible topic counts up to `max_topics` using cosine silhouette. The single-topic and all-singleton partitions have a neutral score of zero. On equal scores it prefers the partition whose passages lie closer to the other members of their group, then the smaller count, so passages with nothing in common stay apart. The optional `min_size` and `max_size` constrain sizes and report each changed chunk assignment. The score describes the partition before rebalancing. Grouping uses quadratic memory in the number of passages. `group` also reads a build input, with the limits of its `settings`: look at the groups before paying for the build.

Each chunk is summarized in exactly one topic. A topic's `shared_chunk_ids` lists the chunks of other topics that lie, on average, at least as close to it as to the other members of their own topic: a passage between two themes, or one moved by the size limits, is found from both.

Topics are cut from a Ward hierarchy over the unit vectors, at the number of topics, up to `max_topics`, with the best cosine silhouette. Ward joins the two groups whose union stays most compact, so one outlying passage, such as a page of affiliations, does not hold a cut of its own while the rest stays one topic. When a document's themes lie close together the silhouette stays low and its best count can move with `max_topics`: on Wikipedia's article on Italy, cut into 74 passages, it chose 8 topics under `max_topics` 8 and 2 under `max_topics` 6. The build command reports the partition's `silhouette` and `topics_at_limit`, true when the count equals `max_topics`: a low silhouette at the limit means the limit chose the count, not the document. A passage far from all the others can still stand alone when the themes are weak: remove front and back matter, such as affiliations and references, before grouping. Check the groups of your own documents, and set `min_size` and `max_size` when sizes matter.

## Build and search from the terminal

Prepare a JSON file with the document metadata, settings, chunk IDs, passage text, and embeddings. Use [the sample build input](https://raw.githubusercontent.com/Gramscii-Git/semantic-chapters/main/examples/build.json) for the shape. Configure the generation, verification, and embedding endpoints with [the sample runtime file](https://raw.githubusercontent.com/Gramscii-Git/semantic-chapters/main/examples/runtime.json). The CLI uses OpenAI-compatible chat completions with JSON schema and embeddings, and counts tokens with the server's own tokenizer. Set the model names and endpoints for your deployment. If an endpoint requires authentication, set `token_env` to the name of the environment variable containing its bearer credential. To compute the passages' embeddings with the configured embedding endpoint, start from [the sample input without vectors](https://raw.githubusercontent.com/Gramscii-Git/semantic-chapters/main/examples/text.json) and run `semantic-chapters embed text.json --runtime runtime.json --output build.json`: each passage gets its vector, the object's other fields stay, and a passage longer than the embedding model reads is named, never cut, since its text is what quotes are checked against. An embedder that stops halfway means running `embed` again.

Each endpoint names its server's `api`: `vllm` (the default) or `llama.cpp`. A vLLM endpoint's `tokenize_url` is its `/tokenize` route. A llama.cpp endpoint's `tokenize_url` is the `/tokenize` of the same `llama-server`; the CLI renders the chat template with that server's `/apply-template` and reads its context from `/props`. Serve a llama.cpp embedding model with `--embeddings` and a physical batch (`-ub`) as large as its context, or a long input is refused.

An embedding model whose card asks for a prefix before each kind of input, as E5 and EmbeddingGemma do, takes them in the embeddings endpoint: `document_prefix` goes before passages embedded with `embed`, before a section's text and before each claim; `query_prefix` before keywords and search queries. A token count reads a text with the longer of the two. The index records the prefixes, and `search`, `claims`, `evaluate` and `embed-claims` refuse a runtime that writes texts another way. Passages embedded outside `embed` must carry the same document prefix: the index cannot tell.

```json
{
  "model": "qwen3-4b", "api": "llama.cpp",
  "url": "http://127.0.0.1:8080/v1/chat/completions", "tokenize_url": "http://127.0.0.1:8080/tokenize",
  "sampling": {"temperature": 0},
  "chat_template_kwargs": {"enable_thinking": false},
  "timeout": 600, "retries": 3
}
```

`sampling` holds the generation parameters sent with each chat request, such as `temperature`, `top_p` or `seed`; without it the server's defaults apply. `request_options` holds a provider's own fields, sent as given with each request to `url`: a hosted provider that may answer with another model when the asked one is busy needs its switch here, such as Regolo's `{"disable_fallbacks": true}`. `chat_template_kwargs` is sent with each chat request and with its token count. Each attempt waits at most `timeout` seconds for an answer. A refused connection, a timeout or a busy status (408, 425, 429, 502, 503, 504), or llama.cpp's HTTP 500 "Compute error", is tried again `retries` times, after 1, 2, 4 seconds and so on; any other error stops the build, which the checkpoint resumes.

Save the downloaded samples as `build.json` and `runtime.json` in your working directory, then run:

```sh
semantic-chapters build build.json --runtime runtime.json \
  --checkpoint report.sqlite --output report-topics.json
semantic-chapters search report-topics.json "Did the sample complete the test?" \
  --runtime runtime.json --limit 3 --min-score 0.4
semantic-chapters claims report-topics.json "Did the sample complete the test?" \
  --runtime runtime.json --limit 5 --min-score 0.4
```

Use the same embedding space for input passages and search queries. `search` ranks topics by their closest section vector, which holds the section title, its verified claims, and its keyword text, and, when the index holds claim vectors, by the mean of that score and the score of their closest claim; `--rank sections` or `--rank claims` asks for one of the two alone. It prints one line for each topic: its score, number, title and chunk IDs, and the claims of that topic closest to the question (`--claims`, 3 by default), each with its score, section and evidence. `--full` adds the topic's sections and summary. `claims` returns the closest claims of the whole index, one line each, with the topic and section they come from. Each claim has its own vector (`"claim_embeddings": true`, the default), stored as base64 of float32: the real example's index below weighs 1.80 MB with them and 0.37 MB without, about 19 MB for 1,000 passages at 768 dimensions. With `"claim_embeddings": false` the index holds none, and `semantic-chapters embed-claims INDEX --runtime runtime.json --embedding-context-window N --output OUT` adds them later, calling only the embedding model; an index built before 0.6.0 gains them the same way. A keyword retains only its text and nearest source chunk IDs. Its temporary vector is used during indexing to locate those chunks. A summary longer than the embedding model reads is embedded in pieces of whole lines, and its vector is their mean weighted by length. Repeated keywords, and those beyond `keyword_limit`, are dropped without another request.

The pipeline counts input tokens and reserves completion tokens before every generation request. Set the shared context window no higher than the smaller chat model context. Verification batching reserves room for both the candidate and the verdict. A large topic is summarized in multiple source batches. Each batch is the longest run of chunks that fits, found by doubling and then halving its length, so a batch of n chunks takes about 2 log2(n) token counts. A chunk that cannot fit on its own produces an explicit error and should be split before indexing.

The model cites sentences and does not copy them. The build numbers the sentences of a section's passages, the model writes each claim with the numbers of the sentences that establish it, and the build copies those sentences from the passage as the claim's evidence, those that follow one another as one quote. A quote is therefore verbatim by construction, broken lines of a PDF included, and a claim that cites no sentence of its section is not accepted. A sentence shorter than `min_quote_length` characters (16 by default) is joined to the next, and one longer than 400 is cut where it pauses.

A separate verification call reads the title and the claims, each with the numbers of its sentences, beside the same numbered passages, and answers for every claim whether those sentences establish it. The claims it accepts are kept. Each one it rejects is asked about again alone, with the passages it cites and a shorter question, since a small model that judges many claims at once rejects true ones; it is kept when it is accepted there. Only those rejected both times are written again, one request for each with the passages it cites, up to `max_attempts` attempts in all; the claims it still rejects are left out, and the section counts them in `dropped_claims`, as the build command does for the whole index. The passages that no accepted claim cites are then summarized on their own, once, and the claims accepted there join the others; a passage that still has none stays in the section, where claim search never finds it, and is named by the section's `uncited_chunk_ids`. When the verifier rejects the title, a new one is written from the verified claims and verified; when it accepts none of the new ones, the shortest verified claim is the title.

Verification is model-assisted, and its accuracy depends on the models and documents. Two measures on a small model, Qwen3.5 9B (Q4_K_M, llama.cpp, temperature 0), with passages of the article below; [`bench/compare`](https://github.com/Gramscii-Git/semantic-chapters/tree/main/bench/compare) repeats them:

- Of 77 claims, 27 were altered (a number, a name, a negation, a qualification). The verifier rejected 26 of the 27 and 1 of the 50 true ones; asked as 0.6.1 asks, it rejected 20 and 21. Each of the 27, given back to be written again, came back with what the passage says, and was accepted.
- Four groups of three passages, with at most 2,048 tokens for an answer: 0.7.0 verified all four sections at the first attempt, with 109 claims and 5,599 tokens written; 0.6.1 verified one, with 13 claims and 19,470 tokens, since 7 of its 11 summaries, which copy their quotes, reached the limit.

They say how reliably an index is built, not how well it is searched. Choose the generation model on your own documents.

A section none of whose claims the verifier accepts in `max_attempts` attempts stops the build (`"unverified": "stop"`, the default). With `"unverified": "mark"` in the settings the build goes on: that section keeps its chunk IDs, holds no summary or keywords, states why in `unverified`, and is found by the mean of its chunks' embeddings. A topic takes the title of its verified section whose passages point, on average, closest to the topic's own (by cosine, so a section of one passage has no head start); a topic none of whose sections could be verified has no title. The build command reports the number of `unverified_sections`, `claims`, `dropped_claims` and `uncited_passages`, which include every passage of an unverified section.

Each successful verified summary, keyword extraction, section, and topic is persisted in the checkpoint database. To continue a build, run it again with the same input, model identifiers and checkpoint. Between runs you may change how hard the build tries and how it packs: `max_attempts`, `unverified`, `context_window`, `max_output_tokens` and `embedding_context_window`, and `max_topics`, `min_size` and `max_size` as long as the passages group as before. A finished topic stays as it was built, vectors included; in an unfinished topic a section that holds the same passages at the same place is kept and the others are written again. The passages, the document's fields, the models, the prompts, `keyword_limit`, `chunks_per_keyword`, `min_quote_length` and `claim_embeddings` are what a saved stage depends on: the build refuses a checkpoint in which one of them differs and names it, and refuses a checkpoint written by another version of the package. Model responses that violate the schema get up to the configured `max_attempts`. An answer cut off at the output limit, or one that is not complete JSON, is asked again with fewer and shorter items. A provider that checks answers against the schema itself, such as Regolo, refuses a cut-off answer with an error instead: the build stops with the provider's reason, the checkpoint keeps what was verified, and a run with a larger `max_output_tokens` continues from it. A fenced JSON response is accepted when its contents match the schema. Exhausted retries report the failed step. The final index is written atomically after all topics complete.

## A real example

Wikipedia's article [Italy](https://en.wikipedia.org/w/index.php?title=Italy&oldid=1390298233) (revision of 8 December 2026, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)), its body without notes and references, is cut into 74 passages that never cross a top-level heading. With plain EmbeddingGemma vectors from llama-server (mean pooling, no task prompt), and Qwen4-35B-A3B (UD-Q4_K_XL, with a multilingual adapter) writing and verifying the summaries through llama.cpp on a Mac, the index holds eight topics, all 16 sections verified. It was built with 0.6.1, which had the model copy its quotes: a build with 0.7.0 quotes whole sentences. We asked for at most 8 (`max_topics` 8): the silhouette is 0.093 and the count is at the limit, so the limit chose it; under `max_topics` 6 the same passages give two topics.

| Topic | Title | Passages | Sections |
|---|---|---|---|
| 1 | Geography, Climate, and Biodiversity of Italy | 7 | 2 |
| 2 | Italy: Politics, Economy, Society, and International Relations | 17 | 3 |
| 3 | History and Etymology of Italy: From Ancient Peoples to the Roman Empire | 5 | 1 |
| 4 | Italian Architecture, Visual Arts, Literature, and Philosophy: A Historical Overview | 12 | 3 |
| 5 | History of Italy: From Foreign Domination to Unification, World War I, and Fascism | 8 | 2 |
| 6 | Italian Law, Military, and International Operations | 4 | 1 |
| 7 | Italy: Administrative Divisions, Demographics, Languages, and Religion | 10 | 2 |
| 8 | Italian Culture: Theatre, Music, Fashion, Cinema, and Cuisine | 11 | 2 |

The article's own headings are History, Geography, Politics, Economy, Demographics and Culture. The topics follow them without being told them, and split the longest: history before and after the eighteenth century, culture as arts and thought apart from stage, food and sport. They also cross them where the text does: topic 2 joins politics and economy, and topic 4 opens with the four passages of the History heading from Charlemagne to the Renaissance city-states. The sections of topics 4 and 8, with their chunks and keywords; a section holds its topic's chunks in document order, not always a continuous run:

| Chunks | Section title | Keywords |
|---|---|---|
| p007 to p010, p055 | Italy's Architectural Heritage: From Ancient Rome to the Renaissance | Italian architecture; Renaissance architecture; Romanesque architecture; Palladianism; basilica |
| p056 to p061 | Italian Architecture, Visual Arts, Literature, and Philosophy: A Historical Overview | Filippo Brunelleschi dome Cathedral of Florence; St. Peter's Basilica Bramante design; Italian Renaissance painting golden age; Dante Alighieri modern Italian language; Thomas Aquinas Aristotelian philosophy Christianity |
| p062 | Italian Philosophy and Theatre: Historical Movements, Key Figures, and Developments | Italian philosophy; Italian theatre history; Antonio Gramsci cultural hegemony; Maria Montessori philosophy of education; Italian analytic philosophy |
| p063 to p068 | Italian Culture: Theatre, Music, Fashion, Cinema, and Cuisine | commedia dell'arte; Italian opera history; Cinecittà studio; Italian neorealism cinema; Italian cuisine influences |
| p069 to p073 | Italian Culture: Cuisine, Sports, Holidays, and Festivals | Italian cuisine; Giro d'Italia cycling race; Scuderia Ferrari Formula One; Venice Film Festival; Italy Summer Olympics medals |

A section's summary is its title and a list of claims, 348 in this index, each resting on a verbatim quote of the chunk it names. Two claims of topic 1, quoting the article:

```json
{"text": "Italy is the tenth-largest country in Europe by area, covering 301,340 km2 (116,350 sq mi).",
 "evidence": [{"chunk_id": "p000", "quote": "It is the tenth-largest country in Europe by area, covering 301,340 km2 (116,350 sq mi)"}]}
{"text": "Italy shares land borders with France to the west, Switzerland and Austria to the north, Slovenia to the east, and the enclaves of Vatican City and San Marino.",
 "evidence": [{"chunk_id": "p000", "quote": "Italy shares land borders with France to the west; Switzerland and Austria to the north; Slovenia to the east; and the two enclaves of Vatican City and San Marino."}]}
```

The claims are the index's material, not prose: an application writes its answer from the claims a search returns, with their chunk IDs as sources. For "Who designed the dome of Florence Cathedral?", `claims` returns first, at 0.83, the claim on Filippo Brunelleschi's dome for the Cathedral of Florence, with its quote of chunk p056. The same model on a 38-page meta-analysis verified 18 of its 25 sections on the first run: a section it could not quote verbatim in three attempts keeps its chunk IDs and holds no summary, as described above.

### How well it finds answers

The index, its input, 100 factual questions and 30 general ones with the passages that answer them, and the questions' vectors are in [bench/italy](https://github.com/Gramscii-Git/semantic-chapters/tree/main/bench/italy), under the article's license. `evaluate` measures any index this way, from vectors in a file and without a server:

```sh
semantic-chapters evaluate bench/italy/topics.json bench/italy/questions.json \
  --query-embeddings bench/italy/queries.json --passages bench/italy/build.json
```

| Method | Factual questions: first result right | General questions: first topic holds most of the theme |
|---|---|---|
| Topics, ranked by their closest section (`--rank sections`) | 87 of 100 | 26 of 30 |
| Topics, ranked by their closest claim (`--rank claims`) | 95 of 100 | 22 of 30 |
| Topics, ranked by the mean of the two, as `search` ranks them | 94 of 100 | 25 of 30 |
| Claims, then the passages they cite | 89 of 100 | |
| Passages, searched directly | 95 of 100 | |

A factual question ("Which is the poorest region of Italy by GDP per capita?") is answered by one claim, which a section's vector, holding all its claims, dilutes; a general question ("What does the article say about Italy's economy?") is answered by a whole section. The mean of the two scores keeps both: against ranking by sections it gains 7 factual questions and loses none (exact sign test, p = 0.016), and on the general questions the two are even (2 against 3). The mean was chosen on an earlier build of the same article, where it found 98 factual questions and 25 general ones; this build confirms it. A direct search of the passages finds the facts at least as well as the topics, and better than the claims (9 against 3, p = 0.15); the topics narrow the document to a theme rather than to an answer. It is one document, and its general questions are few. With `--runtime` instead of `--query-embeddings`, `evaluate` embeds the questions itself.

## Python API

```python
from pathlib import Path

from semantic_chapters import TopicIndex, build_index
from semantic_chapters.endpoints import RuntimeSettings, http_runtime

settings_file = RuntimeSettings.model_validate_json(Path("runtime.json").read_bytes())
runtime = http_runtime(settings_file, context_window=settings.context_window,
                       embedding_context_window=settings.embedding_context_window)
index = build_index(
    passages, document=document, settings=settings, runtime=runtime,
    checkpoint=Path("report.sqlite"),
)
Path("report-topics.json").write_text(index.model_dump_json(), encoding="utf-8")

index = TopicIndex.model_validate_json(Path("report-topics.json").read_bytes())
query_vector = (runtime.embed_queries or runtime.embed)(["Did the sample complete the test?"])[0]
for match in index.search_claims(
    query_vector, embedding_model=runtime.embedding_model, limit=5, min_score=0.4,
):
    print(match.score, match.claim.text, [evidence.chunk_id for evidence in match.claim.evidence])
```

`search_summaries` ranks topics the same way as the `search` command, and `evaluate` takes the questions and their vectors.

The `Runtime` contract accepts generation, embedding and token counting functions. Generation receives the JSON schema and output token allowance in `GenerationRequest`; the tasks `verification` and `recheck` are for the verification model, which `model` names. Input token counting includes the request's model-specific chat template and schema handling. Fetch and cite original passages using the returned chunk IDs.

## Indexing cost

Clustering uses cosine similarity over the embeddings already computed for the chunks. The language model runs on the resulting topic sections. Each section typically takes three generative requests. One produces the title and claims, one verifies them against the sentences they cite, and one extracts keywords. Long topics can span several sections, and verification batches, retries, rejected claims (a short request for each, and for those rejected again a new claim and a verification), passages no claim cites (a summary and its verification) or a rejected title can add requests. Embedding and token counting have their own cost. For example, 1,000 chunks grouped into 20 single-section topics would take 60 generative requests if every stage fits and succeeds on the first attempt.

The standard Microsoft GraphRAG indexing pipeline uses an LLM to extract entities and relationships from each text unit, then summarizes graph descriptions and communities. FastGraphRAG uses linguistic methods for extraction and still generates community reports. Semantic Chapters produces a topic index for passage retrieval. Grouping and summaries can miss relevant details, so the index keeps the original chunk IDs and cited excerpts. Measure input and output tokens as well as request counts to compare the cost of indexing the same corpus. [Microsoft GraphRAG indexing methods](https://microsoft.github.io/graphrag/index/methods/)

## Integrate with hybrid retrieval

The built-in search ranks enriched summary embeddings by cosine similarity and returns topics with their original chunk IDs. A chat application can show the topic titles as selectable search scopes. Selecting a topic supplies its chunk IDs as an allowlist for the application's passage search, within the user's existing access permissions.

A host application can also index topic summaries as the first stage of a hybrid search. Apply metadata and access filters, search by meaning and with BM25, fuse the scores, and rerank the summary candidates. A second query variant and a starting fusion weight of 70% vector and 30% BM25 are configurable choices for that host. Expand the selected summaries to their chunk IDs, then retrieve and rank the original passages for the answer and citations.

A compact summary index can narrow the candidate set. LLMs can make mistakes, and embedding-based clustering can put passages in the wrong group. That's why you should test the groups and tune similarity thresholds on real documents. To calibrate the minimum cosine score (`min_score`), use questions with known supporting chunks and compare evidence recall, answer quality and query latency against direct chunk retrieval: `evaluate` takes such questions, compares with the passages when given the build input, and reports how many first topics each `min_score` from 0.3 to 0.7 keeps and how many of them hold the answer.

## Development

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

`tests/test_live.py` checks the token counts against real servers and is skipped unless `SEMANTIC_CHAPTERS_LIVE_RUNTIME` names a runtime file, as the CLI reads it: each count must equal the tokens the server says it read.

## License

[MIT](LICENSE)
