# Bench: Wikipedia, Italy

Every file in this folder derives from the text of Wikipedia's article
[Italy](https://en.wikipedia.org/w/index.php?title=Italy&oldid=1390298233), revision of 8 December 2026, by
Wikipedia's contributors, and is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), not
under the MIT license of the code. The folder is not part of the package on PyPI.

| File | What it holds |
|---|---|
| `build.json` | the build input: the article's body without notes and references, cut into 74 passages that never cross a top-level heading, each with its EmbeddingGemma vector (llama-server, mean pooling, no task prompt) |
| `topics.json` | the index built from it, as the README's real example describes: Qwen4-35B-A3B (UD-Q4_K_XL) writing and verifying through llama.cpp, eight topics, 16 sections, 345 claims, each claim with its vector |
| `questions.json` | 26 factual questions on details of the article, each with the passages that hold its answer: those whose text contains a string chosen for the question |
| `queries.json` | the questions' EmbeddingGemma vectors, from the same server and in the same way as the passages |

The claim vectors were embedded from each claim's text alone, with no prefix, as `embed-claims` does. Measure the
index without any server:

```sh
semantic-chapters evaluate bench/italy/topics.json bench/italy/questions.json \
  --query-embeddings bench/italy/queries.json --passages bench/italy/build.json
```

| Method | First result right | In the first three | MRR | Passages the first result gives to read |
|---|---|---|---|---|
| Topics, as `search` ranks them | 20 of 26 | 26 | 0.88 | 10.5 |
| Topics, ranked by their closest claim | 24 of 26 | 26 | 0.96 | 10.7 |
| Claims, then the passages they cite | 24 of 26 | 25 | 0.94 | 1 |
| Passages, searched directly | 23 of 26 | 26 | 0.94 | 1 |

Ranking topics by their best claim (`--rank claims`, `topics_by_claim` in the output) puts the answer in the first
topic 24 times instead of 20: 5 questions gain and 1 loses, which an exact sign test does not separate from chance (p
= 0.22), so `search` keeps ranking by sections.

What this bench cannot tell: it is one document, in English, with questions written for the bench, each
factual and answered in one place. It does not measure thematic questions ("what does the article say about the
economy?"), where an index of topics should help most. With 26 questions a difference of one or two answers is noise.
