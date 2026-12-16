# Bench: Wikipedia, Italy

Every file in this folder derives from the text of Wikipedia's article
[Italy](https://en.wikipedia.org/w/index.php?title=Italy&oldid=1390298233), revision of 8 December 2026, by
Wikipedia's contributors, and is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), not
under the MIT license of the code. The folder is not part of the package on PyPI.

| File | What it holds |
|---|---|
| `build.json` | the build input: the article's body without notes and references, cut into 74 passages that never cross a top-level heading, each with its EmbeddingGemma vector (llama-server, mean pooling, no task prompt) |
| `topics.json` | the index built from it, as the README's real example describes: Qwen4-35B-A3B (UD-Q4_K_XL) writing and verifying through llama.cpp, eight topics, 16 sections, 345 claims, each claim with its vector |
| `questions.json` | 100 factual questions on details of the article, each with the passages that hold its answer: those whose text contains a string chosen for the question. The first 26 were written for the 0.6.0 bench; the other 74 were written by a language model reading each passage, so that every passage answers at least one question, and each answer was checked as a verbatim string of the passages listed |
| `queries.json` | the questions' EmbeddingGemma vectors, from the same server and in the same way as the passages |

The claim vectors were embedded from each claim's text alone, with no prefix, as `embed-claims` does. Measure the
index without any server:

```sh
semantic-chapters evaluate bench/italy/topics.json bench/italy/questions.json \
  --query-embeddings bench/italy/queries.json --passages bench/italy/build.json
```

| Method | First result right | In the first three | MRR | Passages the first result gives to read |
|---|---|---|---|---|
| Topics, ranked by their closest section | 88 of 100 | 99 | 0.94 | 10.5 |
| Topics, ranked by their closest claim, as `search` ranks them | 97 of 100 | 100 | 0.99 | 10.7 |
| Claims, then the passages they cite | 92 of 100 | 97 | 0.95 | 1 |
| Passages, searched directly | 95 of 100 | 100 | 0.97 | 1 |

Ranking topics by their best claim (`topics_by_claim` in the output, and how `search` ranks them) puts the answer in
the first topic 97 times instead of 88: 10 questions gain and 1 loses, which an exact sign test separates from chance
(p = 0.012). On the first 26 questions alone the gain was 24 against 20, p = 0.22. A direct search of the passages and
the claims are not separated: 95 against 92, 7 questions against 4, p = 0.55.

What this bench cannot tell: it is one document, in English, with questions written for the bench, each factual and
answered in one place. It does not measure thematic questions ("what does the article say about the economy?"), where
an index of topics should help most. The 74 later questions were written by reading one passage at a time, which
favors a direct search of the passages: it answers 72 of them first.
