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
| `themes.json` | 30 general questions ("What does the article say about Italy's economy?"), 8 on a whole section of the article and 22 on a theme of 2 to 4 passages, each with the passages whose main subject is that theme |
| `themes-queries.json` | their vectors, made the same way |

The claim vectors were embedded from each claim's text alone, with no prefix, as `embed-claims` does. Measure the
index without any server:

```sh
semantic-chapters evaluate bench/italy/topics.json bench/italy/questions.json \
  --query-embeddings bench/italy/queries.json --passages bench/italy/build.json
```

| Method | First result right | In the first three | MRR | Passages the first result gives to read |
|---|---|---|---|---|
| Topics, ranked by their closest section | 88 of 100 | 99 | 0.94 | 10.5 |
| Topics, ranked by their closest claim | 97 of 100 | 100 | 0.99 | 10.7 |
| Topics, ranked by the mean of the two, as `search` ranks them | 98 of 100 | 100 | 0.99 | 10.7 |
| Claims, then the passages they cite | 92 of 100 | 97 | 0.95 | 1 |
| Passages, searched directly | 95 of 100 | 100 | 0.97 | 1 |

Ranking topics by their best claim (`topics_by_claim`) puts the answer in the first topic 97 times instead of 88: 10
questions gain and 1 loses (exact sign test, p = 0.012); on the first 26 questions alone it was 24 against 20, p =
0.22. The mean of the two scores (`topics_by_both`) gains the same 10 and loses none, p = 0.002. A direct search of
the passages and the claims are not separated: 95 against 92, 7 questions against 4, p = 0.55.

The general questions are measured with `themes.json` and `themes-queries.json` in place of the questions and their
vectors. A theme spans several topics, so the measure is `holds_most`: how often the first topic holds as many of the
theme's passages as any topic.

| Method | First topic holds most of the theme |
|---|---|
| Topics, ranked by their closest section | 26 of 30 |
| Topics, ranked by their closest claim | 20 of 30 |
| Topics, ranked by the mean of the two, as `search` ranks them | 25 of 30 |

Here the closest claim is worse than the section: 6 general questions lose and none gain (p = 0.031), since a theme is
answered by a whole section rather than by one claim. The mean loses one question against the sections, which is why
`search` uses it: it finds facts as the claims do and themes almost as the sections do.

What this bench cannot tell: it is one document, in English, with questions written for the bench. Its 30 general
questions are few, and which passages a theme holds is a judgment. The 74 later factual questions and the general ones
were written by a language model reading the passages, the factual ones one passage at a time, which favors a direct
search of the passages: it answers 72 of them first.
