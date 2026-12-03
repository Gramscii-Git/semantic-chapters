# Semantic Chapters

Semantic Chapters groups document passages into topics using embeddings you already have. The output maps each group to the original passage IDs, so the caller can link back to its source pages, generate headings or restrict search to a selected group.

## Run the example

```sh
python -m pip install .
semantic-chapters examples/passages.json
```

```json
{"chapters": [["test-method", "test-results"], ["billing-period", "billing-total"]]}
```

Applications can also call `semantic_chapters.group_passages` with the ordered IDs, corresponding embeddings, chapter count and minimum and maximum group sizes.

## How grouping works

1. Average-linkage hierarchical clustering groups the vectors by cosine distance. Passages can belong to the same topic even when they occur on different pages.
2. If a group exceeds the explicit size limits, the algorithm moves passages using their average distance to their current and candidate groups. The result satisfies the requested count and bounds and contains every passage exactly once.
3. Groups are listed in order of their earliest passage, and each group preserves its members' input order.

Use vectors from the same embedding model. Counts and limits must be feasible for the supplied number of passages. Invalid inputs return an error. Grouping runs locally and uses quadratic space in the number of passages. Process one document at a time for per-document chapters.

The package accepts prepared embeddings and returns membership. Document reading, embedding generation and chapter titles belong to the calling application.

## Development

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```
