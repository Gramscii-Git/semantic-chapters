# Semantic Chapters

Semantic Chapters groups document passages by embedding similarity, generates searchable chapter summaries, and keeps the original chunk IDs. Search the summaries first, then fetch the underlying chunks for the answer and citations.

## Install

```sh
python -m pip install .
```

The grouping CLI runs locally from prepared embeddings.

```sh
semantic-chapters examples/passages.json
```

```json
{"chapters": [["test-method", "test-results"], ["billing-period", "billing-total"]]}
```

## Build and search an index

The Python API takes the source passages with their embeddings, the document metadata recorded by the caller, and two model functions. Supply `generate(prompt)`, which returns a JSON response from your chosen language model, and `embed(texts)`, which returns one vector per text in order. Use the same embedding space for passages, summaries, keywords and query vectors.

```python
from pathlib import Path

from semantic_chapters import ChapterIndex, Document, IndexSettings, Passage, build_index

passages = [Passage(chunk_id=chunk_id, text=text, embedding=vector)
            for chunk_id, text, vector in extracted_passages]
index = build_index(
    passages,
    document=Document(
        document_id="report-42",
        source_language="Italian",
        output_language="English",
        document_category="test report",
    ),
    settings=IndexSettings(
        chapter_count=2, min_size=2, max_size=10, keyword_limit=5, chunks_per_keyword=3,
    ),
    embedding_model=embedding_model_id,
    generate=generate,
    embed=embed,
)
Path("chapters.json").write_text(index.model_dump_json(), encoding="utf-8")

index = ChapterIndex.model_validate_json(Path("chapters.json").read_text(encoding="utf-8"))
query_vector = embed(["What did the durability test find?"])[0]
for match in index.search_summaries(query_vector, embedding_model=embedding_model_id, limit=2):
    print(match.chapter.summary, match.chapter.chunk_ids)
    for keyword in match.chapter.keywords:
        print(keyword.text, keyword.chunk_ids)
```

Each chapter record contains a title, a summary, the summary embedding and all member chunk IDs. The model extracts keywords from the title and summary. Each keyword has its own embedding and links to the closest passages in the same chapter. Summary search ranks only summary embeddings. Use the returned chunk IDs to retrieve original passages from your document store.

Grouping uses average-linkage hierarchical clustering with cosine distance. Passages can belong to the same topic even when they occur on different pages. The balancing pass enforces the requested feasible chapter count and size bounds while retaining all input IDs. Groups and their members follow original passage order. Grouping uses quadratic space in the number of passages, so process one document at a time for per-document chapters.

The package ships separate Markdown prompts for summarization and keyword extraction. The caller supplies language, document category and the model functions. Invalid inputs or invalid model outputs raise errors without returning an incomplete index.

## Development

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```
