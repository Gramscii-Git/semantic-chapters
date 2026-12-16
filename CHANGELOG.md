# Changelog

## 0.5.2

A build started with 0.5.1 is finished with 0.5.1: 0.5.2 refuses its checkpoint as written by another version.

- A stopped build resumes after `max_attempts`, `unverified`, `context_window`, `max_output_tokens`,
  `embedding_context_window` or `max_topics` change. A finished topic stays as it was built; in an unfinished topic
  the sections that hold the same passages are kept. A checkpoint of another build names what differs, and the
  package version no longer invalidates a checkpoint.
- A summary longer than the embedding model reads is embedded in pieces of whole lines, also when the limit is the
  embedding server's, instead of stopping the build after its summary was paid for.
- Repeated keywords, and those beyond `keyword_limit`, are dropped without another request.
- The feedback for a rejected summary names the title and the claims by number and the start of their text, numbered
  across verification batches.
- An HTTP 500 from a model server is tried again like a busy status.
- The command line names the cause of an error in its input, output directory or checkpoint, calls itself
  `semantic-chapters`, and `group` reads a build input.
- The tests and ruff run on every pull request, on Python 3.11 to 3.14 and on the lowest dependency versions.
