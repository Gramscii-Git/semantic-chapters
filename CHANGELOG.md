# Changelog

## 0.5.2

A build started with 0.5.1 is finished with 0.5.1: 0.5.2 refuses its checkpoint as written by another version.

- A stopped build resumes after `max_attempts`, `unverified`, `context_window`, `max_output_tokens` or
  `embedding_context_window` change, and after `max_topics`, `min_size` or `max_size` change if the passages group as
  before. A finished topic stays as it was built; in an unfinished topic a section that holds the same passages at
  the same place is kept. A checkpoint of another build names what differs, and the package version no longer
  invalidates a checkpoint.
- A summary longer than the embedding model reads is embedded in pieces of whole lines, also when the limit is the
  embedding server's, instead of stopping the build after its summary was paid for.
  This also holds for a runtime made from Python without `embedding_context_window`.
- Repeated keywords, and those beyond `keyword_limit`, are dropped without another request.
- The feedback for a rejected summary names the title and the claims by number and the start of their text, numbered
  across verification batches.
- A feedback longer than the model's context can hold next to its request is shortened, instead of stopping the
  build.
- The command line names the cause of an error in its input, output or checkpoint before any model is called,
  calls itself `semantic-chapters`, and `group` reads a build input.
- ruff checks lines up to 120 characters.
