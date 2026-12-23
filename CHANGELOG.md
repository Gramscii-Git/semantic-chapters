# Changelog

## 0.9.0

A build started with 0.8.0 is finished with 0.8.0: 0.9.0 refuses its checkpoint as written by another version. The index
keeps its form.

- A claim the verifier rejects is asked about again alone, with the passages it cites and a shorter question, and is
  written again only when it is rejected there too. A small model that judges a title and many claims at once rejects
  true ones, at times all of them: on the summary of Istat's Rapporto annuale 2026, with Qwen3.5 9B, 33 of the 62
  claims rejected were true by our reading. Asked alone it accepts 32 of these 33, 1 of 22 wrong ones, 5 of 7 doubtful
  ones, and none of the 27 altered claims of `bench/compare`.
- On that report the index holds 244 claims instead of 231, with 2 dropped instead of 16, for 133 requests instead of
  128: 61 are the new short ones, and 26 claims are written again instead of 72.
- `GenerationRequest.task` has a new value, `recheck`, which goes to the verification model: a runtime of your own that
  chooses the model by task must send it there. `VERIFYING` in `generation` names the two.

## 0.8.0

A build started with 0.7.0 is finished with 0.7.0: 0.8.0 refuses its checkpoint as written by another version. The index
keeps its form, and 0.7.0 reads one built with 0.8.0.

- The passages of a section that no accepted claim cites are summarized on their own, once, and the claims the verifier
  accepts are added to the section. On the summary of Istat's Rapporto annuale 2026, 80 passages in 12 sections with
  Qwen3.5 9B, 7 passages had no claim and none is left without: 19 claims more, for 24 requests more than 104. A cited
  passage may still hold facts no claim states.
- The build command reports `uncited_passages`, and a section names those that remain in `uncited_chunk_ids`, which is
  read from its claims and so works on any index.

## 0.7.0

A build started with 0.6.1 is finished with 0.6.1: 0.7.0 refuses its checkpoint as written by another version. An index
built before 0.7.0 is read as it is; one built with 0.7.0 is not read by 0.6.1.

- The model cites sentences by number and no longer copies quotes. The build numbers the sentences of each passage and
  copies the cited ones from it, so a quote is verbatim by construction and a summary no longer fails for a misquote.
  Evidence keeps its form in the index, a chunk ID and a quote; the quotes are now whole sentences.
- A rejected claim no longer throws away the others. Those the verifier accepts are kept, only the rejected ones are
  written again, one request for each with the passages it cites, and those still rejected after `max_attempts` are left
  out and counted in the section's `dropped_claims` and in the build command's report. A section fails only when none of
  its claims is accepted.
- The verifier reads the numbered sentences and answers for each claim, instead of listing the unsupported ones. With 20
  to 31 claims in a request, Qwen3.5 9B ran on with that list through consecutive numbers: it refused 21 of 50 true
  claims and accepted 7 of 27 altered ones. Asked this way it refuses 1 and accepts 1.
- On that model, with 2,048 output tokens, four sections of the bench are all verified at the first attempt; 0.6.1
  verifies one of them. `bench/compare` repeats the comparison. Neither measures search.
- A title rejected on every attempt gives way to the shortest verified claim, instead of having the summary written
  again.
- `min_quote_length` is now the length under which a sentence is joined to the next.
- The summary's prompt asks for claims about every passage, each understood without the others, and for the output
  language, as those of the title and the keywords did.
- `embed` no longer fails on an input of one passage, or on any whose longest passage is alone in its batch of 32: it
  sent the embedder an empty request, which llama.cpp refuses.
- An output file gets the permissions of any new file, instead of being readable by its owner alone; a file written
  again keeps its own, so one written by an earlier version stays closed until its permissions are changed.
- A new title longer than the rejected one no longer stops the build when the context is almost full: it is verified
  with the claims that fit beside it, and a title that leaves room for none is asked again shorter.

## 0.6.1

A build started with 0.6.0 is finished with 0.6.0: its prompts change, and 0.6.1 refuses its checkpoint.

- A title the verifier rejects no longer throws away the verified claims: a new title is written from them and
  verified, two requests instead of a new summary and its verification. A title rejected on every attempt has the
  summary written again, as before.
- llama.cpp's HTTP 500 "Compute error" is tried again like a busy status; any other 500 still stops the build, since a
  provider such as Regolo answers 500 to refuse an answer outside the schema.
- `search` and `search_summaries` score a topic by the mean of its closest section and its closest claim when the
  index holds claim vectors, by its closest section otherwise; `--rank sections`, `--rank claims` and `--rank both`
  ask for one way.
- The bench holds 100 factual questions instead of 26, and 30 general ones, and its index is built again with 0.6.1.
  On the factual ones the mean finds the first topic right 94 times, sections 87 (7 questions against 0, p = 0.016);
  on the general ones the first topic holds most of the theme 25 times, 26 by sections and 22 by claims.
- The README says how the verifier did on the real example: 24 changed claims rejected out of 24, and no section
  rejected among the 8 asked about as built.
- `evaluate` reports topics ranked by sections, by claims and by both (`topics_by_section`, `topics_by_claim`,
  `topics_by_both`), each with `holds_most`, how often the first topic holds as many of the question's passages as any
  topic; its thresholds count the first topics of the ranking `search` uses.
- The tests and the linter run on every pull request, on Python 3.11 to 3.14 and on 3.11 with the lowest dependencies;
  a release is published only when they pass.

## 0.6.0

A build started with 0.5.2 is finished with 0.5.2: 0.6.0 refuses its checkpoint as written by another version. An
index built before 0.6.0 is read as it is; `embed-claims` adds its claim vectors without another build.

- `search` prints, for each topic, its score, number, title and chunk IDs and the claims of that topic closest to the
  question, each with its evidence, instead of every claim and section: the output's shape changes. `--full` shows
  the sections and summary as before, `--claims` sets how many claims, `--rank claims` scores a topic by its closest
  claim. The default ranking stays by sections: on the bench ranking by claims finds 24 first topics of 26 instead of
  20, which a sign test does not separate from chance (p = 0.22).
- `claims` searches the claims of the whole index; `TopicIndex.search_claims` does the same from Python.
- Each claim has a vector, stored as base64 of float32 (`claim_embeddings`, true by default); `embed-claims` adds them
  to an index built without them, calling only the embedding model.
- `evaluate` measures how well an index finds the passages that answer known questions, by topics, by topics ranked by
  their closest claim, by claims and, given the build input, passages, and how many first topics each `min_score`
  keeps; it reads the questions' vectors from a file or embeds them with a runtime.
- `embed` adds a vector to each passage of an input, so a first build needs no code of one's own; `examples/text.json`
  is the example input without vectors.
- The embeddings endpoint takes a `query_prefix` and a `document_prefix`; keywords and queries are embedded as
  queries. The index records the prefixes, and a runtime that writes texts another way is refused.
- `bench/italy` publishes the real example's input, index, questions and vectors under CC BY-SA 4.0, outside the
  package, and the README gives the numbers they produce.
- The Python example shows how to make a runtime; `embed_claims`, `claim_vectors`, `encode_vector`, `decode_vectors`
  and `ClaimMatch` are exported.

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
