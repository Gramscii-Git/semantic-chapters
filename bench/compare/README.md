# 0.6.1 and 0.7.0 on a small model

`run.sh` builds thirteen small documents with 0.6.1 and with this checkout on a local llama-server, asks the verifier
about claims of which some were altered, has the altered ones written again, and prints one line for each:

```sh
bench/compare/run.sh Qwen3.5-9B-Q4_K_M.gguf
```

| File | What it holds |
|---|---|
| `compare.py` | the builds, each request logged, and the report |
| `claims.json` | 77 claims Qwen3.5 9B wrote about nine passages of the article in `bench/italy`, 27 of them then altered by hand: a number, a name, a negation, a qualification |
| `notice.json` | a public notice in Italian of four passages, written for this comparison |

The documents are twelve groups of three passages of the article, and the notice. Each is built as one section, with
`max_attempts` 3, `max_output_tokens` 2048 in a context of 8,192 tokens and `unverified` "mark"; the model is at
temperature 0 with thinking off. The vectors are made up: they play no part in what is compared.

## Results

23 December 2026, Qwen3.5 9B Q4_K_M on llama.cpp, on four processor cores: too slow for the whole comparison, so these
are the groups that start at passages 12, 30, 36 and 60, and the notice.

| Group | 0.6.1 | Requests | Tokens written | 0.7.0 | Requests | Tokens written |
|---|---|---|---|---|---|---|
| 12 | not verified | 4 | 4,735 | 29 claims | 3 | 1,587 |
| 30 | not verified | 3 | 6,144 | 27 claims | 3 | 1,341 |
| 36 | 13 claims | 5 | 2,447 | 20 claims | 3 | 985 |
| 60 | not verified | 3 | 6,144 | 33 claims | 3 | 1,686 |
| notice | not built | | | 22 claims | 3 | 1,071 |

An answer cut off at the limit counts as 2,048 tokens. 0.6.1 has the model copy its quotes, and 7 of its 11 summaries of
the first four groups were cut off; a larger limit would help it. 0.7.0 dropped no claim, and most of its claims stay
close to a sentence of the source.

| Verifier | Altered claims rejected | True claims rejected |
|---|---|---|
| asked as 0.6.1 asks: a list of the unsupported claims, each claim with its quotes | 20 of 27 | 21 of 50 |
| asked as 0.7.0 asks: an answer for each claim, each claim with its sentence numbers | 26 of 27 | 1 of 50 |

The altered claim it accepted says that universal suffrage was adopted in 1913, where the passage says male universal
suffrage.

The 27 altered claims were then taken as rejected and written again, one request for each with the passages it cites:
each came back with what the passage says and was accepted. Asked for one group at a time, 19 were: in the group that
starts at passage 30 the model went through the passages from the first sentence in place of the claims.

One run each, at temperature 0, on one article and one notice. It measures how reliably an index is built; how well one
is searched is measured in `bench/italy`, on an index built with 0.6.1.
