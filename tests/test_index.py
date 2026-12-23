import json
import sqlite3
import tempfile
import unittest
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from semantic_chapters import (
    Document,
    IndexSettings,
    Passage,
    Runtime,
    TopicIndex,
    build_index,
)
from semantic_chapters.build import (
    _comparable,
    _KeywordResponse,
    _named,
    _shown,
    _whole,
    claim_vectors,
    embed_claims,
)
from semantic_chapters.generation import GenerationRequest, ModelOutputError, checked_output
from semantic_chapters.index import Claim, Evidence, decode_vectors, encode_vector

DOCUMENT = Document(
    document_id=" report ", source_language="Italian", output_language="English",
    document_category="technical report",
)
SETTINGS = IndexSettings(
    max_topics=2, keyword_limit=2, chunks_per_keyword=1, max_attempts=3,
    context_window=1024, max_output_tokens=128, embedding_context_window=1024,
)
PASSAGES = (
    Passage(chunk_id=" method ", text="Method and test setup.", embedding=(1, 0, 0)),
    Passage(chunk_id="invoice", text="The invoice covers April.", embedding=(0, 1, 0)),
    Passage(chunk_id="result", text="The sample withstood 40 cycles.", embedding=(1, 0, .3)),
    Passage(chunk_id="vat", text="The invoice includes VAT.", embedding=(0, 1, .3)),
)


def _source(prompt: str) -> list[dict]:
    return json.loads(prompt.split("Source passages as JSON:\n")[1])


class Provider:
    def __init__(self):
        self.events = Counter()
        self.requests = defaultdict(list)
        self.overrides = defaultdict(list)
        self.embedding_inputs = []
        self.counted = 0

    def generate(self, request):
        self.events[request.task] += 1
        self.requests[request.task].append(request)
        if self.overrides[request.task]:
            response = self.overrides[request.task].pop(0)
            if isinstance(response, Exception):
                raise response
            return response
        if request.task == "summary":
            passages = _source(request.prompt)
            excerpts = [
                (p["chunk_id"], p["text"].split(". ", 1)[0] + "." if ". " in p["text"] else p["text"])
                for p in passages
            ]
            return json.dumps({
                "title": "Endurance protocol" if any(p["chunk_id"] in {" method ", "result"} for p in passages)
                else "Invoice aggregate",
                "claims": [
                    {"text": excerpt, "evidence": [{"chunk_id": item, "quote": excerpt}]}
                    for item, excerpt in excerpts
                ],
            })
        if request.task == "verification":
            return '{"title_supported": true, "unsupported_claims": []}'
        if request.task == "title":
            return '{"title": "Retitled protocol"}'
        return '{"keywords": ["stress test"]}' if "Endurance protocol" in request.prompt else '{"keywords": ["VAT"]}'

    def embed(self, texts):
        self.embedding_inputs.extend(texts)
        return [[0, 1, .3] if "VAT" in text else [1, 0, .3] for text in texts]

    def count(self, request):
        self.counted += 1
        return len(request.prompt.split())

    def runtime(self):
        return Runtime(" writer ", " verifier ", " encoder ", self.generate, self.embed, self.count, len)


class TopicIndexTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.checkpoint = Path(directory.name) / "build.sqlite"
        self.provider = Provider()

    def build(self, settings=SETTINGS):
        return build_index(
            PASSAGES, document=DOCUMENT, settings=settings, runtime=self.provider.runtime(),
            checkpoint=self.checkpoint,
        )

    def rows(self):
        with closing(sqlite3.connect(self.checkpoint)) as database:
            return dict(database.execute("SELECT key, payload FROM stages").fetchall())

    def test_summary_search_preserves_opaque_ids_and_canonicalizes_model_names(self):
        index = TopicIndex.model_validate_json(self.build().model_dump_json())
        result = index.search_summaries(
            (1, 0, .3), embedding_model=" encoder ", limit=3, min_score=.5, rank="sections",
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(index.document.document_id, " report ")
        self.assertEqual(result[0].topic.chunk_ids, (" method ", "result"))
        self.assertEqual(result[0].topic.sections[0].summary.claims[0].evidence[0].chunk_id, " method ")
        self.assertIn("Endurance protocol", self.provider.embedding_inputs[0])
        self.assertIn("stress test", self.provider.embedding_inputs[0])
        self.assertEqual(result[0].topic.sections[0].keywords[0].chunk_ids, ("result",))
        self.assertNotIn("embedding", result[0].topic.sections[0].keywords[0].model_dump())
        self.assertEqual(index.search_summaries((0, 0, 1), embedding_model="encoder", limit=3, min_score=.9), [])
        for request in self.provider.requests["verification"]:
            self.assertEqual(request.model, "verifier")
            self.assertIn("technical report", request.prompt)

    def test_fenced_json_is_normalized_and_invalid_keywords_are_retried(self):
        self.provider.overrides["keywords"] = [
            '{"keywords": ["stress test"], "extra": true}',
            '```json\n{"keywords": ["stress test"]}\n```',
        ]
        index = self.build()
        first = self.provider.requests["keywords"][0]
        self.assertFalse(first.schema["additionalProperties"])
        self.assertEqual(first.schema["properties"]["keywords"]["maxItems"], 2)
        self.assertEqual(index.topics[0].sections[0].keywords[0].text, "stress test")
        self.assertEqual(self.provider.events["summary"], 2)
        self.assertEqual(self.provider.events["keywords"], 3)

    def test_repeated_and_surplus_keywords_are_trimmed_without_another_request(self):
        self.provider.overrides["keywords"] = ['{"keywords": ["Stress test", "stress test", "fatigue", "cycles"]}']
        index = self.build()
        self.assertEqual([keyword.text for keyword in index.topics[0].sections[0].keywords], ["Stress test", "fatigue"])
        self.assertEqual(self.provider.events["keywords"], 2)  # one request for each topic

    def test_a_stopped_build_resumes_after_its_limits_change(self):
        self.provider.overrides["keywords"] = [
            '{"keywords": ["stress test"]}', *(['{"keywords": []}'] * SETTINGS.max_attempts),
        ]
        with self.assertRaisesRegex(ValueError, "topic 2, section 1: keywords failed after 3 attempts"):
            self.build()
        for change in (
            {"max_attempts": 5}, {"max_output_tokens": 200}, {"context_window": 2048},
            {"embedding_context_window": 2048}, {"unverified": "mark"}, {"max_topics": 3},
        ):
            with self.subTest(change=change):
                self.assertEqual(len(self.build(SETTINGS.model_copy(update=change)).topics), 2)
        self.assertEqual(self.provider.events["summary"], 2)
        self.assertEqual(self.provider.events["verification"], 2)

    def test_a_resumed_build_keeps_finished_topics_and_repacks_an_unfinished_one_under_its_new_limits(self):
        long = [item.model_copy(update={"text": item.text + " filler" * 400}) for item in PASSAGES]

        def build(settings):
            return build_index(
                long, document=DOCUMENT, settings=settings, runtime=self.provider.runtime(), checkpoint=self.checkpoint,
            )

        # the window holds one of these passages a section; the second section of topic 2 stops the build
        self.provider.overrides["keywords"] = [
            '{"keywords": ["stress test"]}', '{"keywords": ["stress test"]}', '{"keywords": ["VAT"]}',
            *(['{"keywords": []}'] * SETTINGS.max_attempts),
        ]
        with self.assertRaisesRegex(ValueError, "topic 2, section 2: keywords failed after 3 attempts"):
            build(SETTINGS)
        self.assertEqual(self.provider.events["summary"], 4)
        index = build(SETTINGS.model_copy(update={"context_window": 100_000}))
        self.assertEqual(
            [[section.chunk_ids for section in topic.sections] for topic in index.topics],
            [[(" method ",), ("result",)], [("invoice", "vat")]],
        )
        self.assertEqual(self.provider.events["summary"], 5)  # only the section packed anew was written again

    def test_a_checkpoint_of_another_build_names_what_differs(self):
        self.build()
        with self.assertRaisesRegex(ValueError, r"different build \(schemas\.keywords, settings\.keyword_limit\)"):
            self.build(SETTINGS.model_copy(update={"keyword_limit": 3}))
        other = DOCUMENT.model_copy(update={"document_category": "invoice"})
        with self.assertRaisesRegex(ValueError, r"different build \(document\.document_category\)"):
            build_index(PASSAGES, document=other, settings=SETTINGS, runtime=self.provider.runtime(),
                        checkpoint=self.checkpoint)
        changed = (*PASSAGES[:3], PASSAGES[3].model_copy(update={"text": "The invoice excludes VAT."}))
        with self.assertRaisesRegex(ValueError, r"different build \(passages\)"):
            build_index(changed, document=DOCUMENT, settings=SETTINGS, runtime=self.provider.runtime(),
                        checkpoint=self.checkpoint)

    def test_a_checkpoint_of_another_version_is_named(self):
        with closing(sqlite3.connect(self.checkpoint)) as database, database:
            database.execute("CREATE TABLE metadata (fingerprint TEXT NOT NULL)")
            database.execute("CREATE TABLE stages (key TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            database.execute("INSERT INTO metadata VALUES ('0')")
        with self.assertRaisesRegex(ValueError, "written by another version"):  # 0.5.1 and earlier saved no parts
            self.build()
        self.checkpoint = self.checkpoint.with_name("later.sqlite")
        self.build()
        with mock.patch("semantic_chapters.build.STAGE_FORMAT", 4), self.assertRaisesRegex(
            ValueError, "written by another version",
        ):
            self.build()

    def test_claim_vectors_follow_their_claims_and_survive_a_round_trip(self):
        index = self.build()
        section = index.topics[1].sections[0]
        self.assertEqual(len(section.claim_embeddings), 2)
        norm = 1.09 ** .5
        decoded_vectors = decode_vectors(section.claim_embeddings, 3)
        for decoded, expected in zip(decoded_vectors, ((1, 0, .3), (0, 1, .3)), strict=True):
            for component, value in zip(decoded, expected, strict=True):
                self.assertAlmostEqual(component, value / norm, places=6)
        self.assertEqual(TopicIndex.model_validate_json(index.model_dump_json()), index)
        without = json.loads(index.model_dump_json())
        for topic in without["topics"]:
            for item in topic["sections"]:
                del item["claim_embeddings"]
        self.assertIsNone(TopicIndex.model_validate(without).topics[0].sections[0].claim_embeddings)
        broken = json.loads(index.model_dump_json())
        broken["topics"][1]["sections"][0]["claim_embeddings"].pop()
        with self.assertRaisesRegex(ValueError, "one claim embedding for each claim"):
            TopicIndex.model_validate(broken)
        broken["topics"][1]["sections"][0]["claim_embeddings"].append(encode_vector((1, 0)))
        with self.assertRaisesRegex(ValueError, "dimension"):
            TopicIndex.model_validate(broken)

    def test_claim_search_returns_the_claims_that_answer_and_can_rank_topics(self):
        index = self.build()
        [match] = index.search_claims((0, 1, .3), embedding_model="encoder", limit=1, min_score=.5)
        self.assertEqual((match.topic, match.section, match.claim.text), (2, 1, "The invoice includes VAT."))
        self.assertEqual(match.claim.evidence[0].chunk_id, "vat")
        by_claims = index.search_summaries((1, 0, .3), embedding_model="encoder", limit=2, min_score=-1, rank="claims")
        for match in by_claims:
            self.assertAlmostEqual(match.score, 1.0, places=6)
        by_sections = index.search_summaries(
            (1, 0, .3), embedding_model="encoder", limit=2, min_score=-1, rank="sections",
        )
        self.assertLess(by_sections[1].score, .1)
        # with claim vectors a topic is scored by the mean of its closest section and its closest claim
        by_default = index.search_summaries((1, 0, .3), embedding_model="encoder", limit=2, min_score=-1)
        self.assertEqual(by_default, index.search_summaries(
            (1, 0, .3), embedding_model="encoder", limit=2, min_score=-1, rank="both",
        ))
        sections = {match.topic.number: match.score for match in by_sections}
        claims = {match.topic.number: match.score for match in by_claims}
        self.assertEqual([match.topic.number for match in by_default], [1, 2])
        for match in by_default:
            number = match.topic.number
            self.assertAlmostEqual(match.score, (sections[number] + claims[number]) / 2, places=6)
        with self.assertRaisesRegex(ValueError, "rank"):
            index.search_summaries((1, 0, .3), embedding_model="encoder", limit=2, min_score=-1, rank="words")
        self.checkpoint = self.checkpoint.with_name("without.sqlite")
        without = self.build(SETTINGS.model_copy(update={"claim_embeddings": False}))
        message = "this index holds no claim embeddings: search its summaries, or add them with embed-claims"
        with self.assertRaisesRegex(ValueError, message):
            without.search_claims((1, 0, .3), embedding_model="encoder", limit=1, min_score=-1)
        with self.assertRaisesRegex(ValueError, message):
            without.search_summaries((1, 0, .3), embedding_model="encoder", limit=1, min_score=-1, rank="claims")
        self.assertEqual(  # without them, by its closest section
            without.search_summaries((1, 0, .3), embedding_model="encoder", limit=2, min_score=-1),
            without.search_summaries((1, 0, .3), embedding_model="encoder", limit=2, min_score=-1, rank="sections"),
        )

    def test_keywords_are_embedded_as_queries_and_the_rest_as_documents(self):
        queries = []

        def embed_queries(texts):
            queries.extend(texts)
            return self.provider.embed(texts)

        base = self.provider.runtime()
        runtime = Runtime(*(getattr(base, name) for name in (
            "generation_model", "verification_model", "embedding_model", "generate", "embed", "count_input_tokens",
            "count_embedding_tokens",
        )), embed_queries=embed_queries, embedding_space="prefixed")
        index = build_index(PASSAGES, document=DOCUMENT, settings=SETTINGS, runtime=runtime, checkpoint=self.checkpoint)
        self.assertEqual(queries, ["stress test", "VAT"])
        self.assertEqual(self.provider.embedding_inputs.count("stress test"), 1)  # once: as a query, not as a document
        self.assertEqual(index.embedding_space, "prefixed")
        with self.assertRaisesRegex(ValueError, "the same way"):
            embed_claims(index, self.provider.runtime(), embedding_context_window=1024)

    def test_an_index_built_without_claim_vectors_gains_the_same_ones(self):
        with_vectors = self.build()
        self.checkpoint = self.checkpoint.with_name("without.sqlite")
        without = self.build(SETTINGS.model_copy(update={"claim_embeddings": False}))
        self.assertIsNone(without.topics[0].sections[0].claim_embeddings)
        self.assertEqual(embed_claims(without, self.provider.runtime(), embedding_context_window=1024), with_vectors)

    def test_a_claim_longer_than_the_embedder_reads_is_embedded_up_to_its_cut(self):
        claim = Claim(text="a b c d e", evidence=(Evidence(chunk_id="result", quote="The sample withstood"),))
        self.assertEqual(len(claim_vectors((claim,), self.provider.runtime(), 5)), 1)
        self.assertEqual(self.provider.embedding_inputs, ["a b c"])

    def test_a_summary_longer_than_the_embedder_reads_is_embedded_in_pieces(self):
        sentences = [f"Sentence number {i} states that the sample withstood {i} cycles." for i in range(40)]
        passages = (Passage(chunk_id="long", text=" ".join(sentences), embedding=(1, 0, 0)),)
        self.provider.overrides["summary"] = [json.dumps({"title": "Endurance protocol", "claims": [
            {"text": sentence, "evidence": [{"chunk_id": "long", "quote": sentence}]} for sentence in sentences
        ]})]
        settings = SETTINGS.model_copy(update={
            "context_window": 100_000, "max_output_tokens": 4096, "claim_embeddings": False,
        })  # 1024 characters
        index = build_index(passages, document=DOCUMENT, settings=settings, runtime=self.provider.runtime(),
                            checkpoint=self.checkpoint)
        pieces = self.provider.embedding_inputs[:-1]  # the keyword is the last input
        self.assertGreater(len(pieces), 1)
        self.assertTrue(all(len(piece) <= 1024 for piece in pieces))
        self.assertEqual("\n".join(pieces), "\n".join(["Endurance protocol", *sentences, "stress test"]))
        vector = index.topics[0].sections[0].embedding
        self.assertAlmostEqual(sum(component * component for component in vector), 1)

    def test_a_line_longer_than_the_embedder_reads_is_cut_at_its_spaces(self):
        text = " ".join(f"word{i}" for i in range(400))
        passages = (Passage(chunk_id="long", text=text, embedding=(1, 0, 0)),)
        self.provider.overrides["summary"] = [json.dumps({"title": "Endurance protocol", "claims": [
            {"text": text, "evidence": [{"chunk_id": "long", "quote": text}]},
        ]})]
        settings = SETTINGS.model_copy(update={
            "context_window": 100_000, "max_output_tokens": 4096, "claim_embeddings": False,
        })
        build_index(passages, document=DOCUMENT, settings=settings, runtime=self.provider.runtime(),
                    checkpoint=self.checkpoint)
        pieces = self.provider.embedding_inputs[:-1]
        self.assertTrue(all(len(piece) <= 1024 for piece in pieces))
        self.assertEqual(" ".join(" ".join(pieces).split()), "Endurance protocol " + text + " stress test")

    def test_a_line_without_spaces_longer_than_the_embedder_reads_is_cut_inside(self):
        text = "\u6837\u54c1\u7ecf\u53d7\u4e86\u56db\u5341\u6b21\u5faa\u73af" * 250  # 2500 characters, no space
        passages = (Passage(chunk_id="long", text=text, embedding=(1, 0, 0)),)
        self.provider.overrides["summary"] = [json.dumps({"title": "Endurance protocol", "claims": [
            {"text": text, "evidence": [{"chunk_id": "long", "quote": text}]},
        ]})]
        settings = SETTINGS.model_copy(update={
            "context_window": 100_000, "max_output_tokens": 4096, "claim_embeddings": False,
        })
        build_index(passages, document=DOCUMENT, settings=settings, runtime=self.provider.runtime(),
                    checkpoint=self.checkpoint)
        pieces = self.provider.embedding_inputs[:-1]
        self.assertTrue(all(len(piece) <= 1024 for piece in pieces))
        self.assertEqual(len(pieces), 4)  # the title, two full cuts, and the line's end with the keyword
        self.assertEqual("".join(pieces).replace("\n", ""), "Endurance protocol" + text + "stress test")

    def test_a_feedback_too_long_for_the_context_is_shortened_until_the_request_fits(self):
        prompts = []

        def request_for(feedback):
            prompts.append(f"Summarize the passages. {feedback}".strip())
            return GenerationRequest(" writer ", "keywords", prompts[-1], {}, max_output_tokens=10)

        def check(answer):
            if len(prompts) == 1:
                raise ModelOutputError("the answer " + "names a claim " * 30 + "end")

        settings = SETTINGS.model_copy(update={"context_window": 30, "max_output_tokens": 10})
        self.assertTrue(checked_output(self.provider.runtime(), settings, request_for, _KeywordResponse, check))
        self.assertLessEqual(len(prompts[-1].split()) + 10, 30)
        self.assertTrue(prompts[-1].startswith("Summarize the passages. the answer names a claim"))
        self.assertTrue(prompts[-1].endswith("..."))

    def test_the_feedback_names_the_rejected_title_and_the_claims_of_every_verification_batch(self):
        rows = [f"Row {i} of the table reports that batch {i} passed the endurance trial." for i in range(8)]
        passages = (Passage(chunk_id="t", text=" ".join(rows), embedding=(1, 0, 0)),)
        self.provider.overrides["summary"] = [json.dumps({"title": "Endurance protocol", "claims": [
            {"text": f"Batch {i} passed.", "evidence": [{"chunk_id": "t", "quote": row}]} for i, row in enumerate(rows)
        ]})]
        self.provider.overrides["verification"] = [
            '{"title_supported": false, "unsupported_claims": []}',
            '{"title_supported": true, "unsupported_claims": [1]}',
        ]
        settings = SETTINGS.model_copy(update={"context_window": 330, "max_output_tokens": 60})
        build_index(passages, document=DOCUMENT, settings=settings, runtime=self.provider.runtime(),
                    checkpoint=self.checkpoint)
        first, second = self.provider.requests["verification"][:2]
        self.assertIn("Batch 3 passed.", first.prompt)
        self.assertNotIn("Batch 4 passed.", first.prompt)
        self.assertIn("Batch 4 passed.", second.prompt)
        self.assertIn(
            'verification rejected the title "Endurance protocol" and claim 5 ("Batch 4 passed.") as unsupported by its'
            " evidence", self.provider.requests["summary"][1].prompt,
        )

    def test_a_rejected_title_is_written_again_from_the_verified_claims(self):
        built = self.build()
        summaries = self.provider.events["summary"]
        self.provider = Provider()
        self.checkpoint.unlink()
        self.provider.overrides["verification"] = ['{"title_supported": false, "unsupported_claims": []}']
        index = self.build()
        self.assertEqual(self.provider.events["summary"], summaries)  # no summary written again for a title
        self.assertEqual(self.provider.events["title"], 1)
        request = self.provider.requests["title"][0].prompt
        self.assertIn('verification rejected the title "Endurance protocol"', request)
        self.assertIn("The sample withstood 40 cycles.", request)
        first, again = built.topics[0].sections[0].summary, index.topics[0].sections[0].summary
        self.assertEqual(again.title, "Retitled protocol")
        self.assertEqual(again.claims, first.claims)
        # the new title is verified with the claims it was written from
        self.assertIn("Retitled protocol", self.provider.requests["verification"][1].prompt)

    def test_a_title_rejected_on_every_attempt_writes_the_summary_again(self):
        self.provider.overrides["verification"] = [
            '{"title_supported": false, "unsupported_claims": []}',
            *['{"title_supported": false, "unsupported_claims": []}'] * SETTINGS.max_attempts,
        ]
        self.build()
        self.assertEqual(self.provider.events["title"], SETTINGS.max_attempts)
        self.assertIn("title failed after", self.provider.requests["summary"][1].prompt)

    def test_a_new_title_longer_than_the_rejected_one_does_not_stop_the_build(self):
        rejected = '{"title_supported": false, "unsupported_claims": []}'
        settings = SETTINGS.model_copy(update={"context_window": 200, "max_output_tokens": 40})
        for words, titles in ((30, 1), (40, 2)):  # one of the two claims fits beside the new title, then none does
            with self.subTest(words=words):
                self.provider = Provider()
                self.checkpoint = self.checkpoint.with_name(f"{words}.sqlite")
                self.provider.overrides["verification"] = [rejected]
                self.provider.overrides["title"] = [json.dumps({"title": "Endurance " + "protocol " * words})]
                index = self.build(settings)
                self.assertEqual(self.provider.events["title"], titles)
                self.assertEqual(self.provider.events["summary"], 2)  # one for each topic: none written again
                self.assertEqual(len(index.topics[0].sections[0].summary.claims), 2)
                if titles == 2:
                    self.assertIn("exceeds the verification budget; shorten it",
                                  self.provider.requests["title"][1].prompt)
                    self.assertEqual(index.topics[0].title, "Retitled protocol")
                else:
                    checked = self.provider.requests["verification"][1].prompt.split("Source passages as JSON:")[0]
                    self.assertIn("Method and test setup.", checked)
                    self.assertNotIn("The sample withstood 40 cycles.", checked)

    def test_exact_quote_and_verifier_rejection_require_regeneration(self):
        self.provider.overrides["summary"] = [json.dumps({
            "title": "Unfounded", "claims": [{"text": "No failures", "evidence": [
                {"chunk_id": "result", "quote": "Fifty cycles"},
            ]}],
        })]
        self.provider.overrides["verification"] = ['{"title_supported": true, "unsupported_claims": [1]}']
        self.build()
        requests = self.provider.requests["summary"]
        self.assertIn("requires a verbatim quote", requests[1].prompt)
        self.assertIn("verification rejected", requests[2].prompt)
        self.assertEqual(self.provider.events["verification"], 3)

    def test_checkpoint_retains_finished_topics_and_verified_stages(self):
        self.provider.overrides["keywords"] = [
            '{"keywords": ["stress test"]}', *(['{"keywords": []}'] * SETTINGS.max_attempts),
        ]
        with self.assertRaisesRegex(ValueError, "topic 2, section 1"):
            self.build()
        self.assertIn("topic:1", self.rows())
        self.assertTrue(any(key.startswith("topic:2:section:1") and key.endswith(":verified") for key in self.rows()))
        self.assertEqual(self.provider.events["summary"], 2)
        resumed = self.build()
        self.assertEqual(self.provider.events["summary"], 2)
        self.assertEqual(self.provider.events["verification"], 2)
        self.assertEqual(len(resumed.topics), 2)
        with self.assertRaisesRegex(ValueError, "different build"):
            self.build(SETTINGS.model_copy(update={"keyword_limit": 3}))

    def test_long_topics_use_bounded_sections(self):
        passages = tuple(
            Passage(
                chunk_id=str(i), embedding=(1, 0, 0),
                text="The sample completed the test. " + ("source " * 25) + str(i),
            )
            for i in range(5)
        )
        settings = SETTINGS.model_copy(update={"context_window": 240, "max_output_tokens": 45})
        index = build_index(
            passages, document=DOCUMENT, settings=settings, runtime=self.provider.runtime(), checkpoint=self.checkpoint,
        )
        self.assertEqual(len(index.topics), 1)
        self.assertGreater(len(index.topics[0].sections), 1)
        self.assertEqual(index.topics[0].chunk_ids, tuple(str(i) for i in range(5)))
        for requests in self.provider.requests.values():
            for request in requests:
                self.assertLessEqual(self.provider.count(request) + request.max_output_tokens, 240)

    def test_the_topic_title_comes_from_the_section_closest_in_direction_whatever_its_size(self):
        passages = (  # one long passage off the topic's direction makes a section alone, as a page of references does
            Passage(chunk_id="invoice", text="The invoice covers April. " + "source " * 20, embedding=(1, 0, .5)),
            Passage(chunk_id=" method ", text="Method and test setup.", embedding=(1, .6, 0)),
            Passage(chunk_id="result", text="The sample withstood 40 cycles.", embedding=(1, -.6, 0)),
        )
        settings = SETTINGS.model_copy(update={"max_topics": 1, "context_window": 390})
        index = build_index(passages, document=DOCUMENT, settings=settings, runtime=self.provider.runtime(),
                            checkpoint=self.checkpoint)
        topic = index.topics[0]
        self.assertEqual([section.chunk_ids for section in topic.sections], [("invoice",), (" method ", "result")])
        self.assertEqual(topic.title, "Endurance protocol")

    def test_quotes_match_across_line_breaks_and_typographic_variants(self):
        passages = (Passage(
            chunk_id="pdf", embedding=(1, 0, 0),
            text="The sample\nwithstood \u201cforty\u201d cy\u00adcles at 20 \u2103 under cognitive\u00adonly\nsupport,"
                 " as identi-\nfied in 2000\u20132025 against COVID-\n19, with a change of \u22125% in strength"
                 " and -3% in mass, - 2% in size.",
        ),)
        claims = [
            ('The sample withstood "forty" cycles at 20 \u00b0C under cognitive-only support, as identified', True),
            ("in 2000-2025 against COVID-19, with a change of -5% in strength", True),
            ("with a change of 5% in strength", False),
            ("in strength and -3% in mass", True),
            ("in strength and 3% in mass", False),
            ("in mass, 2% in size", False),
            ("in mass, -2% in size", True),
            ("in mass, \u2212 2% in size", True),
        ]
        for quote, matches in claims:
            with self.subTest(quote=quote):
                provider, checkpoint = Provider(), self.checkpoint.with_name(f"{len(quote)}.sqlite")
                provider.overrides["summary"] = [json.dumps({"title": "Endurance protocol", "claims": [{
                    "text": "The sample withstood forty cycles.", "evidence": [{"chunk_id": "pdf", "quote": quote}],
                }]})]
                build_index(passages, document=DOCUMENT, settings=SETTINGS.model_copy(update={"unverified": "mark"}),
                            runtime=provider.runtime(), checkpoint=checkpoint)
                self.assertEqual(provider.events["summary"], 1 if matches else 2)  # then the provider's own answer

    def test_a_quote_that_cuts_a_word_or_a_number_is_refused(self):
        for quote, source in (
            ("5% of patients improved", "In the trial 15% of patients improved."),
            ("5% of patients improved", "In the trial 3.5% of patients improved."),
            ("340 km2 of land", "It covers 301,340 km\u00b2 of land."),
            ("the area grew by 3", "Then the area grew by 3.5 million."),
            ("the area grew by 30", "Then the area grew by 301,340 hectares."),
            ("5% change in output", "It saw a \u22125% change in output."),
            ("20 patients were seen", "Between 10\u201320 patients were seen."),
            ("effective in children", "The drug was ineffective in children."),
            ("effective in children", "The drug was non-effective in children."),
            ("the drug was effect", "In children the drug was effective."),
            ("\u00e8 legale in Italia", "La pratica \u00e8 legale in Italiana memoria."),
        ):
            with self.subTest(quote=quote, source=source):
                self.assertIn(_comparable(quote), _comparable(source))  # held, but cut
                self.assertFalse(_whole(quote, source))
        self.provider.overrides["summary"] = [json.dumps({"title": "Endurance protocol", "claims": [{
            "text": "The sample withstood 4 cycles.",
            "evidence": [{"chunk_id": "result", "quote": "The sample withstood 4"}],
        }]})]
        self.build()
        self.assertIn(
            'claim 1 ("The sample withstood 4 cycles.") requires a quote that begins and ends with a whole word or'
            " number", self.provider.requests["summary"][1].prompt,
        )

    def test_a_quote_may_begin_and_end_wherever_words_do(self):
        for quote, source in (
            ("5% of patients improved", "Of 15% treated, 5% of patients improved."),  # its first occurrence is cut
            ("5% of patients improved", "15% of patients improved, then 5% of patients improved."),
            ("the capital of Italy", "Rome\u2014the capital of Italy\u2014is old."),
            ("the capital of Italy", "Rome--the capital of Italy--is old."),
            ("the capital of Italy", "Rome\u2013the capital of Italy\u2013is old."),
            ("the capital of Italy", "Rome \u2014\nthe capital of Italy \u2014 is old."),
            ("50 km from the sea", "It lies inland\u201450 km from the sea."),
            ("5 patients improved", "Results:\n- 5 patients improved\n- 3 did not"),
            ("Italia \u00e8 una repubblica", "L\u2019Italia \u00e8 una repubblica."),
            ("in 1995", "It was built in 1995, then sold."),
            ("mortality fell", "In that year mortality fell12 again."),  # a footnote's number
            ("The climate is mild", "ClimateThe climate is mild."),  # a heading that lost its line break
            ("\u610f\u5927\u5229\u5728\u6b27\u6d32", "\u56e0\u6b64\u610f\u5927\u5229\u5728\u6b27\u6d32\u5357"),
            ("identified in the sea", "It was identi-\nfied in the sea."),
        ):
            with self.subTest(quote=quote, source=source):
                self.assertIn(_comparable(quote), _comparable(source))
                self.assertTrue(_whole(quote, source))

    def test_every_unquoted_claim_is_named_in_one_feedback(self):
        self.provider.overrides["summary"] = [json.dumps({"title": "Endurance protocol", "claims": [
            {"text": "Fifty cycles.", "evidence": [{"chunk_id": "result", "quote": "The sample withstood 50 cycles."}]},
            {"text": "A setup.", "evidence": [{"chunk_id": "result", "quote": "The sample withstood 40 cycles."}]},
            {"text": "No method.", "evidence": [{"chunk_id": " method ", "quote": "Method and no test setup."}]},
            {"text": "Elsewhere.", "evidence": [{"chunk_id": "elsewhere", "quote": "\u2014"}]},
            {"text": "Nothing.", "evidence": [{"chunk_id": "result", "quote": "\u2014 \u2013"}]},
        ]})]
        self.build()
        self.assertIn(
            'claims 1 ("Fifty cycles."), 3 ("No method."), 4 ("Elsewhere."), 5 ("Nothing.") require verbatim quotes'
            " from their cited source chunks", self.provider.requests["summary"][1].prompt,
        )

    def test_a_feedback_names_five_claims_at_most_and_shows_the_start_of_a_long_text(self):
        claims = [SimpleNamespace(text=f"Claim {number}.") for number in range(1, 8)]
        self.assertEqual(
            _named([1, 2, 2, 3, 4, 5, 6, 7], claims),
            ('claims 1 ("Claim 1."), 2 ("Claim 2."), 3 ("Claim 3."), 4 ("Claim 4."), 5 ("Claim 5.") and 2 more', True),
        )
        self.assertEqual(_named([2, 2], claims), ('claim 2 ("Claim 2.")', False))
        long = "The sample withstood forty cycles " * 5
        shown = _shown(long)
        self.assertEqual(shown, json.dumps(long[:120].rstrip() + "..."))
        self.assertEqual(_shown("Short."), '"Short."')

    def test_short_quotes_are_refused_unless_they_are_the_whole_chunk(self):
        self.provider.overrides["summary"] = [json.dumps({"title": "Endurance protocol", "claims": [{
            "text": "The sample withstood 40 cycles.", "evidence": [{"chunk_id": "result", "quote": "40"}],
        }]})]
        self.build()
        self.assertIn("at least 16 characters, or its whole chunk", self.provider.requests["summary"][1].prompt)

        provider, whole = Provider(), (Passage(chunk_id="vat", text="VAT applies.", embedding=(0, 1, 0)),)
        build_index(whole, document=DOCUMENT, settings=SETTINGS, runtime=provider.runtime(),
                    checkpoint=self.checkpoint.with_name("whole.sqlite"))
        self.assertEqual(provider.events["summary"], 1)

    def test_an_unverifiable_section_is_marked_when_asked_and_stops_the_build_otherwise(self):
        unfounded = json.dumps({"title": "Unfounded", "claims": [{
            "text": "Fifty cycles.", "evidence": [{"chunk_id": "result", "quote": "Fifty cycles were run."}],
        }]})
        self.provider.overrides["summary"] = [unfounded] * SETTINGS.max_attempts
        index = self.build(SETTINGS.model_copy(update={"unverified": "mark"}))
        marked = index.topics[0].sections[0]
        self.assertIsNone(index.topics[0].title)
        self.assertIsNone(marked.summary)
        self.assertEqual(marked.keywords, ())
        self.assertIn(
            'summary failed after 3 attempts: claim 1 ("Fifty cycles.") requires a verbatim quote', marked.unverified,
        )
        self.assertEqual(index.topics[1].title, "Invoice aggregate")
        saved = TopicIndex.model_validate_json(index.model_dump_json())
        found = saved.search_summaries((1, 0, .3), embedding_model="encoder", limit=1, min_score=.5, rank="sections")
        self.assertEqual(found[0].topic.chunk_ids, (" method ", "result"))
        self.assertEqual(found[0].topic.summary, "")

        resumed = self.build(SETTINGS.model_copy(update={"unverified": "mark"}))
        self.assertEqual(resumed.topics[0].sections[0].summary.title, "Endurance protocol")
        self.assertEqual(self.provider.events["summary"], SETTINGS.max_attempts + 2)  # only the unverified one again
        self.assertEqual(self.provider.events["verification"], 2)
        self.build(SETTINGS.model_copy(update={"unverified": "mark"}))
        self.assertEqual(self.provider.events["summary"], SETTINGS.max_attempts + 2)

        self.provider.overrides["summary"] = [unfounded] * SETTINGS.max_attempts
        self.checkpoint = self.checkpoint.with_name("strict.sqlite")
        with self.assertRaisesRegex(ValueError, "topic 1, section 1: summary failed after 3 attempts"):
            self.build()

    def test_a_cut_off_answer_is_asked_again_shorter(self):
        self.provider.overrides["keywords"] = ['{"keywords": ["stress']
        self.build()
        self.assertIn("write fewer and shorter items", self.provider.requests["keywords"][1].prompt)

    def test_packing_counts_tokens_a_logarithmic_number_of_times(self):
        passages = tuple(
            Passage(chunk_id=str(i), text=f"The sample completed test number {i}.", embedding=(1, 0, 0))
            for i in range(200)
        )
        settings = SETTINGS.model_copy(
            update={"max_topics": 1, "context_window": 100_000, "embedding_context_window": 100_000},
        )
        index = build_index(passages, document=DOCUMENT, settings=settings, runtime=self.provider.runtime(),
                            checkpoint=self.checkpoint)
        self.assertEqual(len(index.topics[0].sections), 1)
        self.assertLess(self.provider.counted, 60)

    def test_chunks_moved_by_size_limits_stay_shared_with_their_natural_topic(self):
        vectors = [(1, 0, 0), (1, .02, 0), (1, .04, 0), (1, .2, 0), (.03, 1, 0), (0, 1, 0)]
        passages = tuple(
            Passage(chunk_id=name, text=f"Passage {name}", embedding=vector)
            for name, vector in zip("abcdef", vectors, strict=True)
        )
        settings = SETTINGS.model_copy(update={"min_size": 3, "max_size": 3})
        index = build_index(passages, document=DOCUMENT, settings=settings, runtime=self.provider.runtime(),
                            checkpoint=self.checkpoint)
        self.assertEqual(index.topics[1].chunk_ids, ("d", "e", "f"))
        self.assertEqual([topic.shared_chunk_ids for topic in index.topics], [("d",), ()])
        payload = index.model_dump()
        payload["topics"][0]["shared_chunk_ids"] = ["a"]
        with self.assertRaisesRegex(ValueError, "shared chunks must be distinct chunks of other topics"):
            TopicIndex.model_validate(payload)

    def test_an_individually_oversized_source_never_calls_generation(self):
        settings = SETTINGS.model_copy(update={"context_window": 80, "max_output_tokens": 25})
        with self.assertRaisesRegex(ValueError, "split it before indexing"):
            self.build(settings)
        self.assertEqual(self.provider.events, {})
