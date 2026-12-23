import json
import sqlite3
import tempfile
import unittest
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from unittest import mock

from semantic_chapters import (
    Document,
    IndexSettings,
    Passage,
    Runtime,
    TopicIndex,
    build_index,
)
from semantic_chapters.build import STAGE_FORMAT, _KeywordResponse, _shown, claim_vectors, embed_claims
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


MARK = SETTINGS.model_copy(update={"unverified": "mark"})


def _source(prompt: str) -> list[dict[str, str]]:
    """The passages a summary is asked for, each as its numbered sentences."""
    return json.loads(prompt.split("Source passages as JSON:\n")[1].split("\n\nValidation feedback")[0])


def _claims(prompt: str) -> dict[str, dict]:
    """The claims a prompt ends with, under their numbers."""
    return json.loads(prompt.rsplit("claims as JSON:\n", 1)[1])


def _answer(*claims: tuple, title: str = "Endurance protocol") -> str:
    """A summary, its claims given as their text and the numbers of the sentences they cite."""
    return json.dumps({"title": title, "claims": [{"text": text, "sentences": cited} for text, *cited in claims]})


def _repair(text: str, *cited: int) -> str:
    """A rejected claim written again."""
    return json.dumps({"text": text, "sentences": cited})


def _rejected(request) -> str:
    """The claim a repair is asked for, as the prompt ends."""
    return request.prompt.rsplit("Rejected claim as JSON:\n", 1)[1].strip()


class Verdict:
    """What the verifier answers: every claim is supported but those of these numbers."""

    def __init__(self, *rejected: int, title: bool = True):
        self.rejected, self.title = rejected, title

    def __call__(self, request) -> str:
        return json.dumps({"title_supported": self.title, "claims": {
            number: int(number) not in self.rejected for number in _claims(request.prompt)
        }})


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
            return response(request) if isinstance(response, Verdict) else response
        if request.task == "summary":
            first = [next(iter(sentences.items())) for sentences in _source(request.prompt)]
            return _answer(
                *((text, int(number)) for number, text in first),
                title="Endurance protocol" if any("ample" in text or "Method" in text for _, text in first)
                else "Invoice aggregate",
            )
        if request.task == "repair":
            return _rejected(request)  # as it was
        if request.task == "verification":
            return Verdict()(request)
        if request.task == "recheck":
            return '{"established": false}'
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
        with mock.patch("semantic_chapters.build.STAGE_FORMAT", STAGE_FORMAT + 1), self.assertRaisesRegex(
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
        self.provider.overrides["summary"] = [_answer(
            *((sentence, number) for number, sentence in enumerate(sentences, start=1)),
        )]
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
        self.provider.overrides["summary"] = [_answer((text, 1))]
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
        self.provider.overrides["summary"] = [_answer((text, 1))]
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

    def test_a_rejected_title_is_written_again_from_the_verified_claims(self):
        built = self.build()
        summaries = self.provider.events["summary"]
        self.provider = Provider()
        self.checkpoint.unlink()
        self.provider.overrides["verification"] = [Verdict(title=False)]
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

    def test_a_new_title_longer_than_the_rejected_one_does_not_stop_the_build(self):
        settings = SETTINGS.model_copy(update={"context_window": 227, "max_output_tokens": 40})
        for words, titles in ((50, 1), (60, 2)):  # one of the two claims fits beside the new title, then none does
            with self.subTest(words=words):
                self.provider = Provider()
                self.checkpoint = self.checkpoint.with_name(f"{words}.sqlite")
                self.provider.overrides["verification"] = [Verdict(title=False)]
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
                    checked = _claims(self.provider.requests["verification"][1].prompt)
                    self.assertEqual([claim["text"] for claim in checked.values()], ["Method and test setup."])

    def test_a_title_rejected_on_every_attempt_gives_way_to_the_shortest_verified_claim(self):
        self.provider.overrides["verification"] = [Verdict(title=False)] * (1 + SETTINGS.max_attempts)
        index = self.build()
        self.assertEqual(self.provider.events["title"], SETTINGS.max_attempts)
        self.assertEqual(self.provider.events["summary"], 2)  # one for each topic: the verified claims are kept
        self.assertEqual(index.topics[0].title, "Method and test setup.")
        self.assertEqual(len(index.topics[0].sections[0].summary.claims), 2)
        long = "The sample withstood forty cycles " * 5
        self.assertEqual(_shown(long), json.dumps(long[:120].rstrip() + "..."))  # as a feedback names a title
        self.assertEqual(_shown("Short."), '"Short."')

    def test_claims_cite_numbered_sentences_and_their_quotes_are_copied_from_the_passages(self):
        passages = (
            Passage(chunk_id="a", embedding=(1, 0, 0), text=(
                "The sample\nwithstood \u201cforty\u201d cycles. It was then in-\nspected twice. No crack was found."
            )),
            Passage(chunk_id="b", embedding=(1, 0, .1), text="A second sample failed at 20 \u2103. It had been bent."),
        )
        self.provider.overrides["summary"] = [_answer(
            ("The second sample failed.", 4), ("The first was inspected and whole.", 3, 2, 2),
            ("Both were tested.", 4, 1),
        )]
        index = build_index(passages, document=DOCUMENT, settings=SETTINGS.model_copy(update={"max_topics": 1}),
                            runtime=self.provider.runtime(), checkpoint=self.checkpoint)
        request = self.provider.requests["summary"][0]
        self.assertEqual(_source(request.prompt), [
            {"1": "The sample withstood \u201cforty\u201d cycles.", "2": "It was then in- spected twice.",
             "3": "No crack was found."},
            {"4": "A second sample failed at 20 \u2103.", "5": "It had been bent."},
        ])
        cited = request.schema["$defs"]["_CitedClaim"]["properties"]["sentences"]
        self.assertEqual((cited["minItems"], cited["items"]["minimum"], cited["items"]["maximum"]), (1, 1, 5))
        claims = index.topics[0].sections[0].summary.claims
        self.assertEqual([(claim.text, [(item.chunk_id, item.quote) for item in claim.evidence]) for claim in claims], [
            ("Both were tested.", [("a", "The sample\nwithstood \u201cforty\u201d cycles."),
                                   ("b", "A second sample failed at 20 \u2103.")]),
            ("The first was inspected and whole.", [("a", "It was then in-\nspected twice. No crack was found.")]),
            ("The second sample failed.", [("b", "A second sample failed at 20 \u2103.")]),
        ])  # in the order of the passages, sentences that follow one another as one quote
        for claim in claims:
            for item in claim.evidence:
                self.assertIn(item.quote, {passage.chunk_id: passage.text for passage in passages}[item.chunk_id])

    def test_only_the_rejected_claims_are_written_again(self):
        self.provider.overrides["summary"] = [_answer(
            ("The sample broke.", 2), ("There was a setup.", 1), ("It was blue.", 1), ("It was red.", 9), ("It sang.",),
            ("There was a method.", 2),
        )]
        self.provider.overrides["verification"] = [Verdict(1, 3, 4)]
        self.provider.overrides["repair"] = [
            "not JSON", "not JSON", "not JSON", _repair("It sang.", 7), _repair("The sample withstood 40 cycles.", 2),
            _repair("It was blue.", 1), _repair("There was a method.", 1),
        ]
        index = self.build()
        section = index.topics[0].sections[0]
        self.assertEqual([claim.text for claim in section.summary.claims],
                         ["There was a setup.", "There was a method.", "The sample withstood 40 cycles."])
        self.assertEqual(section.dropped_claims, 3)
        self.assertEqual(self.provider.events["summary"], 2)  # one for each topic
        repairs = self.provider.requests["repair"]
        # one claim at a time, with those that cite no sentence of the section, which the verifier was never asked about
        self.assertEqual([json.loads(_rejected(request))["text"] for request in repairs], [
            *["It was red."] * SETTINGS.max_attempts, "It sang.", "The sample broke.", "It was blue.",
            "There was a method.", "It sang.",
        ])
        # with the passages it cites, or all when it cites none
        self.assertEqual([len(_source(request.prompt)) for request in repairs], [2, 2, 2, 2, 1, 1, 1, 2])
        self.assertEqual(_source(repairs[4].prompt), [{"2": "The sample withstood 40 cycles."}])
        self.assertEqual(repairs[4].schema["properties"]["sentences"]["items"]["maximum"], 2)
        first, second = (_claims(request.prompt) for request in self.provider.requests["verification"][:2])
        self.assertNotIn("It was red.", [claim["text"] for claim in first.values()])
        # a claim that comes back as it was is not verified again; one with other sentences is
        self.assertEqual(second, {"1": {"text": "The sample withstood 40 cycles.", "sentences": [2]},
                                  "2": {"text": "There was a method.", "sentences": [1]}})
        self.assertEqual(TopicIndex.model_validate_json(index.model_dump_json()), index)

    def test_the_verifier_answers_for_every_claim_and_is_asked_again_otherwise(self):
        self.provider.overrides["verification"] = [
            '{"title_supported": true, "claims": {"1": true}}', '{"title_supported": true, "claims": {"2": true}}',
        ]
        section = self.build().topics[0].sections[0]
        self.assertEqual((len(section.summary.claims), section.dropped_claims), (2, 0))
        first, second, third = self.provider.requests["verification"][:3]
        self.assertEqual(first.schema["properties"]["claims"]["required"], ["1", "2"])
        for request in (second, third):
            self.assertIn("judge each claim once, under its number, from 1 to 2", request.prompt)

    def test_a_claim_rejected_on_every_attempt_is_dropped_and_the_others_stay(self):
        self.provider.overrides["summary"] = [_answer(
            ("There was a setup.", 1), ("The sample broke.", 2), ("The sample withstood 40 cycles.", 2),
        )]
        self.provider.overrides["verification"] = [Verdict(2), Verdict(1), Verdict(1)]
        self.provider.overrides["repair"] = [_repair("The sample bent.", 2), _repair("The sample sank.", 2)]
        section = self.build().topics[0].sections[0]
        self.assertEqual([claim.text for claim in section.summary.claims],
                         ["There was a setup.", "The sample withstood 40 cycles."])
        self.assertEqual(section.dropped_claims, 1)
        self.assertEqual(self.provider.events["repair"], SETTINGS.max_attempts - 1)

    def test_a_rejected_claim_the_verifier_accepts_alone_is_kept_as_it_is(self):
        self.provider.overrides["summary"] = [_answer(
            ("There was a setup.", 1), ("It withstood 40 cycles.", 2), ("The sample broke.", 2), ("It sang.",),
        )]
        self.provider.overrides["verification"] = [Verdict(1, 2, 3)]
        self.provider.overrides["recheck"] = [
            '{"established": true}', '{"established": true}', *["not JSON"] * SETTINGS.max_attempts,
        ]
        section = self.build().topics[0].sections[0]
        self.assertEqual([claim.text for claim in section.summary.claims],
                         ["There was a setup.", "It withstood 40 cycles."])
        self.assertEqual(section.dropped_claims, 2)
        rechecks = self.provider.requests["recheck"]
        self.assertEqual({request.model for request in rechecks}, {"verifier"})
        # each with the passage it cites, and never one that cites none
        self.assertIn('JSON:\n[{"2":"The sample withstood 40 cycles."}]\n\nClaim:\nIt withstood', rechecks[1].prompt)
        self.assertEqual(len(rechecks), 2 + SETTINGS.max_attempts)
        self.assertEqual([json.loads(_rejected(request))["text"] for request in self.provider.requests["repair"]],
                         ["It sang.", "The sample broke."])

    def test_a_repair_that_fails_keeps_what_was_verified(self):
        self.provider.overrides["summary"] = [_answer(
            ("There was a setup.", 1), ("The sample broke.", 2), ("The sample withstood 40 cycles.", 2),
        )]
        self.provider.overrides["verification"] = [Verdict(2)]
        self.provider.overrides["repair"] = ["not JSON"] * SETTINGS.max_attempts
        section = self.build().topics[0].sections[0]
        self.assertEqual([claim.text for claim in section.summary.claims],
                         ["There was a setup.", "The sample withstood 40 cycles."])
        self.assertEqual((section.dropped_claims, self.provider.events["repair"]), (1, SETTINGS.max_attempts))

    def test_the_passages_no_claim_cites_are_summarized_on_their_own(self):
        self.provider.overrides["summary"] = [
            _answer(("The sample withstood 40 cycles.", 2)),
            _answer(("There was a setup.", 1), ("It was blue.", 1), title="Another title"),
        ]
        self.provider.overrides["verification"] = [Verdict(), Verdict(2)]
        section = self.build().topics[0].sections[0]
        asked = self.provider.requests["summary"][1]
        self.assertEqual(_source(asked.prompt), [{"1": "Method and test setup."}])
        self.assertEqual(section.summary.title, "Endurance protocol")
        # in the order of the passages, each with the evidence of its own
        self.assertEqual([(claim.text, claim.evidence[0].chunk_id) for claim in section.summary.claims],
                         [("There was a setup.", " method "), ("The sample withstood 40 cycles.", "result")])
        self.assertEqual((section.dropped_claims, section.uncited_chunk_ids), (1, ()))
        self.assertEqual(self.provider.events["summary"], 3)  # the other topic's summary cites all its passages

    def test_a_sentence_of_a_later_uncited_passage_keeps_its_own_evidence(self):
        self.provider.overrides["summary"] = [
            _answer(("There was a setup.", 1)), _answer(("The sample withstood 40 cycles.", 1)),
        ]
        section = self.build().topics[0].sections[0]
        self.assertEqual([(claim.text, claim.evidence[0].quote) for claim in section.summary.claims], [
            ("There was a setup.", "Method and test setup."),
            ("The sample withstood 40 cycles.", "The sample withstood 40 cycles."),
        ])

    def test_a_claim_repeated_about_an_uncited_passage_keeps_its_first_evidence(self):
        self.provider.overrides["summary"] = [_answer(("It was tested.", 2)), _answer(("it was tested.", 1))]
        section = self.build().topics[0].sections[0]
        self.assertEqual([claim.evidence[0].chunk_id for claim in section.summary.claims], ["result"])
        self.assertEqual(section.uncited_chunk_ids, (" method ",))

    def test_a_passage_that_stays_uncited_is_named_and_the_section_stands(self):
        for failure in (["not JSON"] * SETTINGS.max_attempts, [_answer(("It was blue.", 1))]):
            with self.subTest(failure=failure[0]):
                self.provider = Provider()
                self.checkpoint = self.checkpoint.with_name(f"{len(failure)}.sqlite")
                self.provider.overrides["summary"] = [_answer(("The sample withstood 40 cycles.", 2)), *failure]
                self.provider.overrides["verification"] = [Verdict(), Verdict(1)]
                section = self.build().topics[0].sections[0]
                self.assertEqual([claim.text for claim in section.summary.claims], ["The sample withstood 40 cycles."])
                self.assertEqual(section.uncited_chunk_ids, (" method ",))

    def test_claims_are_verified_in_batches_that_fit_and_rejected_by_their_own_number(self):
        rows = [f"Row {i} of the table reports that batch {i} passed the endurance trial." for i in range(8)]
        passages = (Passage(chunk_id="t", text=" ".join(rows), embedding=(1, 0, 0)),)
        claims = [f"Batch {i} passed the endurance trial" + " of the table" * 6 for i in range(8)]
        self.provider.overrides["summary"] = [_answer(*((text, i + 1) for i, text in enumerate(claims)))]
        self.provider.overrides["verification"] = [Verdict(), Verdict(1)]
        settings = SETTINGS.model_copy(update={"context_window": 380, "max_output_tokens": 60})
        index = build_index(passages, document=DOCUMENT, settings=settings, runtime=self.provider.runtime(),
                            checkpoint=self.checkpoint)
        first, second = (_claims(request.prompt) for request in self.provider.requests["verification"][:2])
        held = len(first)
        self.assertTrue(0 < held < 8)
        self.assertEqual(second["1"]["text"], claims[held])
        self.assertEqual([claim.text for claim in index.topics[0].sections[0].summary.claims],
                         claims[:held] + claims[held + 1:])

    def test_a_section_without_a_verified_claim_is_marked_when_asked_and_stops_the_build_otherwise(self):
        self.provider.overrides["summary"] = [_answer(("Fifty cycles.", 2))]
        self.provider.overrides["verification"] = [Verdict(1)]
        index = self.build(MARK)
        marked = index.topics[0].sections[0]
        self.assertIsNone(index.topics[0].title)
        self.assertIsNone(marked.summary)
        self.assertEqual((marked.keywords, marked.dropped_claims), ((), 0))
        self.assertEqual(marked.unverified, "summary failed after 3 attempts: verification rejected every claim")
        self.assertEqual(index.topics[1].title, "Invoice aggregate")
        saved = TopicIndex.model_validate_json(index.model_dump_json())
        found = saved.search_summaries((1, 0, .3), embedding_model="encoder", limit=1, min_score=.5, rank="sections")
        self.assertEqual(found[0].topic.chunk_ids, (" method ", "result"))
        self.assertEqual(found[0].topic.summary, "")

        resumed = self.build(MARK)
        self.assertEqual(resumed.topics[0].sections[0].summary.title, "Endurance protocol")
        self.assertEqual(self.provider.events["summary"], 3)  # only the unverified one again
        self.build(MARK)
        self.assertEqual(self.provider.events["summary"], 3)

        self.provider.overrides["summary"] = [_answer(("Fifty cycles.", 2))]
        self.provider.overrides["verification"] = [Verdict(1)]
        self.checkpoint = self.checkpoint.with_name("strict.sqlite")
        with self.assertRaisesRegex(ValueError, "topic 1, section 1: summary failed after 3 attempts"):
            self.build()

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
        settings = SETTINGS.model_copy(update={"context_window": 290, "max_output_tokens": 45})
        index = build_index(
            passages, document=DOCUMENT, settings=settings, runtime=self.provider.runtime(), checkpoint=self.checkpoint,
        )
        self.assertEqual(len(index.topics), 1)
        self.assertGreater(len(index.topics[0].sections), 1)
        self.assertEqual(index.topics[0].chunk_ids, tuple(str(i) for i in range(5)))
        for requests in self.provider.requests.values():
            for request in requests:
                self.assertLessEqual(self.provider.count(request) + request.max_output_tokens, 290)

    def test_the_topic_title_comes_from_the_section_closest_in_direction_whatever_its_size(self):
        passages = (  # one long passage off the topic's direction makes a section alone, as a page of references does
            Passage(chunk_id="invoice", text="The invoice covers April. " + "source " * 20, embedding=(1, 0, .5)),
            Passage(chunk_id=" method ", text="Method and test setup.", embedding=(1, .6, 0)),
            Passage(chunk_id="result", text="The sample withstood 40 cycles.", embedding=(1, -.6, 0)),
        )
        settings = SETTINGS.model_copy(update={"max_topics": 1, "context_window": 404})
        index = build_index(passages, document=DOCUMENT, settings=settings, runtime=self.provider.runtime(),
                            checkpoint=self.checkpoint)
        topic = index.topics[0]
        self.assertEqual([section.chunk_ids for section in topic.sections], [("invoice",), (" method ", "result")])
        self.assertEqual(topic.title, "Endurance protocol")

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
