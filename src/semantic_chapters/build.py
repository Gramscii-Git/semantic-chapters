"""Build verified topic summaries and checkpoint completed work."""

import hashlib
import json
import re
import unicodedata
from collections.abc import Callable, Iterator, Sequence
from functools import partial
from pathlib import Path
from typing import Annotated

import numpy as np
from pydantic import Field, StrictBool, TypeAdapter

from .checkpoint import Checkpoint, open_checkpoint
from .clustering import Grouping, group_passages, unit_vectors
from .generation import (
    GenerationRequest,
    InputBudgetError,
    ModelOutputError,
    Runtime,
    checked_output,
    fits,
    load_prompt,
)
from .index import (
    Claim,
    Document,
    GroundedSummary,
    IndexSettings,
    Keyword,
    Passage,
    Positive,
    Reassignment,
    Record,
    Section,
    Text,
    Topic,
    TopicIndex,
    encode_vector,
)

_HYPHENATION = re.compile(r"-[^\S\n]*\n\s*(?=(\d)?)")  # a hyphen that ends a line, and the digit after it if any
_SET_APART = re.compile(r"-\s+(?=\d)")  # a minus sign or a range's dash with spaces before its digit
_WORD_HYPHEN = re.compile(r"-(?!\d)")  # a hyphen or dash, unless it is a minus sign or joins a digit
# a dash that parts two phrases, where a quote may begin or end: an em dash, a doubled hyphen, an en dash that no digit
# follows, or a dash with spaces before a digit, such as a list's bullet
_PARTING = re.compile(r"[\u2014\u2015]|-{2,}|[\u2012\u2013](?!\s*\d)|[-\u2010-\u2013\u2212][^\S\n]+(?=\d)")
_NUMBER_BEFORE = re.compile(r"(?:\d[.,]?|-)\Z")  # what comes before a digit that does not begin its number
_NUMBER_AFTER = re.compile(r"[-.,]?\d")  # what comes after a digit that does not end its number
STAGE_FORMAT = 3  # what a saved stage holds: raise it when a stage of this version could mislead another
# the settings a saved stage depends on; the others say how hard to try, how to pack and what to do on failure, and may
# change between the runs of one checkpoint
STAGE_SETTINGS = frozenset({"keyword_limit", "chunks_per_keyword", "min_quote_length", "claim_embeddings"})
EMBED_BATCH = 32  # texts sent to the embedder in one request
NAMED_CLAIMS, NAMED_LENGTH = 5, 120  # how many failed claims a feedback names, and the characters it shows of each


class _KeywordResponse(Record):
    keywords: Annotated[tuple[Text, ...], Field(min_length=1)]


class _TitleResponse(Record):
    title: Text


class _Verdict(Record):
    title_supported: StrictBool
    unsupported_claims: tuple[Positive, ...]


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _comparable(text: str) -> str:
    """Text as a quote and its chunk are compared: in Unicode compatibility form, every quotation mark as ", every
    hyphen, dash and minus sign as -, without invisible formatting characters, without the line break that follows a
    hyphen, without the hyphens and dashes not followed by a digit, and each other run of whitespace as one space. So
    a PDF's "cognitive\u00adonly" or "identi-\nfied" match what a reader writes, while "-5%" stays apart from "5%"."""
    marks = []
    for char in unicodedata.normalize("NFKC", text):
        kind = unicodedata.category(char)
        if kind == "Pd" or char in "\u00ad\u2212":  # the soft hyphen is a visible hyphen in much extracted text
            marks.append("-")
        elif kind != "Cf":
            marks.append('"' if kind in ("Pi", "Pf") or char in "'\"" else char)
    joined = _HYPHENATION.sub(lambda line_end: "-" if line_end[1] else "", "".join(marks))
    return " ".join(_WORD_HYPHEN.sub("", _SET_APART.sub("-", joined)).split())


def _one_word(before: str, after: str) -> bool:
    """Whether two neighbouring characters are letters of one word. Only letters that have a case tell: Chinese or
    Thai is written without spaces, and Arabic joins a conjunction to its word. A capital after a small letter begins
    another word, as in a heading that lost its line break."""
    return all(char.lower() != char.upper() for char in (before, after)) and not (before.islower() and after.isupper())


def _bounded(quote: str, source: str) -> bool:
    """Whether the quote occurs in the source, both comparable, where it cuts neither a word nor a number."""
    start = source.find(quote)
    while start >= 0:
        before, after = source[max(start - 2, 0):start], source[start + len(quote):][:2]
        if not (
            _one_word(before[-1:], quote[0]) or _one_word(quote[-1], after[:1])
            or (quote[0].isdecimal() and _NUMBER_BEFORE.search(before))
            or (quote[-1].isdecimal() and _NUMBER_AFTER.match(after))
        ):
            return True
        start = source.find(quote, start + 1)
    return False


def _whole(quote: str, source: str) -> bool:
    """Whether a quote its source holds begins and ends with whole words and numbers: "5% of patients" is not what
    "15% of patients" says, nor "effective" what "ineffective" says. Comparable text joins the words around a dash, so
    the two are also read with a space for each dash that parts phrases."""
    readings = [(quote, source), tuple(
        _PARTING.sub(" ", unicodedata.normalize("NFKC", text)) for text in (quote, source)
    )]
    return any(_bounded(_comparable(part), _comparable(text)) for part, text in readings)


def _shown(text: str) -> str:
    return json.dumps(text if len(text) <= NAMED_LENGTH else text[:NAMED_LENGTH].rstrip() + "...", ensure_ascii=False)


def _named(numbers: list[int], claims: Sequence[Claim]) -> tuple[str, bool]:
    """The claims of these numbers, each once with the start of its text, and whether they are several: the answer
    they belong to is not in the next request, so a number alone would name nothing."""
    unique = list(dict.fromkeys(numbers))
    names = [f"{number} ({_shown(claims[number - 1].text)})" for number in unique[:NAMED_CLAIMS]]
    more = f" and {len(unique) - NAMED_CLAIMS} more" if len(unique) > NAMED_CLAIMS else ""
    return f"{'claim' if len(unique) == 1 else 'claims'} {', '.join(names)}{more}", len(unique) > 1


def _numbered(numbers: list[int], claims: Sequence[Claim], one: str, many: str) -> str:
    """One problem of the named claims: `one` speaks of a single claim, `many` of several."""
    names, several = _named(numbers, claims)
    return f"{names} {many if several else one}"


def _distinct(terms: Sequence[str], limit: int) -> tuple[str, ...]:
    """The first `limit` terms that differ when case is ignored."""
    unique: dict[str, str] = {}
    for term in terms:
        unique.setdefault(term.casefold(), term)
    return tuple(unique.values())[:limit]


def _longest(items: Sequence, fits: Callable[[Sequence], bool]) -> int:
    """The length of the longest prefix of `items` that fits, 0 when none does. A longer prefix never takes fewer
    tokens, so the length doubles until a prefix does not fit and is then halved toward the last that did: a batch of
    n items costs about 2 log2(n) token counts instead of n."""
    if not items or not fits(items[:1]):
        return 0
    good, bad = 1, None
    while bad is None and good < len(items):
        trial = min(2 * good, len(items))
        if fits(items[:trial]):
            good = trial
        else:
            bad = trial
    while bad is not None and bad - good > 1:
        middle = (good + bad) // 2
        if fits(items[:middle]):
            good = middle
        else:
            bad = middle
    return good


def _embeddable(runtime: Runtime, window: int, text: str) -> bool:
    count = runtime.count_embedding_tokens(text)
    if type(count) is not int or count < 0:
        raise ValueError("the embedding tokenizer must return a nonnegative integer")
    return count <= window


def _cut(runtime: Runtime, window: int, line: str) -> tuple[str, str]:
    """The longest start of a line that the embedder can read, and the rest: ended at a space when the line has one
    early enough, else inside a word, as text written without spaces needs."""
    fits = partial(_embeddable, runtime, window)
    words = line.split()
    size = _longest(words, lambda run: fits(" ".join(run)))
    if size:
        return " ".join(words[:size]), " ".join(words[size:])
    size = _longest(line, fits)
    if not size:
        raise InputBudgetError("the configured embedding context holds no character of the summary")
    return line[:size], line[size:].strip()


def claim_vectors(claims: Sequence[Claim], runtime: Runtime, window: int) -> tuple[str, ...]:
    """Each claim's text as an encoded unit vector, in order; a text the embedder cannot read whole is embedded up to
    its cut. A claim is searched alone, so it is embedded alone."""
    texts = [claim.text if _embeddable(runtime, window, claim.text) else _cut(runtime, window, claim.text)[0]
             for claim in claims]
    vectors = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start:start + EMBED_BATCH]
        vectors.extend(encode_vector(vector) for vector in unit_vectors(runtime.embed(batch), len(batch)))
    return tuple(vectors)


def embed_claims(index: TopicIndex, runtime: Runtime, *, embedding_context_window: int) -> TopicIndex:
    """The index with a vector for each claim of its verified sections, which an index built before 0.6.0, or with
    claim_embeddings false, lacks. Only the embedder is called; vectors already there are computed again."""
    if TypeAdapter(Text).validate_python(runtime.embedding_model) != index.embedding_model:
        raise ValueError("runtime and index must use the same embedding model")
    if runtime.embedding_space != index.embedding_space:
        raise ValueError("runtime and index must write texts for the embedder the same way")
    payload = index.model_dump()
    for topic, saved in zip(payload["topics"], index.topics, strict=True):
        for section, kept in zip(topic["sections"], saved.sections, strict=True):
            section["claim_embeddings"] = claim_vectors(
                kept.summary.claims, runtime, embedding_context_window,
            ) if kept.summary else None
    return TopicIndex.model_validate(payload)


class _Requests:
    def __init__(self, document: Document, settings: IndexSettings, runtime: Runtime):
        self.context = document.model_dump(exclude={"document_id"})
        self.settings = settings
        self.models = {
            field: TypeAdapter(Text).validate_python(getattr(runtime, field))
            for field in ("generation_model", "verification_model", "embedding_model")
        }
        common = set(self.context) | {"feedback"}
        self.prompts = {
            "summary": load_prompt("chapter_summary.md", common | {"passages_json"}),
            "keywords": load_prompt("chapter_keywords.md", common | {"summary_json", "keyword_limit"}),
            "title": load_prompt("chapter_title.md", common | {"summary_json"}),
            "verification": load_prompt("verify_summary.md", common | {"summary_json", "passages_json"}),
        }
        self.schemas = {
            "summary": GroundedSummary.model_json_schema(),
            "keywords": _KeywordResponse.model_json_schema(),
            "title": _TitleResponse.model_json_schema(),
            "verification": _Verdict.model_json_schema(),
        }
        self.schemas["keywords"]["properties"]["keywords"]["maxItems"] = settings.keyword_limit

    def request(self, task: str, feedback: str, **fields: str | int) -> GenerationRequest:
        model = self.models["verification_model" if task == "verification" else "generation_model"]
        return GenerationRequest(
            model=model, task=task, prompt=self.prompts[task].format(**self.context, feedback=feedback, **fields),
            schema=self.schemas[task], max_output_tokens=self.settings.max_output_tokens,
        )


def build_index(
    passages: Sequence[Passage],
    *,
    document: Document,
    settings: IndexSettings,
    runtime: Runtime,
    checkpoint: Path,
) -> TopicIndex:
    """Group and verify passages, preserving completed topics across invocations."""
    requests = _Requests(document, settings, runtime)
    builder = _IndexBuild(passages, settings, runtime, requests)
    manifest = {
        "format": STAGE_FORMAT,
        "document": document.model_dump(),
        "settings": settings.model_dump(include=set(STAGE_SETTINGS)),
        "models": {**requests.models, "embedding_space": runtime.embedding_space},
        "prompts": requests.prompts,
        "schemas": requests.schemas,
        "groups": builder.grouping.groups,
        "passages": [item.model_dump() for item in passages],
    }
    with open_checkpoint(checkpoint, manifest) as saved:
        topics = tuple(
            saved.remember(
                f"topic:{number}", Topic, partial(builder.topic, number, ids, saved),
                keep=lambda topic: all(section.summary for section in topic.sections),
            )
            for number, ids in enumerate(builder.grouping.groups, start=1)
        )
    return TopicIndex(
        document=document, embedding_model=requests.models["embedding_model"],
        generation_model=requests.models["generation_model"], verification_model=requests.models["verification_model"],
        silhouette=builder.grouping.silhouette, topics=topics, embedding_space=runtime.embedding_space,
        reassignments=tuple(
            Reassignment(chunk_id=item, from_topic=before, to_topic=after)
            for item, before, after in builder.grouping.reassignments
        ),
    )


class _IndexBuild:
    def __init__(self, passages, settings: IndexSettings, runtime: Runtime, requests: _Requests):
        self.settings, self.runtime, self.requests = settings, runtime, requests
        ids = [item.chunk_id for item in passages]
        embeddings = [item.embedding for item in passages]
        self.grouping: Grouping = group_passages(
            ids, embeddings, max_topics=settings.max_topics,
            min_size=settings.min_size, max_size=settings.max_size,
        )
        self.passages = dict(zip(ids, passages, strict=True))
        self.vectors = dict(zip(ids, unit_vectors(embeddings, len(ids)), strict=True))

    def topic(self, number: int, ids: tuple[str, ...], saved: Checkpoint) -> Topic:
        batches = list(self.batches(ids))
        sections = []
        for batch, members in enumerate(batches, start=1):
            members_key = hashlib.sha256(_json(members).encode()).hexdigest()
            key = f"topic:{number}:section:{batch}:{members_key}"
            try:
                sections.append(saved.remember(
                key, Section, partial(self.section, key, members, saved), keep=lambda section: bool(section.summary),
            ))
            except (ModelOutputError, InputBudgetError) as error:
                raise type(error)(f"topic {number}, section {batch}: {error}") from error
        centroid = np.mean([self.vectors[item] for item in ids], axis=0)
        verified = [section for section in sections if section.summary]

        def closeness(section: Section) -> float:
            """The cosine of the section's mean with the topic's: a section of one passage has no head start."""
            mean = np.mean([self.vectors[item] for item in section.chunk_ids], axis=0)
            return float(mean @ centroid / np.linalg.norm(mean))

        representative = max(verified, key=closeness, default=None)
        title = representative.summary.title if representative else None
        return Topic(
            number=number, title=title, chunk_ids=ids, sections=tuple(sections),
            shared_chunk_ids=self.grouping.shared[number - 1],
        )

    def batches(self, ids: tuple[str, ...]) -> Iterator[tuple[str, ...]]:
        rest = ids
        while rest:
            size = _longest(rest, self.batch_fits)
            if not size:
                raise InputBudgetError(f"source chunk {rest[0]!r} cannot fit; split it before indexing")
            yield rest[:size]
            rest = rest[size:]

    def batch_fits(self, ids: tuple[str, ...]) -> bool:
        passages = self.source_json(ids)
        summary = self.requests.request("summary", "", passages_json=passages)
        verification = self.requests.request("verification", "", passages_json=passages, summary_json="")
        return fits(self.runtime, summary, self.settings.context_window) and fits(
            self.runtime, verification, self.settings.context_window, reserve=self.settings.max_output_tokens,
        )

    def source_json(self, ids: tuple[str, ...]) -> str:
        return _json([{"chunk_id": item, "text": self.passages[item].text} for item in ids])

    def section(self, key: str, ids: tuple[str, ...], saved: Checkpoint) -> Section:
        passages = self.source_json(ids)
        try:
            draft = saved.remember(
                f"{key}:verified", GroundedSummary,
                lambda: checked_output(
                    self.runtime, self.settings,
                    lambda feedback: self.requests.request("summary", feedback, passages_json=passages),
                    GroundedSummary, lambda value: self.verify(value, ids, passages),
                ),
            )
        except ModelOutputError as error:
            if self.settings.unverified == "stop":
                raise
            mean = np.mean([self.vectors[item] for item in ids], axis=0)  # what finds a section without a summary
            return Section(
                summary=None, unverified=str(error), embedding=tuple(unit_vectors([mean], 1)[0]), chunk_ids=ids,
                keywords=(),
            )
        summary_json = _json({"title": draft.title, "claims": [claim.text for claim in draft.claims]})
        terms = _distinct(saved.remember(
            f"{key}:keywords", _KeywordResponse,
            lambda: checked_output(
                self.runtime, self.settings, lambda feedback: self.requests.request(
                    "keywords", feedback, summary_json=summary_json, keyword_limit=self.settings.keyword_limit,
                ),
                _KeywordResponse,
            ),
        ).keywords, self.settings.keyword_limit)
        if not all(map(self.embeddable, terms)):
            raise InputBudgetError("a keyword exceeds the configured embedding context")
        pieces = self.pieces([draft.title, *(claim.text for claim in draft.claims), *terms])
        # a keyword finds its chunks as a question would, so it is embedded as a query
        embed_terms = self.runtime.embed_queries or self.runtime.embed
        embedded = np.vstack([
            unit_vectors(self.runtime.embed(pieces), len(pieces)), unit_vectors(embed_terms(list(terms)), len(terms)),
        ])
        chunk_vectors = np.asarray([self.vectors[item] for item in ids])
        if embedded.shape[1] != chunk_vectors.shape[1]:
            raise ValueError("summary, keyword, and source embeddings must share one dimension")
        whole = embedded[0] if len(pieces) == 1 else unit_vectors(
            [np.average(embedded[:len(pieces)], axis=0, weights=[len(piece) for piece in pieces])], 1,
        )[0]
        keywords = []
        for term, vector in zip(terms, embedded[len(pieces):], strict=True):
            scores = chunk_vectors @ vector
            top = np.argsort(-scores, kind="stable")[:self.settings.chunks_per_keyword]
            keywords.append(Keyword(text=term, chunk_ids=tuple(ids[index] for index in top)))
        claims = claim_vectors(
            draft.claims, self.runtime, self.settings.embedding_context_window,
        ) if self.settings.claim_embeddings else None
        return Section(
            summary=draft, embedding=tuple(whole), chunk_ids=ids, keywords=tuple(keywords), claim_embeddings=claims,
        )

    def embeddable(self, text: str) -> bool:
        return _embeddable(self.runtime, self.settings.embedding_context_window, text)

    def pieces(self, lines: list[str]) -> list[str]:
        """The lines as one text when the embedder can read it, else as runs of whole lines it can read, each the
        longest that fits; a line too long alone is cut."""
        if self.embeddable("\n".join(lines)):
            return ["\n".join(lines)]
        pieces, rest = [], lines
        while rest:
            size = _longest(rest, lambda run: self.embeddable("\n".join(run)))
            if size:
                pieces.append("\n".join(rest[:size]))
                rest = rest[size:]
            else:
                start, end = self.cut(rest[0])
                pieces.append(start)
                rest = [*([end] if end else []), *rest[1:]]
        return pieces

    def cut(self, line: str) -> tuple[str, str]:
        return _cut(self.runtime, self.settings.embedding_context_window, line)

    def verify(self, summary: GroundedSummary, ids: tuple[str, ...], passages: str) -> GroundedSummary | None:
        """Nothing when the summary passes; the summary under a new title when the verifier rejected only its title.
        Otherwise ModelOutputError, which has the summary written again."""
        member_ids, shortest = set(ids), self.settings.min_quote_length
        unquoted, cut, short = [], [], []
        for number, claim in enumerate(summary.claims, start=1):
            for evidence in claim.evidence:
                quote = _comparable(evidence.quote)
                if not quote or evidence.chunk_id not in member_ids:  # nothing left to find, or no chunk to find it in
                    unquoted.append(number)
                    continue
                text = self.passages[evidence.chunk_id].text
                source = _comparable(text)
                if quote not in source:
                    unquoted.append(number)
                elif not _whole(evidence.quote, text):
                    cut.append(number)
                elif len(quote) < shortest and quote != source:
                    short.append(number)
        problems = [
            *([_numbered(unquoted, summary.claims, "requires a verbatim quote from its cited source chunk",
                         "require verbatim quotes from their cited source chunks")] if unquoted else []),
            *([_numbered(cut, summary.claims, "requires a quote that begins and ends with a whole word or number",
                         "require quotes that begin and end with a whole word or number")] if cut else []),
            *([_numbered(short, summary.claims,
                         f"requires a quote of at least {shortest} characters, or its whole chunk",
                         f"require quotes of at least {shortest} characters, or their whole chunks")] if short else []),
        ]
        if problems:
            raise ModelOutputError("; ".join(problems))

        claims, checked, title_supported, unsupported = summary.claims, 0, True, []
        while claims:
            size = self.verifiable(summary.title, claims, passages)
            if not size:
                raise ModelOutputError("a claim and its evidence exceed the verification budget; shorten them")
            verdict = self.verify_batch(summary.title, claims[:size], passages)
            title_supported = title_supported and verdict.title_supported
            unsupported += [checked + index for index in verdict.unsupported_claims]
            checked, claims = checked + size, claims[size:]
        rejected = [
            *([f"the title {_shown(summary.title)}"] if not title_supported else []),
            *([_numbered(unsupported, summary.claims, "as unsupported by its evidence",
                         "as unsupported by their evidence")] if unsupported else []),
        ]
        if rejected and not unsupported:  # the verified claims are kept, and only the title is written again
            return self.retitle(summary, passages, f"verification rejected {rejected[0]}")
        if rejected:
            raise ModelOutputError(f"verification rejected {' and '.join(rejected)}")
        return None

    def retitle(self, summary: GroundedSummary, passages: str, feedback: str) -> GroundedSummary:
        """The summary under a title written from its verified claims, which the verifier accepts with as many of the
        claims as one request holds."""
        claims_json = _json([claim.text for claim in summary.claims])

        def check(answer: _TitleResponse) -> None:
            size = self.verifiable(answer.title, summary.claims, passages)  # a longer title leaves room for fewer
            if not size:
                raise ModelOutputError(f"the title {_shown(answer.title)} exceeds the verification budget; shorten it")
            if not self.verify_batch(answer.title, summary.claims[:size], passages).title_supported:
                raise ModelOutputError(f"verification rejected the title {_shown(answer.title)}")

        title = checked_output(
            self.runtime, self.settings,
            lambda shown: self.requests.request("title", shown, summary_json=claims_json),
            _TitleResponse, check, feedback=feedback,
        ).title
        return GroundedSummary(title=title, claims=summary.claims)

    def verifiable(self, title: str, claims: Sequence[Claim], passages: str) -> int:
        """How many of the first claims one verification request holds under this title."""
        return _longest(claims, lambda run: fits(
            self.runtime, self.verification_request(title, tuple(run), passages, ""), self.settings.context_window,
        ))

    def verification_request(
        self, title: str, claims: tuple[Claim, ...], passages: str, feedback: str,
    ) -> GenerationRequest:
        candidate = GroundedSummary(title=title, claims=claims)
        return self.requests.request(
            "verification", feedback, summary_json=candidate.model_dump_json(), passages_json=passages,
        )

    def verify_batch(self, title: str, claims: tuple[Claim, ...], passages: str) -> _Verdict:
        def check_indices(verdict: _Verdict) -> None:
            indices = verdict.unsupported_claims
            if len(set(indices)) != len(indices) or any(index > len(claims) for index in indices):
                raise ModelOutputError("return unique one-based claim indices from the candidate")

        return checked_output(
            self.runtime, self.settings,
            lambda feedback: self.verification_request(title, claims, passages, feedback),
            _Verdict, check_indices,
        )
