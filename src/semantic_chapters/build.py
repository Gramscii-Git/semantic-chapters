"""Build verified topic summaries and checkpoint completed work."""

import hashlib
import json
from collections.abc import Callable, Iterable, Iterator, Sequence
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Annotated

import numpy as np
from pydantic import Field, StrictBool, StrictInt, TypeAdapter

from .checkpoint import Checkpoint, open_checkpoint
from .clustering import Grouping, group_passages, unit_vectors
from .generation import (
    VERIFYING,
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
    Count,
    Document,
    GroundedSummary,
    IndexSettings,
    Keyword,
    Passage,
    Reassignment,
    Record,
    Section,
    Text,
    Topic,
    TopicIndex,
    encode_vector,
)
from .sentences import Numbered, numbered

STAGE_FORMAT = 6  # what a saved stage holds: raise it when a stage of this version could mislead another
# the settings a saved stage depends on; the others say how hard to try, how to pack and what to do on failure, and may
# change between the runs of one checkpoint
STAGE_SETTINGS = frozenset({"keyword_limit", "chunks_per_keyword", "min_quote_length", "claim_embeddings"})
EMBED_BATCH = 32  # texts sent to the embedder in one request
CITED = 6  # sentences a claim may cite: one that needs more is not a single claim
SHOWN = 120  # characters of a rejected title that a feedback shows


class _KeywordResponse(Record):
    keywords: Annotated[tuple[Text, ...], Field(min_length=1)]


class _TitleResponse(Record):
    title: Text


class _CitedClaim(Record):
    """A claim as the model writes it. The JSON schema asks for one to CITED sentences the section has; an answer that
    breaks this is still read, so that one claim without a citation does not lose the others."""

    text: Text
    sentences: tuple[StrictInt, ...]


class _Draft(Record):
    title: Text
    claims: Annotated[tuple[_CitedClaim, ...], Field(min_length=1)]


class _Verified(Record):
    summary: GroundedSummary
    dropped_claims: Count


class _Verdict(Record):
    """Whether the passages establish the title and each claim, under its number. A list of the unsupported numbers is
    shorter, but a small model runs on with it: 14, 15, 16 and so on, past claims it would accept one by one."""

    title_supported: StrictBool
    claims: dict[str, StrictBool]


class _Recheck(Record):
    established: StrictBool


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _shown(text: str) -> str:
    return json.dumps(text if len(text) <= SHOWN else text[:SHOWN].rstrip() + "...", ensure_ascii=False)


def _citing(schema: dict, sentences: int) -> dict:
    """The schema of an answer whose claims cite sentences numbered up to `sentences`."""
    limited = deepcopy(schema)
    claim = limited["$defs"]["_CitedClaim"] if "$defs" in limited else limited
    claim["properties"]["sentences"].update(
        minItems=1, maxItems=CITED, items={"type": "integer", "minimum": 1, "maximum": sentences},
    )
    return limited


def _judging(schema: dict, claims: dict[str, _CitedClaim]) -> dict:
    """The schema of a verdict that answers for each of the claims, none left out."""
    limited = deepcopy(schema)
    limited["properties"]["claims"] = {
        "type": "object", "properties": {number: {"type": "boolean"} for number in claims}, "required": list(claims),
        "additionalProperties": False,
    }
    return limited


def _numbered(claims: Sequence[_CitedClaim]) -> dict[str, _CitedClaim]:
    return {str(number): claim for number, claim in enumerate(claims, start=1)}


def _distinct(terms: Sequence[str], limit: int) -> tuple[str, ...]:
    """The first `limit` terms that differ when case is ignored."""
    unique: dict[str, str] = {}
    for term in terms:
        unique.setdefault(term.casefold(), term)
    return tuple(unique.values())[:limit]


def _new(claims: Iterable[_CitedClaim], seen: set[_CitedClaim]) -> list[_CitedClaim]:
    """The claims not seen before, which are from now on: one written again as it was would be rejected again."""
    fresh = []
    for claim in claims:
        if (key := _CitedClaim(text=claim.text.casefold(), sentences=claim.sentences)) not in seen:
            seen.add(key)
            fresh.append(claim)
    return fresh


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
            "repair": load_prompt("chapter_repair.md", common | {"passages_json", "claim_json"}),
            "keywords": load_prompt("chapter_keywords.md", common | {"summary_json", "keyword_limit"}),
            "title": load_prompt("chapter_title.md", common | {"summary_json"}),
            "verification": load_prompt("verify_summary.md", common | {"title_json", "claims_json", "passages_json"}),
            "recheck": load_prompt(
                "recheck_claim.md", {"source_language", "output_language", "passages_json", "claim"},
            ),
        }
        self.schemas = {
            "summary": _Draft.model_json_schema(),
            "repair": _CitedClaim.model_json_schema(),
            "keywords": _KeywordResponse.model_json_schema(),
            "title": _TitleResponse.model_json_schema(),
            "verification": _Verdict.model_json_schema(),
            "recheck": _Recheck.model_json_schema(),
        }
        self.schemas["keywords"]["properties"]["keywords"]["maxItems"] = settings.keyword_limit

    def request(
        self, task: str, feedback: str, *, schema: dict | None = None, **fields: str | int,
    ) -> GenerationRequest:
        model = self.models["verification_model" if task in VERIFYING else "generation_model"]
        return GenerationRequest(
            model=model, task=task, prompt=self.prompts[task].format(**self.context, feedback=feedback, **fields),
            schema=schema or self.schemas[task], max_output_tokens=self.settings.max_output_tokens,
        )

    def summary(self, source: Numbered, feedback: str) -> GenerationRequest:
        return self.request(
            "summary", feedback, passages_json=source.as_json,
            schema=_citing(self.schemas["summary"], len(source.places)),
        )

    def repair(self, source: Numbered, rejected: _CitedClaim, feedback: str) -> GenerationRequest:
        """One claim for each request, with the passages it cites, or all when it cites none: a small model given
        several claims, or more text than they need, writes the passages again in place of the claims."""
        return self.request(
            "repair", feedback, passages_json=source.around(rejected.sentences), claim_json=rejected.model_dump_json(),
            schema=_citing(self.schemas["repair"], len(source.places)),
        )

    def verification(
        self, source: Numbered, title: str, claims: Sequence[_CitedClaim], feedback: str,
    ) -> GenerationRequest:
        asked = _numbered(claims)
        return self.request(
            "verification", feedback, passages_json=source.as_json, title_json=_json(title),
            claims_json=_json({number: claim.model_dump() for number, claim in asked.items()}),
            schema=_judging(self.schemas["verification"], asked),
        )


    def recheck(self, source: Numbered, claim: _CitedClaim, feedback: str) -> GenerationRequest:
        return self.request("recheck", feedback, passages_json=source.around(claim.sentences), claim=claim.text)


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
        """Whether the section's requests fit: the verification also holds what the summary answered."""
        source, answer = self.numbered(ids), self.settings.max_output_tokens
        return all(fits(self.runtime, request, self.settings.context_window, reserve=reserve) for request, reserve in (
            (self.requests.summary(source, ""), 0), (self.requests.verification(source, "", (), ""), answer),
        ))

    def numbered(self, ids: tuple[str, ...]) -> Numbered:
        return numbered([self.passages[item] for item in ids], self.settings.min_quote_length)

    def section(self, key: str, ids: tuple[str, ...], saved: Checkpoint) -> Section:
        try:
            verified = saved.remember(f"{key}:verified", _Verified, lambda: self.summarize(ids))
        except ModelOutputError as error:
            if self.settings.unverified == "stop":
                raise
            mean = np.mean([self.vectors[item] for item in ids], axis=0)  # what finds a section without a summary
            return Section(
                summary=None, unverified=str(error), embedding=tuple(unit_vectors([mean], 1)[0]), chunk_ids=ids,
                keywords=(),
            )
        draft = verified.summary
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
            dropped_claims=verified.dropped_claims,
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

    def summarize(self, ids: tuple[str, ...]) -> _Verified:
        """The title and claims the verifier accepts. The passages none of these claims cites are then summarized on
        their own, once, and the claims accepted there are added: when there are none, the section stands without."""
        source = self.numbered(ids)
        title, title_supported, kept, written = self.accepted(source)
        if missing := source.uncited([number for claim in kept for number in claim.sentences]):
            own = self.numbered(missing)
            try:
                _, _, added, more = self.accepted(own)
            except ModelOutputError:
                pass  # the index still names these passages: Section.uncited_chunk_ids
            else:
                kept += [claim.model_copy(update={"sentences": source.renumbered(own, claim.sentences)})
                         for claim in added]
                written += more
        first = {}
        for claim in kept:  # of equal texts the first stays, with the passage it cites
            first.setdefault(claim.text.casefold(), claim)
        kept = list(first.values())
        kept.sort(key=lambda claim: source.known(claim.sentences))  # as the passages stand
        if not title_supported:
            title = self.retitle(source, title, kept)
        return _Verified(
            summary=GroundedSummary(title=title, claims=tuple(
                Claim(text=claim.text, evidence=source.evidence(claim.sentences)) for claim in kept
            )),
            dropped_claims=max(0, written - len(kept)),
        )

    def accepted(self, source: Numbered) -> tuple[str, bool | None, list[_CitedClaim], int]:
        """The title written for these passages and whether the verifier accepts it; the claims it accepts; and how
        many were written. Only the claims it rejects are written again, and those it still rejects after
        `max_attempts` are left out: ModelOutputError only when none is accepted."""
        draft = checked_output(self.runtime, self.settings, partial(self.requests.summary, source), _Draft)
        written = _new(draft.claims, seen := set())
        title_supported, kept, rejected = self.sift(source, draft.title, written)
        for _ in range(self.settings.max_attempts - 1):
            again = _new(filter(None, (self.repair(source, claim) for claim in rejected)), seen)
            if not again:
                break
            try:
                title, accepted, rejected = self.sift(source, draft.title, again)
            except ModelOutputError:  # what was verified before stays
                break
            title_supported = title if title_supported is None else title_supported
            kept += accepted
        if not kept:
            raise ModelOutputError(
                f"summary failed after {self.settings.max_attempts} attempts: verification rejected every claim"
            )
        return draft.title, title_supported, kept, len(written)

    def repair(self, source: Numbered, rejected: _CitedClaim) -> _CitedClaim | None:
        """The claim written again, None when that fails or does not fit: it is then left out, and the others stay."""
        try:
            return checked_output(
                self.runtime, self.settings, partial(self.requests.repair, source, rejected), _CitedClaim,
            )
        except (ModelOutputError, InputBudgetError):
            return None

    def sift(
        self, source: Numbered, title: str, claims: Sequence[_CitedClaim],
    ) -> tuple[bool | None, list[_CitedClaim], list[_CitedClaim]]:
        """Whether the verifier accepts the title, None when it was not asked; the claims it accepts, together with
        others or alone; and those it rejects both times, or that cite no sentence of the section."""
        cited = [claim for claim in claims if source.known(claim.sentences)]
        kept, rejected = [], [claim for claim in claims if not source.known(claim.sentences)]
        title_supported = None
        while cited:
            size = self.verifiable(source, title, cited)
            if not size:  # it is alone too long for a request
                rejected.append(cited.pop(0))
                continue
            verdict = self.verify(source, title, cited[:size])
            title_supported = verdict.title_supported and title_supported is not False
            for number, claim in _numbered(cited[:size]).items():
                (kept if verdict.claims[number] or self.established(source, claim) else rejected).append(claim)
            cited = cited[size:]
        return title_supported, kept, rejected

    def established(self, source: Numbered, claim: _CitedClaim) -> bool:
        """Whether the passages a rejected claim cites establish it, asked about that claim alone: a small model that
        judges a title and many claims at once rejects true ones, at times all of them."""
        try:
            return checked_output(
                self.runtime, self.settings, partial(self.requests.recheck, source, claim), _Recheck,
            ).established
        except ModelOutputError:
            return False

    def retitle(self, source: Numbered, rejected: str, claims: Sequence[_CitedClaim]) -> str:
        """A title written from the verified claims, which the verifier accepts with as many of them as one request
        holds. When it accepts none, the shortest of the claims: a verified statement is never lost for its title."""
        texts = _json([claim.text for claim in claims])

        def check(answer: _TitleResponse) -> None:
            size = self.verifiable(source, answer.title, claims)  # a longer title leaves room for fewer
            if not size:
                raise ModelOutputError(f"the title {_shown(answer.title)} exceeds the verification budget; shorten it")
            if not self.verify(source, answer.title, claims[:size]).title_supported:
                raise ModelOutputError(f"verification rejected the title {_shown(answer.title)}")

        try:
            return checked_output(
                self.runtime, self.settings, partial(self.requests.request, "title", summary_json=texts),
                _TitleResponse, check, feedback=f"verification rejected the title {_shown(rejected)}",
            ).title
        except ModelOutputError:
            return min((claim.text for claim in claims), key=len)

    def verifiable(self, source: Numbered, title: str, claims: Sequence[_CitedClaim]) -> int:
        """How many of the first claims one verification request holds under this title."""
        return _longest(claims, lambda run: self.fits(self.requests.verification(source, title, run, "")))

    def verify(self, source: Numbered, title: str, claims: Sequence[_CitedClaim]) -> _Verdict:
        def check(verdict: _Verdict) -> None:
            if verdict.claims.keys() != _numbered(claims).keys():
                raise ModelOutputError(f"judge each claim once, under its number, from 1 to {len(claims)}")

        return checked_output(
            self.runtime, self.settings, partial(self.requests.verification, source, title, claims), _Verdict, check,
        )

    def fits(self, request: GenerationRequest) -> bool:
        return fits(self.runtime, request, self.settings.context_window)
