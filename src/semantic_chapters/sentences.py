"""Number a section's sentences, so that a model cites them by number and a quote is copied from the passage."""

import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from .index import Evidence, Passage

LONGEST = 400  # characters of a numbered sentence: a longer one is cut where it pauses, so that a quote stays precise
_END = re.compile(
    r"""[.!?\u2026]+["'\u2019\u201d\u00bb)\]]*(?=\s+\S)"""  # a full stop with its closing marks, then a space
    r"|[\u3002\uff01\uff1f]+[\u300d\u300f\u201d\uff09]*"  # Chinese and Japanese put no space after theirs
    r"|(?=\n[^\S\n]*\n)|(?=\n\s*(?:[-*\u2022]|\d{1,3}\.|\w{1,3}\))\s)"  # a blank line, or the next item of a list
)
_PAUSES = tuple(map(re.compile, (r"\n", r"[;:\uff1b]\s*", r"[,\uff0c\u3001]\s*", r"\s")))  # the best first
_ABBREVIATION = re.compile(  # what a full stop follows without ending a sentence: an initial, U.S., e.g., and titles
    r"(?:^|[\s(\[\"'\u2018\u2019\u201c\u00ab])(?:[^\W\d_]|(?:[^\W\d_]\.)+[^\W\d_]|dr|mr|mrs|ms|st|jr|sr|prof|no|nos|vs"
    r"|al|cf|pp|vol|fig|figg|art|artt|sec|ca|approx|sig|sigg|dott|avv|ing|mons|cfr|pag|cap|lett|sen|gen|col|lt)\.\Z",
    re.IGNORECASE,
)


def spans(text: str, shortest: int) -> list[tuple[int, int]]:
    """Where each sentence of the text begins and ends. Together they hold every character but the spaces around
    them. One shorter than `shortest` is joined to the next, and a cut in the wrong place costs little: sentences
    cited together come back as one quote."""
    found: list[tuple[int, int]] = []
    start = 0
    for end in [*(match.end() for match in _END.finditer(text) if _ends(text, match)), len(text)]:
        begin, stop = _trimmed(text, start, end)
        if stop - begin >= shortest or (end == len(text) and begin < stop):
            found.extend(_cut(text, begin, stop, shortest))
            start = end
    if len(found) > 1 and found[-1][1] - found[-1][0] < shortest:
        last = found.pop()
        found[-1] = found[-1][0], last[1]
    return found


def _ends(text: str, match: re.Match) -> bool:
    if not match[0].startswith("."):
        return True
    following = text[match.end():].lstrip()[:1]
    return not following.islower() and not _ABBREVIATION.search(text[max(match.start() - 12, 0):match.start() + 1])


def _trimmed(text: str, start: int, end: int) -> tuple[int, int]:
    piece = text[start:end]
    return start + len(piece) - len(piece.lstrip()), end - (len(piece) - len(piece.rstrip()))


def _cut(text: str, begin: int, stop: int, shortest: int) -> Iterator[tuple[int, int]]:
    """The sentence whole, or in parts of at most LONGEST characters that end at its last pause, none too short."""
    while stop - begin > max(LONGEST, 2 * shortest):
        low, high = begin + max(shortest, LONGEST // 4), min(begin + LONGEST, stop - shortest)
        pauses = ([match.end() for match in pause.finditer(text, low, high)] for pause in _PAUSES)
        end = next((ends[-1] for ends in pauses if ends), high)
        yield _trimmed(text, begin, end)
        begin = _trimmed(text, end, stop)[0]
    yield begin, stop


@dataclass(frozen=True)
class Numbered:
    """The passages of a section with their sentences numbered from 1, across the passages."""

    passages: dict[str, Passage]
    places: tuple[tuple[str, int, int], ...]  # the passage of each sentence, and where the sentence lies in it

    @property
    def as_json(self) -> str:
        return self.around(())

    def around(self, numbers: Sequence[int]) -> str:
        """One object for each passage that holds one of these sentences, or for all when none does. Its keys are the
        numbers of its sentences; line breaks are shown as spaces."""
        wanted = {self.places[number - 1][0] for number in self.known(numbers)} or self.passages.keys()
        shown: dict[str, dict[str, str]] = {}
        for number, (chunk_id, start, end) in enumerate(self.places, start=1):
            if chunk_id in wanted:
                text = self.passages[chunk_id].text[start:end]
                shown.setdefault(chunk_id, {})[str(number)] = " ".join(text.split())
        return json.dumps(list(shown.values()), ensure_ascii=False, separators=(",", ":"))

    def known(self, numbers: Sequence[int]) -> tuple[int, ...]:
        """The numbers some sentence has, each once and in order."""
        return tuple(sorted({number for number in numbers if 1 <= number <= len(self.places)}))

    def uncited(self, numbers: Sequence[int]) -> tuple[str, ...]:
        """The passages that hold none of these sentences, in order."""
        cited = {self.places[number - 1][0] for number in self.known(numbers)}
        return tuple(chunk_id for chunk_id in self.passages if chunk_id not in cited)

    def renumbered(self, part: "Numbered", numbers: Sequence[int]) -> tuple[int, ...]:
        """The numbers these sentences of `part`, which holds some of the same passages, have here."""
        return tuple(self.places.index(part.places[number - 1]) + 1 for number in part.known(numbers))

    def evidence(self, numbers: Sequence[int]) -> tuple[Evidence, ...]:
        """The cited sentences as they stand in their passages, those that follow one another as one quote. A number
        no sentence has is passed over."""
        runs: list[list[int]] = []
        for number in self.known(numbers):
            if runs and number == runs[-1][-1] + 1 and self.places[number - 1][0] == self.places[number - 2][0]:
                runs[-1].append(number)
            else:
                runs.append([number])
        quotes = []
        for run in runs:
            chunk_id, start, _ = self.places[run[0] - 1]
            quotes.append(Evidence(
                chunk_id=chunk_id, quote=self.passages[chunk_id].text[start:self.places[run[-1] - 1][2]],
            ))
        return tuple(quotes)


def numbered(passages: Sequence[Passage], shortest: int) -> Numbered:
    return Numbered({item.chunk_id: item for item in passages}, tuple(
        (item.chunk_id, start, end) for item in passages for start, end in spans(item.text, shortest)
    ))
