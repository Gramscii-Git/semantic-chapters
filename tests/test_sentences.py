import unittest

from semantic_chapters import Passage
from semantic_chapters.sentences import LONGEST, numbered, spans


class SentenceTest(unittest.TestCase):
    def split(self, text: str, shortest: int = 16) -> list[str]:
        return [text[start:end] for start, end in spans(text, shortest)]

    def test_sentences_end_where_a_reader_would_end_them(self):
        for text, expected in (
            ("The sample held. It was then bent! Was it whole? No crack was found.",
             ["The sample held.", "It was then bent!", "Was it whole? No crack was found."]),
            ("Il sig. Rossi, ai sensi dell'art. 5, ha pagato 3.500 euro. Poi \u00e8 uscito dalla sala.",
             ["Il sig. Rossi, ai sensi dell'art. 5, ha pagato 3.500 euro.", "Poi \u00e8 uscito dalla sala."]),
            ("The U.S. Army and J. Smith et al. agreed (see Fig. 3). Later they did not.",
             ["The U.S. Army and J. Smith et al. agreed (see Fig. 3).", "Later they did not."]),
            ('He said "the sample held." The report agrees with him.',
             ['He said "the sample held."', "The report agrees with him."]),
            ("Its growth was 3.5% in 2019. approx. half of it came from trade.",
             ["Its growth was 3.5% in 2019. approx. half of it came from trade."]),
            ("Results of the trial\n- five patients improved\n- three patients did not\n\nA second trial began.",
             ["Results of the trial", "- five patients improved", "- three patients did not", "A second trial began."]),
            ("Le imprese devono:\na) essere attive da due anni;\nb) avere meno di 50 addetti;\niii) essere in regola.",
             ["Le imprese devono:", "a) essere attive da due anni;", "b) avere meno di 50 addetti;",
              "iii) essere in regola."]),
            ("A line broken\nby its page goes on.", ["A line broken\nby its page goes on."]),
            ("\u6837\u54c1\u7ecf\u53d7\u4e86\u56db\u5341\u6b21\u5faa\u73af\u3002\u7ed3\u679c\u826f\u597d\uff01",
             ["\u6837\u54c1\u7ecf\u53d7\u4e86\u56db\u5341\u6b21\u5faa\u73af\u3002",
              "\u7ed3\u679c\u826f\u597d\uff01"]),
        ):
            with self.subTest(text=text):
                self.assertEqual(self.split(text, 4 if text[0] > "\u3000" else 16), expected)

    def test_every_character_is_held_and_no_sentence_is_too_short_or_too_long(self):
        words = " ".join(f"word{i}" for i in range(400))
        for text in (words, "x" * 2500, words.replace("9 ", "9; "), "Yes. " * 90, "  Short.\n", words + ". No."):
            with self.subTest(text=text[:30]):
                parts = self.split(text)
                self.assertEqual("".join("".join(parts).split()), "".join(text.split()))
                self.assertTrue(all(len(part) <= LONGEST + 16 for part in parts))
                self.assertTrue(len(parts) == 1 or all(len(part) >= 16 for part in parts))
        self.assertTrue(all(part.endswith(";") for part in self.split(words.replace("9 ", "9; "))[:-1]))

    def test_cited_sentences_come_back_as_they_stand(self):
        source = numbered([
            Passage(chunk_id="a", embedding=(1,),
                    text="The first sentence.\n\nThe second sentence. The third sentence."),
            Passage(chunk_id="b", text="The fourth sentence.", embedding=(1,)),
        ], 16)
        quotes = [(item.chunk_id, item.quote) for item in source.evidence([4, 3, 1, 1, 99, 0, -2])]
        self.assertEqual(quotes, [
            ("a", "The first sentence."), ("a", "The third sentence."), ("b", "The fourth sentence."),
        ])
        self.assertEqual(source.evidence([1, 2])[0].quote, "The first sentence.\n\nThe second sentence.")
        self.assertEqual(source.evidence([]), ())
