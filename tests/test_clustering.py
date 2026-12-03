import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from semantic_chapters import group_passages

PROJECT = Path(__file__).resolve().parents[1]


class GroupPassagesTest(unittest.TestCase):
    def test_interleaved_topics_keep_source_order(self):
        actual = group_passages(
            ["north-1", "east-1", "north-2", "east-2"],
            [[1, 0.02], [0.02, 1], [0.98, 0.08], [0.10, 0.96]],
            chapter_count=2, min_size=1, max_size=3,
        )
        self.assertEqual(actual, [["north-1", "north-2"], ["east-1", "east-2"]])

    def test_size_limits_move_best_matching_passage(self):
        actual = group_passages(
            ["a", "b", "c", "d", "e", "f"],
            [[1, 0.00], [1, 0.02], [1, 0.04], [1, 0.20], [0.03, 1], [0, 1]],
            chapter_count=2, min_size=3, max_size=3,
        )
        self.assertEqual(actual, [["a", "b", "c"], ["d", "e", "f"]])

    def test_equal_embeddings_still_produce_exact_group_count(self):
        ids = list("abcdefghi")
        embeddings = [[1, 0]] * len(ids)
        first = group_passages(ids, embeddings, chapter_count=3, min_size=3, max_size=3)
        second = group_passages(ids, embeddings, chapter_count=3, min_size=3, max_size=3)
        self.assertEqual(first, second)
        self.assertEqual([len(group) for group in first], [3, 3, 3])
        self.assertCountEqual([item for group in first for item in group], ids)

    def test_small_and_large_vector_magnitudes_preserve_cosine(self):
        actual = group_passages(
            list("abcd"), [[1e300, 0], [1e-300, 0], [0, 1e300], [0, 1e-300]],
            chapter_count=2, min_size=2, max_size=2,
        )
        self.assertEqual(actual, [["a", "b"], ["c", "d"]])

    def test_limits_and_membership_across_multiple_document_sizes(self):
        rng = np.random.default_rng(42)
        for size in range(8, 24):
            ids = [str(i) for i in range(size)]
            with self.subTest(size=size):
                groups = group_passages(
                    ids, rng.normal(size=(size, 12)),
                    chapter_count=4, min_size=2, max_size=6,
                )
                self.assertEqual(len(groups), 4)
                self.assertTrue(all(2 <= len(group) <= 6 for group in groups))
                self.assertCountEqual([item for group in groups for item in group], ids)
                for group in groups:
                    self.assertEqual(sorted(group, key=int), group)

    def test_one_chapter_and_one_passage_per_chapter(self):
        ids = ["a", "b"]
        vectors = [[1], [2]]
        self.assertEqual(group_passages(ids, vectors, chapter_count=1, min_size=2, max_size=2), [ids])
        self.assertEqual(group_passages(ids, vectors, chapter_count=2, min_size=1, max_size=1), [["a"], ["b"]])

    def test_invalid_inputs_are_explicit_errors(self):
        cases = [
            (["a", "a"], [[1, 0], [0, 1]], 1, "unique"),
            (["a", "b"], [[1, 0], [0, 1]], 3, "cannot accommodate"),
            (["a", "b"], [[0, 0], [0, 1]], 1, "zero embeddings"),
            (["a", "b"], [[np.nan, 0], [0, 1]], 1, "finite"),
            (["a", "b"], [[1, 0]], 1, "one embedding"),
            (["a", "b"], [["1", "0"], ["0", "1"]], 1, "real numbers"),
        ]
        for ids, embeddings, count, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                group_passages(ids, embeddings, chapter_count=count, min_size=1, max_size=3)


class CommandTest(unittest.TestCase):
    def run_package(self, path: Path) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "semantic_chapters", str(path)],
            check=False, capture_output=True, text=True,
        )

    def test_example_produces_json(self):
        result = self.run_package(PROJECT / "examples" / "passages.json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            json.loads(result.stdout),
            {"chapters": [["test-method", "test-results"], ["billing-period", "billing-total"]]},
        )

    def test_missing_settings_fail_without_partial_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "incomplete.json"
            path.write_text('{"passages": []}', encoding="utf-8")
            result = self.run_package(path)
        self.assertEqual(result.returncode, 2)
        self.assertIn("chapter_count", result.stderr)
        self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
