import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from semantic_chapters import group_passages

PROJECT = Path(__file__).resolve().parents[1]


class GroupPassagesTest(unittest.TestCase):
    def test_selects_two_interleaved_topics_and_keeps_source_order(self):
        actual = group_passages(
            ["north-1", "east-1", "north-2", "east-2"],
            [[1, .02], [.02, 1], [.98, .08], [.1, .96]], max_topics=4,
        )
        self.assertEqual(actual.groups, (("north-1", "north-2"), ("east-1", "east-2")))
        self.assertGreater(actual.silhouette, .9)
        self.assertEqual(actual.reassignments, ())

    def test_a_lone_outlying_passage_does_not_hold_the_cut_while_two_themes_stay_one_group(self):
        ids = [*(f"history-{n}" for n in range(4)), *(f"trade-{n}" for n in range(4)), "affiliations"]
        vectors = [
            [.5, .5, .2, 1.6], [1.6, .3, .6, .2], [2.1, .1, -.1, 0], [.5, 0, -.8, 0],
            [.6, 1.3, -.2, -1], [.3, 1.6, .1, 0], [.6, .6, -.6, -.4], [-.4, .9, -.7, -.4],
            [0, -.6, .5, .1],
        ]
        result = group_passages(ids, vectors, max_topics=3)
        self.assertEqual(result.groups, ((*ids[:4], "affiliations"), tuple(ids[4:8])))

    def test_size_limits_report_moved_members(self):
        ids = list("abcdef")
        vectors = [[1, 0], [1, .02], [1, .04], [1, .2], [.03, 1], [0, 1]]
        natural = group_passages(ids, vectors, max_topics=2)
        balanced = group_passages(ids, vectors, max_topics=2, min_size=3, max_size=3)
        self.assertEqual(natural.groups, (("a", "b", "c", "d"), ("e", "f")))
        self.assertEqual(balanced.groups, (("a", "b", "c"), ("d", "e", "f")))
        self.assertEqual(balanced.reassignments, (("d", 1, 2),))
        self.assertEqual(balanced.shared, (("d",), ()))

    def test_identical_embeddings_prefer_one_topic_on_ties(self):
        result = group_passages(list("abcd"), [[1, 0]] * 4, max_topics=4)
        self.assertEqual(result.groups, (tuple("abcd"),))
        self.assertEqual(result.silhouette, 0)

    def test_distant_passages_stay_apart_when_every_score_ties(self):
        self.assertEqual(group_passages(["a", "b"], [[1, 0], [0, 1]], max_topics=2).groups, (("a",), ("b",)))
        three = group_passages(list("abc"), [[1, 0, 0], [0, 1, 0], [0, 0, 1]], max_topics=3)
        self.assertEqual(three.groups, (("a",), ("b",), ("c",)))

    def test_a_passage_as_close_to_another_group_is_shared_with_it(self):
        vectors = [
            [-1.74, -1.34, -1.36], [-.35, -2.31, -.19], [-.96, .89, .96], [1.39, .77, -.05], [.86, 1.51, -.65],
            [.61, -.04, 1.44], [-.84, -.3, .36],
        ]
        result = group_passages(list("0123456"), vectors, max_topics=3)
        self.assertEqual(result.groups, (("0", "1"), ("2", "5", "6"), ("3", "4")))
        self.assertEqual(result.reassignments, ())
        self.assertEqual(result.shared, (("6",), (), ()))

    def test_large_and_small_vector_norms_preserve_cosine(self):
        result = group_passages(
            list("abcd"), [[1e300, 0], [1e-300, 0], [0, 1e300], [0, 1e-300]], max_topics=3,
        )
        self.assertEqual(result.groups, (("a", "b"), ("c", "d")))

    def test_feasible_fixed_sizes_preserve_every_passage(self):
        generator = np.random.default_rng(42)
        for size in range(8, 24, 4):
            ids = [str(i) for i in range(size)]
            capacity = size // 4
            result = group_passages(
                ids, generator.normal(size=(size, 12)), max_topics=4,
                min_size=capacity, max_size=capacity,
            )
            self.assertEqual([len(group) for group in result.groups], [capacity] * 4)
            self.assertCountEqual([item for group in result.groups for item in group], ids)

    def test_invalid_inputs_remain_explicit(self):
        cases = [
            (["a", "a"], [[1, 0], [0, 1]], 1, 1, "unique"),
            (["a", "b"], [[1, 0], [0, 1]], 1, 3, "cannot accommodate"),
            (["a", "b"], [[0, 0], [0, 1]], 1, 1, "zero embeddings"),
            (["a", "b"], [[np.nan, 0], [0, 1]], 1, 1, "finite"),
            (["a", "b"], [[1, 0]], 1, 1, "one embedding"),
            (["a", "b"], [["1", "0"], ["0", "1"]], 1, 1, "real numbers"),
        ]
        for ids, embeddings, count, minimum, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                group_passages(ids, embeddings, max_topics=count, min_size=minimum)

    def test_group_command_prints_topics(self):
        result = subprocess.run(
            [sys.executable, "-m", "semantic_chapters", "group", str(PROJECT / "examples" / "passages.json")],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(json.loads(result.stdout)["topics"], [
            ["test-method", "test-results"], ["billing-period", "billing-total"],
        ])
