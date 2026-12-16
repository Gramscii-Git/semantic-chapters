import json
import subprocess
import sys
import unittest
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1] / "bench" / "italy"


@unittest.skipUnless(BENCH.is_dir(), "the bench is in the repository, not in the package")
class BenchTest(unittest.TestCase):
    def evaluate(self, questions: str, queries: str) -> dict:
        result = subprocess.run(
            [sys.executable, "-m", "semantic_chapters", "evaluate", str(BENCH / "topics.json"),
             str(BENCH / questions), "--query-embeddings", str(BENCH / queries),
             "--passages", str(BENCH / "build.json")],
            check=True, capture_output=True, text=True,
        )
        return json.loads(result.stdout)["methods"]

    def test_the_published_numbers_come_out_of_the_published_files(self):
        methods = self.evaluate("questions.json", "queries.json")
        self.assertEqual(methods["topics_by_section"],
                         {"hit@1": .88, "hit@3": .99, "mrr": .9358, "chunks_in_first": 10.53, "holds_most": .88})
        self.assertEqual(methods["topics_by_claim"],
                         {"hit@1": .97, "hit@3": 1.0, "mrr": .985, "chunks_in_first": 10.66, "holds_most": .97})
        self.assertEqual(methods["topics_by_both"],
                         {"hit@1": .98, "hit@3": 1.0, "mrr": .99, "chunks_in_first": 10.65, "holds_most": .98})
        self.assertEqual(methods["claims"], {"hit@1": .92, "hit@3": .97, "mrr": .9482, "chunks_in_first": 1.0})
        self.assertEqual(methods["passages"], {"hit@1": .95, "hit@3": 1.0, "mrr": .9717, "chunks_in_first": 1.0})

    def test_the_published_numbers_on_themes_come_out_of_the_published_files(self):
        methods = self.evaluate("themes.json", "themes-queries.json")
        self.assertEqual(
            {name: methods[name]["holds_most"] for name in ("topics_by_section", "topics_by_claim", "topics_by_both")},
            {"topics_by_section": .8667, "topics_by_claim": .6667, "topics_by_both": .8333},
        )
