import json
import subprocess
import sys
import unittest
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1] / "bench" / "italy"


@unittest.skipUnless(BENCH.is_dir(), "the bench is in the repository, not in the package")
class BenchTest(unittest.TestCase):
    def test_the_published_numbers_come_out_of_the_published_files(self):
        result = subprocess.run(
            [sys.executable, "-m", "semantic_chapters", "evaluate", str(BENCH / "topics.json"),
             str(BENCH / "questions.json"), "--query-embeddings", str(BENCH / "queries.json"),
             "--passages", str(BENCH / "build.json")],
            check=True, capture_output=True, text=True,
        )
        methods = json.loads(result.stdout)["methods"]
        self.assertEqual(methods["topics"], {"hit@1": .7692, "hit@3": 1.0, "mrr": .8782, "chunks_in_first": 10.5})
        self.assertEqual(methods["claims"], {"hit@1": .9231, "hit@3": .9615, "mrr": .9438, "chunks_in_first": 1.0})
        self.assertEqual(
            methods["topics_by_claim"], {"hit@1": .9231, "hit@3": 1.0, "mrr": .9615, "chunks_in_first": 10.6923},
        )
        self.assertEqual(methods["passages"], {"hit@1": .8846, "hit@3": 1.0, "mrr": .9359, "chunks_in_first": 1.0})
