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
        self.assertEqual(methods["topics"], {"hit@1": .88, "hit@3": .99, "mrr": .9358, "chunks_in_first": 10.53})
        self.assertEqual(methods["claims"], {"hit@1": .92, "hit@3": .97, "mrr": .9482, "chunks_in_first": 1.0})
        self.assertEqual(
            methods["topics_by_claim"], {"hit@1": .97, "hit@3": 1.0, "mrr": .985, "chunks_in_first": 10.66},
        )
        self.assertEqual(methods["passages"], {"hit@1": .95, "hit@3": 1.0, "mrr": .9717, "chunks_in_first": 1.0})
