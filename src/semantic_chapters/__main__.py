"""Read passage embeddings from a JSON file and print chapter membership."""

import argparse
import json
from pathlib import Path

from . import group_passages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="path to a JSON document with chapter settings and passages")
    args = parser.parse_args()
    try:
        request = json.loads(args.input.read_text(encoding="utf-8"))
        passages = request["passages"]
        chapters = group_passages(
            [passage["id"] for passage in passages],
            [passage["embedding"] for passage in passages],
            chapter_count=request["chapter_count"],
            min_size=request["min_size"],
            max_size=request["max_size"],
        )
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(json.dumps({"chapters": chapters}, ensure_ascii=False))


if __name__ == "__main__":
    main()
