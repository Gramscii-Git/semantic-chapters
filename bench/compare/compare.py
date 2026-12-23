"""Build small documents with the installed version of the package on a local llama-server, and log every request.

    python compare.py build  --label 0.6.1 --out results
    python compare.py build  --label 0.7 --out results
    python compare.py verify --label 0.7 --out results
    python compare.py repair --label 0.7 --out results
    python compare.py report --out results
"""

import argparse
import json
import re
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
GROUPS = [str(first) for first in range(0, 72, 6)] + ["notice"]  # three passages of the article from each, and a notice


def passages_of(group: str) -> tuple[list[dict], str, str]:
    if group == "notice":
        return json.loads((HERE / "notice.json").read_text("utf-8"))["passages"], "Italian", "public notice"
    article = json.loads((HERE.parent / "italy/build.json").read_text("utf-8"))["passages"]
    return article[int(group):int(group) + 3], "English", "encyclopedia article"


def post(url: str, body: dict) -> dict:
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=3000) as answer:
        return json.load(answer)


def runtime_of(url: str):
    from semantic_chapters.endpoints import RuntimeSettings, http_runtime

    model = {"model": "qwen3.5-9b", "api": "llama.cpp", "url": f"{url}/v1/chat/completions",
             "tokenize_url": f"{url}/tokenize"}
    writer = {**model, "sampling": {"temperature": 0, "seed": 0}, "chat_template_kwargs": {"enable_thinking": False},
              "timeout": 3000, "retries": 0}
    return http_runtime(RuntimeSettings.model_validate(
        {"generation": writer, "verification": writer, "embeddings": model},
    ), context_window=8192)


def build(arguments, group: str) -> None:
    from semantic_chapters import Document, IndexSettings, Passage, build_index
    from semantic_chapters.generation import ModelOutputError

    out = arguments.out / f"build-{arguments.label}-{group}.json"
    if out.exists():
        return
    runtime, log = runtime_of(arguments.url), []

    def generate(request):
        row = {"task": request.task, "in": runtime.count_input_tokens(request), "prompt": request.prompt}
        log.append(row)
        start = time.time()
        try:
            row["answer"] = runtime.generate(request)
        except ModelOutputError as error:
            row["error"] = str(error)[:300]
            raise
        finally:
            row["seconds"] = round(time.time() - start, 1)
        row["out"] = len(post(f"{arguments.url}/tokenize", {"content": row["answer"]})["tokens"])
        return row["answer"]

    found, language, category = passages_of(group)
    start = time.time()
    with tempfile.TemporaryDirectory() as folder:
        index = build_index(
            [Passage(chunk_id=item["chunk_id"], text=item["text"], embedding=(1.0, .01 * number))
             for number, item in enumerate(found)],
            document=Document(document_id=group, source_language=language, output_language=language,
                              document_category=category),
            settings=IndexSettings(
                max_topics=1, keyword_limit=5, chunks_per_keyword=2, max_attempts=3, context_window=8192,
                max_output_tokens=2048, embedding_context_window=2048, unverified="mark",
            ),
            # the vectors play no part in what is compared
            runtime=replace(runtime, generate=generate, embed=lambda texts: [[1.0, .1 * (len(text) % 7)]
                                                                              for text in texts],
                            embed_queries=None, count_embedding_tokens=lambda text: len(text) // 4),
            checkpoint=Path(folder) / "checkpoint",
        )
    out.write_text(json.dumps({
        "label": arguments.label, "version": version("gramscii-semantic-chapters"), "group": group,
        "seconds": round(time.time() - start), "index": json.loads(index.model_dump_json()), "log": log,
    }, ensure_ascii=False), "utf-8")
    print("built", arguments.label, group, round(time.time() - start), "s", flush=True)


def ask(arguments, group: str) -> None:
    """Ask the verifier about claims of which some were altered, as claims.json says, or have the altered ones written
    again and ask it about those."""
    from semantic_chapters import Document, IndexSettings, Passage
    from semantic_chapters.build import _CitedClaim, _Requests
    from semantic_chapters.sentences import numbered

    out = arguments.out / f"{arguments.action}-{arguments.label}-{group}.json"
    case = json.loads((HERE / "claims.json").read_text("utf-8")).get(group)
    if out.exists() or not case:
        return
    found, language, category = passages_of(group)
    runtime = runtime_of(arguments.url)
    requests = _Requests(
        Document(document_id=group, source_language=language, output_language=language, document_category=category),
        IndexSettings(max_topics=1, keyword_limit=5, chunks_per_keyword=2, max_attempts=3, context_window=8192,
                      max_output_tokens=2048, embedding_context_window=2048), runtime,
    )
    source = numbered([Passage(chunk_id=item["chunk_id"], text=item["text"], embedding=(1,)) for item in found], 16)
    claims, saved = [_CitedClaim(text=claim["text"], sentences=claim["sentences"]) for claim in case["claims"]
                     if arguments.action == "verify" or claim["altered"]], {}
    if arguments.action == "repair":
        saved["asked"] = [claim.model_dump() for claim in claims]
        saved["written"] = list(json.loads(runtime.generate(requests.repair(source, claims, "")))["claims"].values())
        claims = [_CitedClaim.model_validate_json(json.dumps(claim)) for claim in saved["written"]]
    saved["answer"] = json.loads(runtime.generate(requests.verification(source, case["title"], claims, "")))["claims"]
    out.write_text(json.dumps({"label": arguments.label, "group": group, **saved}, ensure_ascii=False), "utf-8")
    print("done", arguments.action, arguments.label, group, flush=True)


LEANING = re.compile(  # a claim that is not understood alone
    r"^(this|these|those|it|they|he|she|his|her|its|their|however|finally|although|another|the country|"
    r"quest[oaei]|tal[ei]|ess[oaei])\b", re.IGNORECASE,
)


def report(arguments) -> None:
    built, cases = {}, json.loads((HERE / "claims.json").read_text("utf-8"))
    for path in sorted(arguments.out.glob("build-*.json")):
        saved = json.loads(path.read_text("utf-8"))
        built.setdefault(saved["label"], {})[saved["group"]] = saved
    common = set.intersection(*(set(groups) for groups in built.values())) if built else set()
    print(f"{len(common)} groups built by every version")
    for label, groups in built.items():
        total = dict.fromkeys(("sections", "verified", "claims", "dropped", "leaning", "copied", "sentences", "cited",
                               "passages", "uncited", "requests", "read", "written"), 0)
        for group in common:
            saved, texts = groups[group], {item["chunk_id"]: item["text"] for item in passages_of(group)[0]}
            source = " ".join(" ".join(text.split()) for text in texts.values()).casefold()
            for section in saved["index"]["topics"][0]["sections"]:
                claims = section["summary"]["claims"] if section["summary"] else []
                quoted = {item["chunk_id"] for claim in claims for item in claim["evidence"]}
                total["sections"] += 1
                total["verified"] += bool(claims)
                total["claims"] += len(claims)
                total["dropped"] += section.get("dropped_claims", 0)
                total["leaning"] += sum(bool(LEANING.match(claim["text"])) for claim in claims)
                total["copied"] += sum(claim["text"].casefold().rstrip(". ") in source for claim in claims)
                total["passages"] += len(section["chunk_ids"])
                total["uncited"] += len(set(section["chunk_ids"]) - quoted)
                total["sentences"] += sum(len(re.findall(r"[.!?](?:\s|$)", texts[item])) for item in texts)
                total["cited"] += len({(item["chunk_id"], item["quote"]) for claim in claims
                                       for item in claim["evidence"]})
            total["requests"] += len(saved["log"])
            total["read"] += sum(row["in"] for row in saved["log"])
            total["written"] += sum(row.get("out", 2048) for row in saved["log"])  # a cut answer reached the limit
        print(label, json.dumps(total))
    for label in sorted({path.name.split("-", 1)[1].rsplit("-", 1)[0] for path in arguments.out.glob("verify-*.json")}):
        altered = refused = true = lost = 0
        for path in arguments.out.glob(f"verify-{label}-*.json"):
            saved = json.loads(path.read_text("utf-8"))
            for number, claim in enumerate(cases[saved["group"]]["claims"], start=1):
                supported = saved["answer"][str(number)]
                altered, refused = altered + claim["altered"], refused + (claim["altered"] and not supported)
                true, lost = true + (not claim["altered"]), lost + (not claim["altered"] and not supported)
        print(f"verifier {label}: altered claims refused {refused} of {altered}, true claims refused {lost} of {true}")
    repaired = [json.loads(path.read_text("utf-8")) for path in sorted(arguments.out.glob("repair-*.json"))]
    if repaired:
        # a true sentence on something else is accepted too: a claim written again rests on a sentence the first cited
        rows = [row for saved in repaired
                for row in zip(saved["asked"], saved["written"], saved["answer"].values(), strict=True)]
        same = [accepted and not {*asked["sentences"]}.isdisjoint(written["sentences"])
                for asked, written, accepted in rows]
        print(f"repair: {sum(same)} of {len(same)} altered claims written again on the same sentence and accepted")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("build", "verify", "repair", "report"))
    parser.add_argument("--label", default="")
    parser.add_argument("--prompt", type=Path, help="a summary prompt to try in place of the package's")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--url", default="http://127.0.0.1:18080")
    parser.add_argument("--parallel", type=int, default=4)
    chosen = parser.parse_args()
    chosen.out.mkdir(parents=True, exist_ok=True)
    if chosen.action == "report":
        report(chosen)
    else:
        if chosen.prompt:
            import semantic_chapters.build as package

            own, text = package.load_prompt, chosen.prompt.read_text("utf-8")
            package.load_prompt = lambda name, values: text if name == "chapter_summary.md" else own(name, values)
        with ThreadPoolExecutor(chosen.parallel) as pool:
            list(pool.map(lambda group: (build if chosen.action == "build" else ask)(chosen, group), GROUPS))
