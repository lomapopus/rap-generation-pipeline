"""Independent entry points for the two stages."""

import argparse
import json
from pathlib import Path
import tomllib

from .runs import read_candidates, sha256, write_json, write_manifest


def evaluate_run(config, source, out, score_rows, stress_source):
    from .evaluation.selection import select_candidates

    rows = read_candidates(source)
    generation_manifest = sha256(source / "manifest.json")
    out.mkdir(parents=True)
    encoder = score_rows(rows)
    with (out / "scored.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)
    candidates = [{key: value for key, value in row.items() if key not in ("attempt_id", "status", "error")}
                  for row in rows]
    selected = select_candidates(candidates, artist_weight=config["artist_weight"],
                                 rhyme_weight=config["rhyme_weight"], stress_source=stress_source)
    write_json(out / "selected.json", selected)
    write_json(out / "candidates.json", candidates)
    write_json(out / "summary.json", {**{key: selected[key] for key in
                                        ("total_candidates", "valid_candidates", "scored_candidates")},
                                     "failed_candidates": sum(row["status"] == "failed" for row in rows)})
    write_manifest(out, "evaluation", ["scored.jsonl", "selected.json", "candidates.json", "summary.json"],
                   generation_manifest_sha256=generation_manifest, config=config, encoder=encoder,
                   stress_source=stress_source)


def evaluate(config, source, classifier, out, cache):
    from .evaluation.classifier import score_candidates
    from .evaluation.rhyme import STRESS_SOURCE

    cache.mkdir(parents=True, exist_ok=True)
    evaluate_run(config, source, out, lambda rows: score_candidates(rows, classifier, cache, config), STRESS_SOURCE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate", help="Generate all configured attempts")
    gen.add_argument("--adapter", type=Path, required=True)
    score = commands.add_parser("evaluate", help="Score and select from saved attempts")
    score.add_argument("--input", type=Path, required=True)
    score.add_argument("--classifier", type=Path, required=True)
    for command in (gen, score):
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--cache", type=Path, required=True)
    demo = commands.add_parser("demo", help="Run the offline pipeline on original sample verses")
    demo.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "demo":
        from .demo import run_demo

        run_demo(args.out)
        return 0
    with args.config.open("rb") as stream:
        config = tomllib.load(stream)
    if args.command == "generate":
        from .generation.llama_cpp import generate

        return int(bool(generate(config, args.adapter, args.out, args.cache)))
    evaluate(config, args.input, args.classifier, args.out, args.cache)
    return 0
