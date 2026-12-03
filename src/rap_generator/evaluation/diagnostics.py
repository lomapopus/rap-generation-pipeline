"""Measure each verse while preserving input order and attempt identifiers."""

import json

from .rhyme import STRESS_SOURCE, rhyme_score, stress_lexicon
from ..runs import read_candidates, sha256, write_json, write_manifest


def evaluate(source, out, cache, *, lexicon=None):
    rows = read_candidates(source)
    source_manifest = source / "manifest.json"
    manifest = json.loads(source_manifest.read_text(encoding="utf-8"))
    low, high = manifest.get("config", {}).get("line_range", (8, 12))
    out.mkdir(parents=True)
    stress_source = "built-in synthetic examples"
    if lexicon is None:
        cache.mkdir(parents=True, exist_ok=True)
        text = [row["text"] for row in rows if row["status"] == "ok" and row["text"].strip()]
        lexicon = stress_lexicon(text, cache) if text else {}
        stress_source = STRESS_SOURCE
    valid = evaluated = 0
    details = out / "diagnostics.jsonl"
    with details.open("w", encoding="utf-8") as stream:
        for row in rows:
            diagnostic = dict(row)
            if row["status"] == "ok":
                lines = sum(bool(line.strip()) for line in row["text"].splitlines())
                diagnostic.update(lines=lines, within_line_range=low <= lines <= high,
                                  rhyme=rhyme_score(row["text"], lexicon))
                valid += diagnostic["within_line_range"]
                evaluated += 1
            print(json.dumps(diagnostic, ensure_ascii=False), file=stream)
    write_json(out / "summary.json", dict(attempts=len(rows), evaluated=evaluated, valid_length=valid,
                                         failed=len(rows) - evaluated))
    write_manifest(out, "evaluation", [details.name, "summary.json"],
                   generation_manifest_sha256=sha256(source_manifest), line_range=[low, high],
                   stress_source=stress_source)
