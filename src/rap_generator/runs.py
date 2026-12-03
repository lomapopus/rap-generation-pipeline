"""File contract between generation and evaluation."""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_sha256(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{path}: SHA-256 {actual}, ожидался {expected}")
    return actual


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_candidates(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["format"] != "rap-generation-v1":
        raise ValueError("Неподдерживаемый формат генерации")
    path = directory / "candidates.jsonl"
    verify_sha256(path, manifest["files"][path.name])
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != manifest["attempts"] or len({row["attempt_id"] for row in rows}) != len(rows):
        raise ValueError("Число или идентификаторы попыток не совпадают с манифестом")
    return rows


def write_manifest(directory, stage, files, **metadata):
    path = directory / "manifest.json"
    temporary = path.with_suffix(".tmp")
    write_json(temporary, {
        "format": f"rap-{stage}-v1",
        "package_version": version("rap-generator"),
        "files": {name: sha256(directory / name) for name in files},
        **metadata,
    })
    temporary.replace(path)
