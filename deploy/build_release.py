"""Assemble the wheel and configuration into a Docker build context."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-isolation", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    with TemporaryDirectory() as work:
        command = [sys.executable, "-m", "build", "--wheel", "--outdir", work]
        if args.no_isolation:
            command.append("--no-isolation")
        subprocess.run(command, cwd=ROOT, check=True)
        wheel, = Path(work).glob("*.whl")
        files = {wheel.name: wheel.read_bytes()}
    for name in ("configs/production/generate.toml", "configs/production/evaluate.toml", "deploy/container/Dockerfile"):
        destination = "Dockerfile" if name.endswith("/Dockerfile") else name
        files[destination] = (ROOT / name).read_bytes()
    for name, content in files.items():
        path = args.out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    manifest = {"wheel": wheel.name, "files": {name: hashlib.sha256(data).hexdigest()
                                             for name, data in files.items()}}
    (args.out / "release.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
