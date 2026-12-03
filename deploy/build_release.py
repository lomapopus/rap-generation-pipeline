"""Assemble the wheel and configuration into a Docker build context."""

import argparse
import hashlib
import shutil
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
        source = Path(work) / "source"
        source.mkdir()
        for name in ("pyproject.toml", "README.md", "LICENSE"):
            shutil.copyfile(ROOT / name, source / name)
        shutil.copytree(ROOT / "src", source / "src", ignore=shutil.ignore_patterns("__pycache__"))
        wheel_dir = Path(work) / "wheels"
        command = [sys.executable, "-m", "build", "--wheel", "--outdir", str(wheel_dir)]
        if args.no_isolation:
            command.append("--no-isolation")
        subprocess.run(command, cwd=source, check=True)
        wheel, = wheel_dir.glob("*.whl")
        files = {wheel.name: wheel.read_bytes()}

    for name in ("configs/production/generate.toml", "deploy/container/Dockerfile"):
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
