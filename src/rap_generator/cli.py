"""Independent entry points for verse generation and diagnostics."""

import argparse
from pathlib import Path
import tomllib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    generation = commands.add_parser("generate", help="Generate the requested number of verses")
    generation.add_argument("--config", type=Path, required=True)
    generation.add_argument("--adapter", type=Path, help="Local LoRA directory")
    generation.add_argument("--topic", help="Topic for the verse")
    generation.add_argument("--style", help="Free-form style description")
    generation.add_argument("--attempts", type=int, help="Number of independent verses")
    generation.add_argument("--out", type=Path, required=True)
    generation.add_argument("--cache", type=Path, default=Path.home() / ".cache/rap-generator")

    evaluation = commands.add_parser("evaluate", help="Measure the length and end rhymes of each verse")
    evaluation.add_argument("--input", type=Path, required=True)
    evaluation.add_argument("--out", type=Path, required=True)
    evaluation.add_argument("--cache", type=Path, default=Path.home() / ".cache/rap-generator")

    demo = commands.add_parser("demo", help="Run offline diagnostics on original sample verses")
    demo.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output_path = args.out / "generation" if args.command == "demo" else args.out
    if output_path.exists():
        parser.error(f"output already exists at {output_path}; choose a new --out directory")
    if args.command == "demo":
        from .demo import run_demo

        run_demo(args.out)
        return 0
    if args.command == "evaluate":
        from .evaluation.diagnostics import evaluate

        evaluate(args.input, args.out, args.cache)
        return 0

    from .generation.llama_cpp import generate

    with args.config.open("rb") as stream:
        config = tomllib.load(stream)
    for name in ("topic", "style", "attempts"):
        value = getattr(args, name)
        if value is not None:
            config[name] = value
    if config["attempts"] < 1:
        generation.error("attempts must be at least one")
    if args.adapter and not config.get("adapter_sha256"):
        generation.error("set adapter_sha256 in the configuration when passing --adapter")
    return int(bool(generate(config, args.adapter, args.out, args.cache)))


if __name__ == "__main__":
    raise SystemExit(main())
