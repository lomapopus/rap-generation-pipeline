# Rap Generation Pipeline

A Python CLI for Russian rap generation and verse diagnostics. Give Nemotron a topic and an optional style description, then save the generated verse with its seed and configuration. Run the independent diagnostics stage to measure the line count and end rhymes for each verse in input order.

## Offline demo

The demo uses two original sample verses and a small built-in stress lexicon. It runs offline after installation and exercises the same artifact format as model-backed runs.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install .
rap-generator demo --out demo-run
python -m unittest discover -s tests -v
```

[Example diagnostics and counts](examples/README.md)

## Generate a verse

Use Linux x86-64 or the [CPU container](docs/deployment.md). The first run downloads the public Nemotron model and llama.cpp. You can also paste the [cloud quickstart](docs/cloud.md) into a Colab or Kaggle notebook.

```sh
python -m pip install '.[generate]'
rap-generator generate --config configs/production/generate.toml \
  --topic "ночной город" --style "спокойная лирика" --out runs/first
```

The verse is in `runs/first/candidates.jsonl`. Use `--attempts 3` to request three independent verses. For any compatible local LoRA, supply `--adapter` and its SHA-256 in the generation config.

```sh
rap-generator evaluate --input runs/first --out runs/first-diagnostics
```

The diagnostics stage writes each verse with its line count, length status and rhyme details to `diagnostics.jsonl`. It also writes aggregate counts to `summary.json`.

## Research background

Two independent CPU runs in the research prototype reproduced all 12 seeded generations. The [research notes](docs/results.md) summarize the repeatability check and the paired adapter comparison.

## Repository layout

| Path | Purpose |
|---|---|
| `src/rap_generator/generation/` | Topic and style prompts, seeded llama.cpp inference |
| `src/rap_generator/evaluation/` | Length and end-rhyme diagnostics |
| `src/rap_generator/runs.py` | Artifact formats and SHA-256 verification |
| `configs/production/` | Model-backed generation config |
| `deploy/` | Wheel and container build |
| `tests/` | Offline CLI and artifact checks |

The source and original demo examples are available under the [MIT License](LICENSE).
