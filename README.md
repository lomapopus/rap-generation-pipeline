# Rap Generation Pipeline

A Python pipeline for Russian rap generation and independent evaluation. Generate multiple seeded candidates with Nemotron and LoRA, score them with a TF-IDF + FRIDA classifier and a Russian end-rhyme heuristic, then select a verse for each target style. Each stage writes a manifest so the same candidate set can be scored again.

```text
generate → candidates.jsonl + manifest.json → evaluate → selected.json + scored.jsonl
```

## Run the offline demo

Python 3.11 or later is required. The demo uses four original sample verses, a small keyword scorer and the production rhyme and selection code. Setup needs pip access for the build tools. The demo itself runs offline on a CPU without model weights.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install .
rap-generator demo --out demo-run
python -m unittest discover -s tests -v
```

Read `demo-run/evaluation/selected.json` for the two selected verses, or `scored.jsonl` for all four candidates and their scores. A fresh output directory keeps each run available for comparison. [Example run artifacts](examples/README.md)

## Run with model weights

Install the model-backed stages with `python -m pip install '.[generate,evaluate]'`. For Linux x86-64, build the wheel and Docker image using the [deployment guide](docs/deployment.md). The full pipeline accepts your own LoRA and compatible classifier bundle, verifies their hashes, and runs generation and evaluation as separate commands. Configurations also support reference verses for custom style labels.

## Research results

These are results from earlier experiments with fixed model and dataset inputs. The public demo exercises the artifact flow with original examples.

| Experiment | Observed result |
|---|---:|
| Independent Kaggle CPU runs with the same prompts, shared adapter and seeds | **12/12** generated texts matched exactly. Score files matched byte for byte. |
| Paired comparison of a shared LoRA and three individual LoRA adapters | Target-class agreement rose from **13/30 to 23/30** under the same classifier. |

The classifier measures agreement with the requested class. A small blinded reading evaluated style, coherence and rhyme separately. [Protocols, limitations and aggregate results](docs/results.md)

## Repository layout

| Path | Purpose |
|---|---|
| `src/rap_generator/generation/` | Prompt construction and seeded llama.cpp inference |
| `src/rap_generator/evaluation/` | Classifier integration, rhyme scoring and candidate selection |
| `src/rap_generator/runs.py` | File formats and SHA-256 verification |
| `configs/production/` | Model and evaluation configuration templates |
| `deploy/` | Wheel and container build |
| `tests/` | Offline CLI, artifact integrity and selection checks |

The source and original demo examples are available under the [MIT License](LICENSE).
