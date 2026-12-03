# Model-backed deployment

The two stages run on Linux x86-64 in an installed Python package or in the supplied CPU container. The offline demo in the README is the quickest way to try the project.

## Generate with a published adapter

```sh
python -m pip install '.[generate]'
rap-generator generate --artist og-buda --out runs/og-buda
```

The other presets are `feduk` and `platina`. A preset downloads its adapter once, checks the config and weights against pinned SHA-256 digests, and reuses the verified directory on subsequent runs. You can point `--adapter` at a local copy of the exact preset, or combine a custom `--config` with `--adapter` to use your own compatible checkpoint. The default cache is `~/.cache/rap-generator`.

## Supply your own model inputs

- Place the trained LoRA's `adapter_config.json` and `adapter_model.safetensors` in an adapter directory. The adapter must match the pinned base model in `configs/production/generate.toml`.
- Supply an existing trusted classifier bundle in the project’s `artist_analyzer_v1` or `artist_analyzer_v2` Joblib format. Its class labels must match the style labels requested during generation. The bundle format and training code are in `analyzer.py`.
- Set `adapter_sha256` and `classifier_sha256` to the SHA-256 digests of your files. For custom style labels, add a `[style_references]` table to `generate.toml`. Map each label to an array of two verses, each an array of eight strings. The package uses its original synthetic references when the table is omitted.

The first run downloads the public base and encoder from the Hugging Face Hub, llama.cpp from GitHub and the Russian stress dictionary. Mount persistent storage to reuse downloaded files between jobs.

## Build the image

From the repository root, after installing `build` with pip:

```sh
python deploy/build_release.py --out output/release
docker build --platform linux/amd64 -t rap-generation-pipeline:local output/release
```

## Run the container

With `WORK` set to an absolute directory writable by UID 10001, the preset command also works in the CPU container.

```sh
docker run --rm --platform linux/amd64 -v "$WORK:/work" \
  rap-generation-pipeline:local generate --artist platina \
  --cache /work/cache --out /work/run-001/generation
```

### Run with your own adapter and evaluator

Place the model files under an absolute directory named in `MODELS`, with the adapter under `adapter/` and the classifier at `model.joblib`. Create an absolute `WORK` directory writable by container UID 10001.

```sh
docker run --rm --platform linux/amd64 \
  -v "$MODELS:/models:ro" -v "$WORK:/work" \
  rap-generation-pipeline:local generate \
  --config /opt/rap-generator/configs/production/generate.toml \
  --adapter /models/adapter --out /work/run-001/generation --cache /work/cache

docker run --rm --platform linux/amd64 \
  -v "$MODELS:/models:ro" -v "$WORK:/work" \
  rap-generation-pipeline:local evaluate \
  --config /opt/rap-generator/configs/production/evaluate.toml \
  --input /work/run-001/generation --classifier /models/model.joblib \
  --out /work/run-001/evaluation --cache /work/cache
```

For another evaluation, use the same generation directory with a new evaluation destination and your chosen scoring weights.
