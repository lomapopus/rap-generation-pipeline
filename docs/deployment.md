# Model-backed deployment

Generation runs on Linux x86-64 from an installed Python package or the supplied CPU container. The first run downloads the public base model and tokenizer from Hugging Face and llama.cpp from GitHub. The diagnostics command downloads a Russian stress dictionary and caches it for later runs.

## Build the image

Install the `build` module, then run from the repository root.

```sh
python -m pip install build
python deploy/build_release.py --out output/release
docker build --platform linux/amd64 -t rap-generation-pipeline:local output/release
```

## Generate and inspect a verse

Set `WORK` to an absolute directory writable by container UID 10001.

```sh
docker run --rm --platform linux/amd64 -v "$WORK:/work" \
  rap-generation-pipeline:local generate \
  --config /opt/rap-generator/configs/production/generate.toml \
  --topic "ночной город" --style "спокойная лирика" \
  --out /work/run-001/generation --cache /work/cache

docker run --rm --platform linux/amd64 -v "$WORK:/work" \
  rap-generation-pipeline:local evaluate \
  --input /work/run-001/generation --out /work/run-001/diagnostics --cache /work/cache
```

Supply `--attempts` to set the number of independent verses. The evaluation uses the requested range in the generation manifest and records the diagnostics for each attempt.

## Use a local LoRA adapter

Place `adapter_config.json` and `adapter_model.safetensors` in a local directory. Set `adapter_sha256` in the generation TOML to the digest of the weights file. The adapter must be compatible with the configured Nemotron model. The generation config pins the tokenizer and GGUF used at runtime, and the LoRA config records its original training revision. If using the container, mount the adapter directory read-only and pass its container path via `--adapter`.
