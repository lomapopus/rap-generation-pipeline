# Run in Colab or Kaggle

Paste the Python cell below into a fresh [Google Colab notebook](https://colab.research.google.com/) or [Kaggle notebook](https://www.kaggle.com/code). Use a CPU runtime and enable Internet access in Kaggle. The cell installs the public package and runs it in your cloud session. The first generation downloads the base model and llama.cpp.

Edit `TOPIC` and `STYLE` to steer the verse. A name or style description in the prompt is a hint to the base model. A compatible trained LoRA supplies separate learned weights.

## Choose a LoRA adapter

Use your own compatible adapter or choose one of the [published adapters](../README.md#available-lora-adapters).

The adapter directory must contain `adapter_config.json` and `adapter_model.safetensors` for the Nemotron BF16 base and revision pinned in the repo config.

- **Colab**. Mount Google Drive in a separate cell with `from google.colab import drive; drive.mount("/content/drive")`. Set `ADAPTER` to the adapter directory in Drive, such as `/content/drive/MyDrive/my-lora`.
- **Kaggle**. Use **Add Input** to attach a Dataset or another notebook's output that you can access. Set `ADAPTER` to the mounted directory under `/kaggle/input` that contains the two files.
- Set `ADAPTER_SHA256` to the weights digest from the adapter publisher. Leave both settings as `None` to run the public base model.

## Notebook cell

```python
import json
import re
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

TOPIC = "ночной город после дождя"
STYLE = "разговорный флоу, короткие строки, меланхоличный трэп"
ADAPTER = None
ADAPTER_SHA256 = None

work = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path("/content")
repo = work / "rap-generation-pipeline"
if not repo.is_dir():
    subprocess.run(
        ["git", "clone", "--depth", "1",
         "https://github.com/lomapopus/rap-generation-pipeline.git", str(repo)],
        check=True,
    )
subprocess.run([sys.executable, "-m", "pip", "install", ".[generate]"], cwd=repo, check=True)

run = work / "rap-runs" / uuid4().hex[:8]
run.mkdir(parents=True)
generation = run / "generation"
cache = work / "rap-cache"
config = repo / "configs/production/generate.toml"
adapter_args = []
if ADAPTER is not None:
    if not ADAPTER_SHA256 or not re.fullmatch(r"[a-fA-F0-9]{64}", ADAPTER_SHA256):
        raise ValueError("Provide the published SHA-256 for adapter_model.safetensors")
    adapter = Path(ADAPTER)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if not (adapter / name).is_file():
            raise FileNotFoundError(adapter / name)
    run_config = run / "generate.toml"
    run_config.write_text(
        f'adapter_sha256 = "{ADAPTER_SHA256.lower()}"\n' + config.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    config = run_config
    adapter_args = ["--adapter", str(adapter)]

cli = [sys.executable, "-m", "rap_generator.cli"]
subprocess.run(
    [*cli, "generate", "--config", str(config), "--topic", TOPIC, "--style", STYLE,
     "--out", str(generation), "--cache", str(cache), *adapter_args],
    check=True,
)
with (generation / "candidates.jsonl").open(encoding="utf-8") as stream:
    for line in stream:
        print(json.loads(line)["text"])
print(f"Run files: {run}")
```

The verse is printed in the notebook and stored in `generation/candidates.jsonl`. In Kaggle, save a run version to keep the files under **Output**. In Colab, download or copy the output from the runtime before it disconnects. To inspect line count and rhymes separately, run:

```python
subprocess.run(
    [*cli, "evaluate", "--input", str(generation), "--out", str(run / "diagnostics"),
     "--cache", str(cache)],
    check=True,
)
```
