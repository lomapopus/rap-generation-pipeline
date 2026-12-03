"""CPU runner for the versioned Nemotron GGUF and its shared LoRA."""

import json
import os
import re
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import time
from urllib.error import URLError
from urllib.request import urlopen, urlretrieve

from .prompts import messages, reference_lines
from ..runs import sha256, verify_sha256, write_manifest

REPO = "https://github.com/ggml-org/llama.cpp"


def prepare_runtime(checkpoint, work, config):
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoTokenizer

    release = config["llama_release"]
    source = work / "src"
    archive = work / "llama.tar.gz"
    subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", release, REPO + ".git", str(source)],
                   check=True)
    urlretrieve(f"{REPO}/releases/download/{release}/llama-{release}-bin-ubuntu-x64.tar.gz", archive)
    with tarfile.open(archive) as tar:
        tar.extractall(work / "bin", filter="data")
    binary, = (work / "bin").rglob("llama-server")
    base = snapshot_download(config["base_model"], revision=config["base_revision"],
                             allow_patterns=["*.json", "*.jinja", "*.model"], ignore_patterns=["*.index.json"])
    lora = work / "adapter.gguf"
    subprocess.run([sys.executable, str(source / "convert_lora_to_gguf.py"), "--base", base,
                    "--outtype", "f16", "--outfile", str(lora), str(checkpoint)], check=True)
    model = hf_hub_download(config["gguf_model"], config["gguf_file"], revision=config["gguf_revision"])
    return binary, model, lora, AutoTokenizer.from_pretrained(base)


def wait_for_server(server, endpoint, log):
    for _ in range(180):
        if server.poll() is not None:
            break
        try:
            with urlopen(endpoint + "/health", timeout=2) as response:
                if response.status == 200:
                    return
        except URLError:
            time.sleep(1)
    raise RuntimeError("llama-server не запустился.\n" + log.read_text(errors="replace")[-3500:])


def complete(client, endpoint, prompt, seed, decoding):
    response = client.post(endpoint + "/completion", json={**decoding, "prompt": prompt, "seed": seed},
                           timeout=900)
    response.raise_for_status()
    result = response.json()
    return result["content"].strip(), int(result["tokens_predicted"])


def normalized_lines(text):
    return [" ".join(words) for line in text.splitlines()
            if (words := re.findall(r"\w+", line.casefold()))]


def attempts(client, endpoint, tokenizer, config):
    import requests

    low, high = config["line_range"]
    decoding = config["decoding"]
    for index, (artist, examples) in enumerate(config.get("style_references", reference_lines).items()):
        if len(examples) != 2 or any(len(lines) != 8 for lines in examples):
            raise ValueError(f"{artist} requires two eight-line reference verses")
        refs = ["\n".join(lines) for lines in examples]
        prompt = tokenizer.apply_chat_template(messages(artist, refs, config["line_range"]), tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        prompt = prompt.removeprefix(tokenizer.bos_token or "")
        reference_set = set(normalized_lines("\n".join(refs)))
        for candidate in range(1, config["attempts"] + 1):
            seed = config["seed_base"] + index * config["artist_seed_step"] + candidate - 1
            row = dict(attempt_id=f"{index + 1}-{candidate}", artist=artist, candidate=candidate, seed=seed)
            try:
                text, tokens = complete(client, endpoint, prompt, seed, decoding)
            except (requests.RequestException, ValueError, KeyError) as error:
                yield dict(row, status="failed", error=str(error), text="", within_line_range=False)
                continue
            body = normalized_lines(text)
            lines = sum(bool(line.strip()) for line in text.splitlines())
            yield dict(row, status="ok", text=text, lines=lines, within_line_range=low <= lines <= high,
                       tokens=tokens, hit_token_limit=tokens >= decoding["n_predict"],
                       exact_reference_lines=sum(line in reference_set for line in body),
                       repeated_lines=len(body) - len(set(body)))


def generate(config, checkpoint, out, cache):
    from pathlib import Path

    import requests

    verify_sha256(checkpoint / "adapter_model.safetensors", config["adapter_sha256"])
    out.mkdir(parents=True)
    cache.mkdir(parents=True, exist_ok=True)
    log = out / "llama-server.log"
    rows = out / "candidates.jsonl"
    port = str(config["port"])
    endpoint = f"http://127.0.0.1:{port}"
    with TemporaryDirectory(dir=cache) as work:
        binary, model, lora, tokenizer = prepare_runtime(checkpoint, Path(work), config)
        command = [str(binary), "--model", model, "--lora", str(lora), "--n-gpu-layers", "0",
                   "--threads", str(config["threads"]), "--threads-batch", str(config["threads"]),
                   "--ctx-size", str(config["context_size"]), "--parallel", "1",
                   "--host", "127.0.0.1", "--port", port]
        env = dict(os.environ, LD_LIBRARY_PATH=str(binary.parent) + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
        failures = count = 0
        with (log.open("w") as stream, rows.open("w", encoding="utf-8") as output,
              requests.Session() as client,
              subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env) as server):
            client.trust_env = False
            try:
                wait_for_server(server, endpoint, log)
                for row in attempts(client, endpoint, tokenizer, config):
                    print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
                    count += 1
                    failures += row["status"] == "failed"
                    print(row["artist"], row["candidate"], row["status"], flush=True)
            finally:
                server.terminate()
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
        write_manifest(out, "generation", [rows.name, log.name], config=config, attempts=count,
                       failures=failures, device="cpu", adapter_config_sha256=sha256(checkpoint / "adapter_config.json"))
    return failures
