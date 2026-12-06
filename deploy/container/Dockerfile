FROM python:3.13-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 runner \
    && install -d -o runner -g runner /work /work/cache

WORKDIR /opt/rap-generator
COPY *.whl release.json Dockerfile ./
COPY configs/production/ configs/production/

RUN python -c "import hashlib, json; from pathlib import Path; m = json.loads(Path('release.json').read_text()); assert all(hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest for name, digest in m['files'].items()); assert Path(m['wheel']).is_file()" \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6,<3' \
    && pip install --no-cache-dir "$(find . -maxdepth 1 -name '*.whl' -print)[generate]" \
    && pip check \
    && rap-generator --help

ENV HF_HOME=/work/cache/huggingface HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180
USER runner
WORKDIR /work
ENTRYPOINT ["rap-generator"]
