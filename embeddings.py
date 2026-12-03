"""Frozen text encoders (FRIDA by default) and a validated embedding cache."""

from dataclasses import asdict, dataclass
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, T5EncoderModel
from dataset import lyric_lines


@dataclass(frozen=True)
class EncoderConfig:
    model_name: str = "ai-forever/FRIDA"
    revision: str = "850455b605544a944739b25f81ddf812b6e3d0d5"
    max_length: int = 512
    prefix: str | None = None
    pooling: str | None = None
    architecture: str | None = None

    def __post_init__(self):
        if not 8 <= self.max_length <= 512:
            raise ValueError("max_length должен быть от 8 до 512.")
        if not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("revision должна быть полным SHA коммита модели (40 символов).")
        recipes = {
            "ai-forever/FRIDA": ("paraphrase: ", "cls", "t5_encoder"),
            "intfloat/multilingual-e5-base": ("query: ", "mean", "auto"),
            "intfloat/multilingual-e5-large": ("query: ", "mean", "auto"),
        }
        defaults = recipes.get(self.model_name, (None, None, None))
        for name, default in zip(("prefix", "pooling", "architecture"), defaults):
            if getattr(self, name) is None:
                object.__setattr__(self, name, default)
        if not isinstance(self.prefix, str):
            raise ValueError("Нужно указать префикс модели.")
        if self.pooling not in ("cls", "mean", "last"):
            raise ValueError("pooling: cls, mean или last.")
        if self.architecture not in ("auto", "t5_encoder"):
            raise ValueError("architecture: auto или t5_encoder.")


def prepare_texts(texts):
    """Use the same cleaning at training and prediction time."""
    if isinstance(texts, str):
        texts = [texts]
    cleaned = ["\n".join(lyric_lines(text)) for text in texts]
    if not cleaned or any(not re.search(r"\w", text) for text in cleaned):
        raise ValueError("Передайте непустые фрагменты с текстом песни.")
    return cleaned


def average_pool(hidden, attention_mask):
    """Average real token vectors, excluding padding tokens."""
    mask = attention_mask.unsqueeze(-1).bool()
    return hidden.masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1).clamp_min(1)


def pool_tokens(hidden, attention_mask, method):
    if not torch.all(attention_mask.sum(dim=1) > 0):
        raise ValueError("Вход не содержит токенов.")
    if method == "mean":
        return average_pool(hidden, attention_mask)
    if method == "cls":
        return hidden[:, 0]
    if method == "last":
        positions = torch.arange(attention_mask.shape[1], device=attention_mask.device).expand_as(attention_mask)
        last = positions.masked_fill(attention_mask == 0, -1).max(dim=1).values
        return hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
    raise ValueError("Неизвестный pooling.")


class TextEncoder:
    def __init__(self, config=None, device="auto", local_files_only=True, threads=2,
                 cache_dir=None):
        self.config = config or EncoderConfig()
        if threads < 1:
            raise ValueError("threads должен быть положительным.")
        torch.set_num_threads(threads)
        if device == "auto":
            device = ("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else "cpu")
        if device not in ("cpu", "mps", "cuda"):
            raise ValueError("device: auto, cpu, mps или cuda.")
        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS недоступен в этом процессе. Используйте device='cpu'.")
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA недоступна. Используйте device='cpu'.")
        self.device = torch.device(device)
        kwargs = dict(revision=self.config.revision, local_files_only=local_files_only)
        # The old E5 checkpoint lives in the default Hugging Face cache;
        # alternative models were downloaded into the project's ignored data/.
        if cache_dir is not None or self.config.model_name != "intfloat/multilingual-e5-base":
            kwargs["cache_dir"] = str(cache_dir or Path("data/model_cache"))
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name, **kwargs)
            factory = T5EncoderModel if self.config.architecture == "t5_encoder" else AutoModel
            self.model = factory.from_pretrained(self.config.model_name, dtype=torch.float32, **kwargs)
        except OSError as error:
            raise ValueError(
                f"Не удалось загрузить {self.config.model_name} ({self.config.revision}). "
                "Для скачивания запустите train с --download; для локальной модели "
                "проверьте кэш Hugging Face."
            ) from error
        self.model.to(self.device).eval().requires_grad_(False)
        self.dimensions = getattr(self.model.config, "hidden_size", None) or self.model.config.d_model
        # A new environment or device recomputes rather than silently reusing
        # potentially numerically different embeddings.
        self.signature = {
            "schema": "text_embedder_v1", "encoder": asdict(self.config),
            "normalized": True, "dtype": "float32", "device": str(self.device),
            "versions": {name: version(name) for name in ("torch", "transformers", "tokenizers")},
        }

    @torch.inference_mode()
    def encode(self, texts, batch_size=8, progress=True):
        texts = prepare_texts(texts)
        if batch_size < 1:
            raise ValueError("batch_size должен быть положительным.")
        vectors, lengths = [], []
        for start in range(0, len(texts), batch_size):
            batch = [self.config.prefix + text for text in texts[start:start + batch_size]]
            full = self.tokenizer(batch, truncation=False, padding=False, verbose=False)
            lengths.extend(len(ids) for ids in full["input_ids"])
            inputs = self.tokenizer(batch, padding=True, truncation=True,
                                    max_length=self.config.max_length, return_tensors="pt")
            inputs = {name: tensor.to(self.device) for name, tensor in inputs.items()}
            hidden = self.model(**inputs).last_hidden_state
            pooled = pool_tokens(hidden, inputs["attention_mask"], self.config.pooling)
            normalized = F.normalize(pooled.float(), p=2, dim=1).cpu().numpy()
            if not np.isfinite(normalized).all():
                raise ValueError("Модель вернула нечисловые embeddings.")
            vectors.append(normalized)
            if progress and (start // batch_size % 5 == 0 or start + batch_size >= len(texts)):
                print(f"Embeddings: {min(start + batch_size, len(texts))}/{len(texts)}", flush=True)
        return np.concatenate(vectors).astype(np.float32), {
            "texts": len(texts), "dimensions": self.dimensions,
            "max_tokens_before_truncation": max(lengths),
            "truncated_texts": sum(length > self.config.max_length for length in lengths),
        }


class E5Encoder(TextEncoder):
    """Compatibility helper for callers explicitly using the previous E5 model."""

    def __init__(self, config=None, **kwargs):
        config = config or EncoderConfig(model_name="intfloat/multilingual-e5-base",
                                         revision="d128750597153bb5987e10b1c3493a34e5a4502a")
        super().__init__(config, **kwargs)


def cached_embeddings(texts, encoder, cache_dir=Path("data/embedding_cache"),
                      batch_size=16, progress=True):
    """Cache identity includes ordered cleaned texts, model SHA and preprocessing."""
    texts = prepare_texts(texts)
    if batch_size < 1:
        raise ValueError("batch_size должен быть положительным.")
    identity = {"signature": encoder.signature, "texts": texts}
    key = hashlib.sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    cache_dir = Path(cache_dir)
    path = cache_dir / f"{key}.npz"
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as saved:
                vectors = saved["vectors"]
                metadata = json.loads(saved["metadata"].item())
            valid = (metadata["key"] == key
                     and vectors.shape == (len(texts), encoder.dimensions)
                     and np.isfinite(vectors).all()
                     and np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4))
            if not valid:
                raise ValueError("Несовместимый кэш.")
            if progress:
                print(f"Кэш embeddings: {len(texts)} фрагментов", flush=True)
            return vectors, dict(metadata["encoding"], cache_hit=True, cache_file=str(path))
        except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile):
            if progress:
                print("Кэш повреждён или несовместим; вычисляем заново.", flush=True)
    vectors, info = encoder.encode(texts, batch_size=batch_size, progress=progress)
    cache_dir.mkdir(parents=True, exist_ok=True)
    metadata = json.dumps({"key": key, "signature": encoder.signature, "encoding": info})
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, vectors=vectors, metadata=metadata)
    temporary.replace(path)
    return vectors, dict(info, cache_hit=False, cache_file=str(path))
