"""Optional local semantic embeddings; vectors have an explicit model identity."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import struct
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field


class EmbeddingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    enabled: bool = False
    model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    cache_dir: str | None = None
    allow_download: bool = False
    threads: int = Field(default=2, ge=1, le=16)
    min_similarity: float = Field(default=0.55, ge=-1, le=1)
    candidate_limit: int = Field(default=20, ge=1, le=200)
    max_scan_vectors: int = Field(default=10000, ge=1, le=100000)
    batch_size: int = Field(default=32, ge=1, le=256)


class Embedder(Protocol):
    model_id: str

    def start(self) -> None: ...
    def close(self) -> None: ...
    def documents(self, texts: list[str]) -> list[list[float]]: ...
    def query(self, text: str) -> list[float]: ...


def normalized(vector) -> list[float]:
    if isinstance(vector, (str, bytes, dict)):
        raise ValueError("embedding coordinates must be numeric")
    raw = list(vector)
    if any(isinstance(value, (str, bytes, bool)) for value in raw):
        raise ValueError("embedding coordinates must be numeric")
    values = [float(value) for value in raw]
    if not 1 <= len(values) <= 8192 or not all(math.isfinite(value) for value in values):
        raise ValueError("embedding must contain 1..8192 finite coordinates")
    norm = math.sqrt(sum(value * value for value in values))
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("embedding must have a non-zero finite norm")
    return [value / norm for value in values]


def pack_vector(vector: list[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def unpack_vector(payload: bytes, dimensions: int) -> list[float]:
    if not 1 <= dimensions <= 8192 or len(payload) != dimensions * 4:
        raise ValueError("invalid persisted embedding dimensions or byte count")
    vector = list(struct.unpack(f"<{dimensions}f", payload))
    if not all(math.isfinite(value) for value in vector):
        raise ValueError("persisted embedding contains non-finite coordinates")
    return vector


class FastEmbedder:
    """ONNX CPU implementation. Import/load only when explicitly enabled.

    A model-specific cache and a digest of cached weights/tokenizer files keep
    vectors from a changed model artifact out of the old index namespace.
    """

    def __init__(self, config: EmbeddingConfig, default_cache: Path):
        self.config = config
        base = Path(config.cache_dir).expanduser() if config.cache_dir else default_cache
        if not base.is_absolute():
            base = default_cache.parent / base if config.cache_dir else base
        self.cache = base / hashlib.sha256(config.model.encode()).hexdigest()[:16]
        self.model_id = ""
        self._model = None
        self.document_requests = 0
        self.document_texts = 0
        self.query_requests = 0

    def start(self) -> None:
        if self._model is not None:
            return
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise RuntimeError("Local memory embeddings require: uv sync --extra memory-embeddings") from exc
        self.cache.mkdir(parents=True, exist_ok=True)
        model = TextEmbedding(
            model_name=self.config.model,
            cache_dir=str(self.cache),
            threads=self.config.threads,
            providers=["CPUExecutionProvider"],
            cuda=False,
            local_files_only=not self.config.allow_download,
        )
        digest = hashlib.sha256()
        files = sorted(
            path
            for path in self.cache.rglob("*")
            if path.is_file() and path.suffix in {".onnx", ".onnx_data", ".json", ".txt", ".model"}
        )
        if not any(path.suffix == ".onnx" for path in files):
            raise RuntimeError("cannot fingerprint the cached ONNX embedding model")
        for path in files:
            digest.update(str(path.relative_to(self.cache)).replace("\\", "/").encode())
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
        identity = {
            "provider": "fastembed",
            "package": importlib.metadata.version("fastembed"),
            "model": self.config.model,
            "artifacts_sha256": digest.hexdigest(),
            "format": 1,
        }
        self.model_id = "fastembed:" + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self._model = model

    def documents(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            raise RuntimeError("embedding model has not started")
        self.document_requests += 1
        self.document_texts += len(texts)
        return [normalized(vector) for vector in self._model.passage_embed(texts, batch_size=self.config.batch_size)]

    def query(self, text: str) -> list[float]:
        if self._model is None:
            raise RuntimeError("embedding model has not started")
        self.query_requests += 1
        return normalized(next(iter(self._model.query_embed(text))))

    def close(self) -> None:
        self._model = None
