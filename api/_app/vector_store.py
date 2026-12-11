"""Lightweight NumPy cosine similarity index with /tmp and optional Upstash Redis persistence."""

from __future__ import annotations

import json
import tempfile
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from .config import Settings

MAX_MEMORY_VIDEOS = 16


@dataclass
class IndexedChunk:
    chunk_index: int
    text: str
    start_seconds: int
    end_seconds: int


@dataclass
class VideoIndex:
    video_id: str
    title: str
    author: str
    thumbnail_url: str
    language: str
    duration_seconds: int
    embedding_provider: str
    embedding_model: str
    chunks: list[IndexedChunk]
    embeddings: list[list[float]]

    def to_json(self) -> str:
        payload = {
            "video_id": self.video_id,
            "title": self.title,
            "author": self.author,
            "thumbnail_url": self.thumbnail_url,
            "language": self.language,
            "duration_seconds": self.duration_seconds,
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model,
            "chunks": [asdict(chunk) for chunk in self.chunks],
            "embeddings": self.embeddings,
        }
        return json.dumps(payload, separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str) -> VideoIndex:
        data: dict[str, Any] = json.loads(raw)
        chunks = [IndexedChunk(**item) for item in data["chunks"]]
        return cls(
            video_id=str(data["video_id"]),
            title=str(data["title"]),
            author=str(data["author"]),
            thumbnail_url=str(data["thumbnail_url"]),
            language=str(data["language"]),
            duration_seconds=int(data["duration_seconds"]),
            embedding_provider=str(data["embedding_provider"]),
            embedding_model=str(data["embedding_model"]),
            chunks=chunks,
            embeddings=data["embeddings"],
        )


def search_similar(
    index: VideoIndex, query_vector: list[float], k: int = 4
) -> list[tuple[IndexedChunk, float]]:
    """Return top-k chunks ordered by cosine similarity against normalized vectors."""
    if not index.chunks or not index.embeddings:
        return []

    matrix = np.asarray(index.embeddings, dtype=np.float32)
    query = np.asarray(query_vector, dtype=np.float32)
    query_norm = float(np.linalg.norm(query))
    if query_norm > 0.0:
        query = query / query_norm

    scores = matrix @ query
    top_count = min(k, len(index.chunks))
    top_indices = np.argsort(scores)[::-1][:top_count]
    return [(index.chunks[int(idx)], float(scores[int(idx)])) for idx in top_indices]


class VectorCache:
    """Three-tier cache: in-memory LRU -> /tmp JSON -> optional Upstash Redis REST."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._memory: OrderedDict[str, VideoIndex] = OrderedDict()
        self._tmp_dir = Path(tempfile.gettempdir()) / "yt_rag_cache"

    def _tmp_path(self, video_id: str) -> Path:
        return self._tmp_dir / f"{video_id}.json"

    def _redis_key(self, video_id: str) -> str:
        return f"yt_rag:v1:{video_id}"

    def _get_from_memory(self, video_id: str) -> VideoIndex | None:
        with self._lock:
            item = self._memory.get(video_id)
            if item is not None:
                self._memory.move_to_end(video_id)
            return item

    def _put_in_memory(self, index: VideoIndex) -> None:
        with self._lock:
            self._memory[index.video_id] = index
            self._memory.move_to_end(index.video_id)
            while len(self._memory) > MAX_MEMORY_VIDEOS:
                self._memory.popitem(last=False)

    def _get_from_tmp(self, video_id: str) -> VideoIndex | None:
        path = self._tmp_path(video_id)
        if not path.is_file():
            return None
        try:
            return VideoIndex.from_json(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _put_in_tmp(self, index: VideoIndex, serialized: str) -> None:
        try:
            self._tmp_dir.mkdir(parents=True, exist_ok=True)
            self._tmp_path(index.video_id).write_text(serialized, encoding="utf-8")
        except Exception:
            # Non-fatal if ephemeral disk write fails.
            pass

    def _get_from_redis(self, video_id: str, settings: Settings) -> VideoIndex | None:
        if not settings.has_redis_cache:
            return None
        key = self._redis_key(video_id)
        try:
            with httpx.Client(timeout=5.0) as client:
                response = client.get(
                    f"{settings.upstash_redis_rest_url}/get/{key}",
                    headers={"Authorization": f"Bearer {settings.upstash_redis_rest_token}"},
                )
                if response.status_code != 200:
                    return None
                raw = response.json().get("result")
                if not raw:
                    return None
                return VideoIndex.from_json(raw)
        except Exception:
            return None

    def _put_in_redis(self, video_id: str, serialized: str, settings: Settings) -> None:
        if not settings.has_redis_cache:
            return
        key = self._redis_key(video_id)
        try:
            with httpx.Client(timeout=5.0) as client:
                client.post(
                    f"{settings.upstash_redis_rest_url}/pipeline",
                    headers={
                        "Authorization": f"Bearer {settings.upstash_redis_rest_token}",
                        "Content-Type": "application/json",
                    },
                    json=[["SET", key, serialized, "EX", str(settings.vector_cache_ttl_seconds)]],
                )
        except Exception:
            pass

    def get(self, video_id: str, settings: Settings) -> VideoIndex | None:
        cached = self._get_from_memory(video_id)
        if cached is not None:
            return cached

        cached = self._get_from_tmp(video_id)
        if cached is not None:
            self._put_in_memory(cached)
            return cached

        cached = self._get_from_redis(video_id, settings)
        if cached is not None:
            self._put_in_memory(cached)
            self._put_in_tmp(cached, cached.to_json())
            return cached

        return None

    def set(self, index: VideoIndex, settings: Settings) -> None:
        serialized = index.to_json()
        self._put_in_memory(index)
        self._put_in_tmp(index, serialized)
        self._put_in_redis(index.video_id, serialized, settings)


vector_cache = VectorCache()
