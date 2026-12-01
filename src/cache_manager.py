"""Two-Tier Caching Layer for Multimodal RAG (Zero-Overhead Latency Optimization).

Tier 1 - Persistent Disk Evidence Cache (`artifacts/evidence_cache.json`):
  Caches deterministic per-image BLIP Captions and RapidOCR text across runs.
  Disk flushes happen asynchronously on a background daemon thread so query latency is unaffected.

Tier 2 - Thread-Safe LRU Query Result Cache (In-Memory):
  Caches full pipeline responses keyed by normalized query + mode + retrieval/abstention settings.
  Repeated queries return in < 5 ms with `cache_hit=True`.
"""

from __future__ import annotations

from collections import OrderedDict
import copy
import json
from pathlib import Path
import re
import threading
from typing import Any

from src.config import ARTIFACTS_DIR

EVIDENCE_CACHE_PATH = ARTIFACTS_DIR / "evidence_cache.json"


class EvidenceDiskCache:
    """Thread-safe RAM + async-persisted JSON disk cache for per-image Caption & OCR."""

    def __init__(self, path: Path = EVIDENCE_CACHE_PATH) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._captions: dict[str, str] = {}
        self._ocr: dict[str, str] = {}
        self._dirty = False
        self._flush_timer: threading.Timer | None = None
        self.caption_hits = 0
        self.caption_misses = 0
        self.ocr_hits = 0
        self.ocr_misses = 0
        self._load_from_disk()

    def _load_from_disk(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._captions = {str(k): str(v) for k, v in (raw.get("captions") or {}).items()}
                self._ocr = {str(k): str(v) for k, v in (raw.get("ocr") or {}).items()}
        except Exception:
            # Corrupted cache should never break startup
            self._captions = {}
            self._ocr = {}

    def _schedule_flush(self) -> None:
        if self._flush_timer is not None and self._flush_timer.is_alive():
            return
        self._flush_timer = threading.Timer(1.5, self.flush)
        self._flush_timer.daemon = True
        self._flush_timer.start()

    def flush(self) -> None:
        with self._lock:
            if not self._dirty:
                return
            payload = {"captions": dict(self._captions), "ocr": dict(self._ocr)}
            self._dirty = False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.path.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp_path.replace(self.path)
        except Exception:
            pass

    def get_caption(self, key: str) -> str | None:
        with self._lock:
            val = self._captions.get(key)
            if val is not None:
                self.caption_hits += 1
            else:
                self.caption_misses += 1
            return val

    def set_caption(self, key: str, value: str) -> None:
        with self._lock:
            self._captions[key] = value
            self._dirty = True
            self._schedule_flush()

    def get_ocr(self, key: str) -> str | None:
        with self._lock:
            val = self._ocr.get(key)
            if val is not None:
                self.ocr_hits += 1
            else:
                self.ocr_misses += 1
            return val

    def set_ocr(self, key: str, value: str) -> None:
        with self._lock:
            self._ocr[key] = value
            self._dirty = True
            self._schedule_flush()

    def clear(self) -> None:
        with self._lock:
            self._captions.clear()
            self._ocr.clear()
            self._dirty = True
        self.flush()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "cached_captions": len(self._captions),
                "cached_ocr": len(self._ocr),
                "caption_hits": self.caption_hits,
                "caption_misses": self.caption_misses,
                "ocr_hits": self.ocr_hits,
                "ocr_misses": self.ocr_misses,
            }


class QueryResultCache:
    """Thread-safe LRU cache for complete Multimodal RAG query responses."""

    def __init__(self, maxsize: int = 256) -> None:
        self.maxsize = max(1, maxsize)
        self._lock = threading.Lock()
        self._store: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(
        question: str,
        mode: str,
        top_n: int,
        top_k: int,
        min_blip_score: float,
        min_clip_score: float,
        enable_ocr: bool,
        enable_text_rerank: bool,
        enable_contradiction_check: bool,
        contradiction_threshold: float,
        auto_translate_vi: bool,
    ) -> tuple[Any, ...]:
        norm_q = re.sub(r"\s+", " ", (question or "").strip().lower())
        return (
            mode,
            norm_q,
            int(top_n),
            int(top_k),
            round(float(min_blip_score), 3),
            round(float(min_clip_score), 3),
            bool(enable_ocr),
            bool(enable_text_rerank),
            bool(enable_contradiction_check),
            round(float(contradiction_threshold), 3),
            bool(auto_translate_vi),
        )

    def get(self, key: tuple[Any, ...]) -> dict[str, Any] | None:
        with self._lock:
            val = self._store.get(key)
            if val is None:
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return copy.deepcopy(val)

    def set(self, key: tuple[Any, ...], value: dict[str, Any]) -> None:
        with self._lock:
            self._store[key] = copy.deepcopy(value)
            self._store.move_to_end(key)
            while len(self._store) > self.maxsize:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self.hits + self.misses
            return {
                "size": len(self._store),
                "maxsize": self.maxsize,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 4) if total > 0 else 0.0,
            }
