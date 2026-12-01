"""Centralized Model Registry with Lazy Loading, Lifecycle & Memory Telemetry.

Manages all 8 pretrained multimodal/NLP models in Project 3 so that:
- Each model is registered once with its role, HuggingFace ID, target device, and precision.
- Models are loaded lazily on first use (thread-safe per model) and cached in memory.
- Live status (loaded/unloaded, load_time_ms, device, VRAM/RAM usage) can be inspected
  from the Gradio GUI, automated tests, and evaluation reports.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import threading
import time
from typing import Any, Callable

import psutil
import torch

from src.config import (
    BLIP_CAPTION_MODEL_ID,
    BLIP_ITM_MODEL_ID,
    BLIP_VQA_MODEL_ID,
    CLIP_MODEL_ID,
    DEVICE,
    GENERATOR_LOAD_IN_4BIT,
    GENERATOR_MODEL_ID,
    MULTILINGUAL_TEXT_MODEL_ID,
    NLI_CONTRADICTION_MODEL_ID,
    TEXT_RERANKER_MODEL_ID,
)


@dataclass
class ModelSpec:
    key: str
    model_id: str
    role: str
    device: str
    precision: str
    loaded: bool = False
    load_time_ms: float = 0.0
    call_count: int = 0
    last_used_ts: float = 0.0


class ModelRegistry:
    """Thread-safe central registry for lazy-loaded models and runtime memory stats."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model_locks: dict[str, threading.Lock] = {}
        self._specs: dict[str, ModelSpec] = {}
        self._instances: dict[str, Any] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        cuda_prec = "fp16" if DEVICE == "cuda" else "fp32"
        llm_prec = (
            "4-bit NF4 (bf16 compute)"
            if (DEVICE == "cuda" and GENERATOR_LOAD_IN_4BIT and "t5" not in GENERATOR_MODEL_ID.lower())
            else ("bf16" if DEVICE == "cuda" else "fp32")
        )
        defaults = [
            ModelSpec("clip", CLIP_MODEL_ID, "Visual-Text Embedding (FAISS)", DEVICE.upper(), cuda_prec),
            ModelSpec("multilingual_text", MULTILINGUAL_TEXT_MODEL_ID, "Multilingual Vi/En Text Encoder", "CPU", "fp32"),
            ModelSpec("blip_itm", BLIP_ITM_MODEL_ID, "Image-Text Matching Reranker", DEVICE.upper(), cuda_prec),
            ModelSpec("blip_caption", BLIP_CAPTION_MODEL_ID, "Image Captioning Evidence", DEVICE.upper(), cuda_prec),
            ModelSpec("blip_vqa", BLIP_VQA_MODEL_ID, "Visual Question Answering", DEVICE.upper(), cuda_prec),
            ModelSpec("text_reranker", TEXT_RERANKER_MODEL_ID, "Text Evidence Cross-Encoder", "CPU", "fp32"),
            ModelSpec("nli_contradiction", NLI_CONTRADICTION_MODEL_ID, "NLI Contradiction Checker", "CPU", "fp32"),
            ModelSpec("generator", GENERATOR_MODEL_ID, "Grounded Answer Generator (LLM)", DEVICE.upper(), llm_prec),
        ]
        for spec in defaults:
            self._specs[spec.key] = spec
            self._model_locks[spec.key] = threading.Lock()

    def get_or_load(self, key: str, loader: Callable[[], Any]) -> Any:
        """Lazily load and cache a model bundle (e.g. (processor, model)) under `key`."""
        inst = self._instances.get(key)
        if inst is not None:
            spec = self._specs.get(key)
            if spec is not None:
                spec.call_count += 1
                spec.last_used_ts = time.time()
            return inst

        with self._lock:
            mlock = self._model_locks.setdefault(key, threading.Lock())
        with mlock:
            inst = self._instances.get(key)
            if inst is not None:
                return inst
            t0 = time.perf_counter()
            inst = loader()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self._instances[key] = inst
            spec = self._specs.get(key)
            if spec is not None:
                spec.loaded = True
                spec.load_time_ms = round(dt_ms, 1)
                spec.call_count += 1
                spec.last_used_ts = time.time()
            return inst

    def mark_loaded(self, key: str, instance: Any, load_time_ms: float = 0.0) -> None:
        """Register an already-loaded model instance (for components that load in __init__)."""
        with self._lock:
            self._instances[key] = instance
            spec = self._specs.get(key)
            if spec is not None:
                spec.loaded = True
                if load_time_ms > 0:
                    spec.load_time_ms = round(load_time_ms, 1)
                spec.last_used_ts = time.time()

    def touch(self, key: str) -> None:
        spec = self._specs.get(key)
        if spec is not None:
            spec.call_count += 1
            spec.last_used_ts = time.time()

    def is_loaded(self, key: str) -> bool:
        return key in self._instances

    def list_status(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for spec in self._specs.values():
            rows.append(
                {
                    "Key": spec.key,
                    "Model ID": spec.model_id,
                    "Vai trò": spec.role,
                    "Thiết bị": spec.device,
                    "Độ chính xác": spec.precision,
                    "Trạng thái": "✅ Đã nạp" if spec.loaded else "⏳ Lazy (chưa nạp)",
                    "Load (ms)": spec.load_time_ms,
                    "Lượt gọi": spec.call_count,
                }
            )
        return rows

    @staticmethod
    def get_memory_stats() -> dict[str, float]:
        """Return current process RAM (GB) and CUDA VRAM allocated/peak/total (GB)."""
        proc = psutil.Process(os.getpid())
        ram_gb = proc.memory_info().rss / (1024**3)
        stats: dict[str, float] = {
            "ram_rss_gb": round(ram_gb, 3),
            "vram_allocated_gb": 0.0,
            "vram_reserved_gb": 0.0,
            "vram_peak_gb": 0.0,
            "vram_total_gb": 0.0,
        }
        if torch.cuda.is_available():
            stats["vram_allocated_gb"] = round(torch.cuda.memory_allocated() / (1024**3), 3)
            stats["vram_reserved_gb"] = round(torch.cuda.memory_reserved() / (1024**3), 3)
            stats["vram_peak_gb"] = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
            props = torch.cuda.get_device_properties(0)
            stats["vram_total_gb"] = round(props.total_memory / (1024**3), 3)
        return stats


MODEL_REGISTRY = ModelRegistry()
