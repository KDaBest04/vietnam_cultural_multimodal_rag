"""Visual Retrieval & Reranking Module (CLIP + FAISS + BLIP-ITM) for Multimodal RAG.

Reuses the offline FAISS index and CLIP embeddings from Project 1, adding
standardized source identifiers (`COCO-val2017#<image_id>`) for grounded citations.
"""

from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
import json
import math
import re
import threading
import time
from typing import Any
import unicodedata

import faiss
import numpy as np
from PIL import Image
import requests
import torch
from transformers import (
    AutoModel,
    AutoTokenizer,
    BlipForImageTextRetrieval,
    BlipProcessor,
    CLIPModel,
    CLIPProcessor,
)

from src.config import (
    BLIP_BATCH_SIZE,
    BLIP_ITM_MODEL_ID,
    CLIP_MODEL_ID,
    DEFAULT_BLIP_WEIGHT,
    DEFAULT_CLIP_WEIGHT,
    DEFAULT_TOP_K_EVIDENCE,
    DEFAULT_TOP_N_CANDIDATES,
    DEVICE,
    DTYPE,
    FAISS_INDEX_PATH,
    FAISS_TEXT_INDEX_PATH,
    INDEX_META_PATH,
    METADATA_PATH,
    MULTILINGUAL_TEXT_MODEL_ID,
    PROJECT_ROOT,
)
from src.model_registry import MODEL_REGISTRY

VIETNAMESE_CHARS_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)

_TRANSLATION_CACHE: OrderedDict[str, str] = OrderedDict()
_TRANSLATION_LOCK = threading.Lock()
_HTTP_SESSION = requests.Session()
_GOOGLE_COOLDOWN_UNTIL: float = 0.0
_MYMEMORY_COOLDOWN_UNTIL: float = 0.0


def extract_tensor(output: Any) -> torch.Tensor:
    """Safely extract feature tensor across transformers versions."""
    if isinstance(output, torch.Tensor):
        return output
    for attr in ("image_embeds", "text_embeds", "pooler_output", "last_hidden_state"):
        val = getattr(output, attr, None)
        if isinstance(val, torch.Tensor):
            return val
    raise TypeError(f"Unexpected CLIP output type: {type(output)}")


def minmax_normalize(scores: np.ndarray) -> np.ndarray:
    """Min-Max normalize a 1D score array to [0, 1] safely."""
    if scores.size == 0:
        return scores.astype(np.float32)
    s_min = float(np.min(scores))
    s_max = float(np.max(scores))
    span = s_max - s_min
    if span < 1e-8:
        return np.full_like(scores, 0.5, dtype=np.float32)
    return ((scores - s_min) / span).astype(np.float32)


def _strip_accents(text: str) -> str:
    """Fold Vietnamese diacritics to ASCII for accent-insensitive keyword matching."""
    s = (text or "").lower().replace("đ", "d")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", s).strip()


def _clean_keyword_core(text: str) -> str:
    """Normalize cultural keyword by stripping diacritics and trailing generic suffixes like 'viet nam'."""
    s = _strip_accents(text)
    for suffix in (" viet nam", " vietnam", " truyen thong", " co truyen"):
        if s.endswith(suffix) and len(s) - len(suffix) >= 4:
            s = s[: -len(suffix)].strip()
    return s


def looks_vietnamese(text: str) -> bool:
    """Heuristic check for Vietnamese diacritics."""
    return bool(VIETNAMESE_CHARS_RE.search(text or ""))


def _translate_via_providers(text: str, sl: str, tl: str) -> str:
    """Fast keep-alive translation (Google gtx primary, MyMemory fallback for <=450 chars)."""
    global _GOOGLE_COOLDOWN_UNTIL, _MYMEMORY_COOLDOWN_UNTIL

    key = (text or "").strip()
    if not key:
        return text

    cache_key = f"{sl}2{tl}::{key}"
    with _TRANSLATION_LOCK:
        cached = _TRANSLATION_CACHE.get(cache_key)
        if cached is not None:
            _TRANSLATION_CACHE.move_to_end(cache_key)
            return cached

    translated: str | None = None
    now = time.time()

    # 1. Google gtx FIRST: ~250-500ms with Session keep-alive and supports long contexts up to ~4500 chars
    if now >= _GOOGLE_COOLDOWN_UNTIL:
        try:
            resp = _HTTP_SESSION.get(
                "https://translate.googleapis.com/translate_a/single",
                params={"client": "gtx", "sl": sl, "tl": tl, "dt": "t", "q": key},
                timeout=3,
            )
            if resp.status_code == 429:
                _GOOGLE_COOLDOWN_UNTIL = time.time() + 180.0
            elif resp.status_code == 200:
                data = resp.json()
                if isinstance(data, list) and data and isinstance(data[0], list):
                    joined = "".join(seg[0] for seg in data[0] if seg and seg[0]).strip()
                    if joined:
                        translated = joined
        except Exception:
            pass

    # 2. MyMemory fallback ONLY for short strings (MyMemory hard-rejects > 500 chars)
    if not translated and len(key) <= 450 and now >= _MYMEMORY_COOLDOWN_UNTIL:
        try:
            resp = _HTTP_SESSION.get(
                "https://api.mymemory.translated.net/get",
                params={"q": key, "langpair": f"{sl}|{tl}"},
                timeout=3,
            )
            if resp.status_code == 429:
                _MYMEMORY_COOLDOWN_UNTIL = time.time() + 300.0
            elif resp.status_code == 200:
                payload = resp.json()
                candidate = ((payload.get("responseData") or {}).get("translatedText") or "").strip()
                if payload.get("responseStatus") == 429 or "MYMEMORY WARNING" in candidate.upper() or "QUERY LENGTH LIMIT" in candidate.upper():
                    _MYMEMORY_COOLDOWN_UNTIL = time.time() + 300.0
                elif candidate:
                    translated = candidate
        except Exception:
            pass

    if translated and translated.lower() != key.lower():
        with _TRANSLATION_LOCK:
            _TRANSLATION_CACHE[cache_key] = translated
            if len(_TRANSLATION_CACHE) > 1024:
                _TRANSLATION_CACHE.popitem(last=False)
        return translated
    return text


def translate_vi_to_en(text: str) -> str:
    """Translate Vietnamese text to English using fast keep-alive providers."""
    return _translate_via_providers(text, sl="vi", tl="en")


def translate_en_to_vi(text: str) -> str:
    """Translate English text to Vietnamese using fast keep-alive providers."""
    return _translate_via_providers(text, sl="en", tl="vi")


@lru_cache(maxsize=2048)
def load_resized_rgb(rel_path: str, max_side: int = 384) -> Image.Image:
    """Load an image as RGB and resize thumbnail in RAM for fast vision inference."""
    full_path = PROJECT_ROOT / rel_path
    with Image.open(full_path) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((max_side, max_side), Image.Resampling.BICUBIC)
        return rgb.copy()


class VisualRetriever:
    """CLIP + FAISS + BLIP-ITM retriever over the image knowledge base."""

    def __init__(self, preload_blip: bool = True) -> None:
        if not FAISS_INDEX_PATH.exists() or not METADATA_PATH.exists():
            raise FileNotFoundError(
                f"Không tìm thấy {FAISS_INDEX_PATH} hoặc {METADATA_PATH}. "
                "Hãy đảm bảo đã copy data/metadata.json và artifacts/ từ dự án nền."
            )

        self._gpu_lock = threading.Lock()
        self.records: list[dict[str, Any]] = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        for rec in self.records:
            rec.setdefault("source", f"MOCHEG-Snopes#claim-{rec.get('claim_id', rec['image_id'])}")

        # Precompute lightweight Unicode token sets & normalized cultural keywords for exact-phrase recall
        self._news_token_sets: list[set[str]] = []
        self._record_keywords: list[str] = []
        for rec in self.records:
            qa_blob = " ".join(f"{q.get('question', '')} {q.get('answer', '')}" for q in rec.get("qa_pairs", []))
            blob = " ".join(
                [
                    rec.get("category_vi", ""),
                    rec.get("keyword", ""),
                    rec.get("claim", ""),
                    rec.get("ruling_outline", ""),
                    " ".join(rec.get("text_evidence", [])[:2]),
                    qa_blob,
                ]
            ).lower()
            self._news_token_sets.append(
                {w for w in re.findall(r"\w+", blob) if len(w) >= 2}
            )
            self._record_keywords.append(_clean_keyword_core(rec.get("keyword", "") or ""))

        # Compute corpus-level IDF weights so rare specific terms (e.g. "thả", "diều")
        # strongly outweigh ubiquitous domain words (e.g. "Việt", "Nam", "trò", "chơi").
        doc_freq: dict[str, int] = {}
        for tok_set in self._news_token_sets:
            for tok in tok_set:
                doc_freq[tok] = doc_freq.get(tok, 0) + 1
        num_docs = max(len(self._news_token_sets), 1)
        self._token_idf: dict[str, float] = {
            tok: math.log((num_docs + 1.0) / (df + 1.0)) + 1.0
            for tok, df in doc_freq.items()
        }

        self.index = faiss.read_index(str(FAISS_INDEX_PATH))
        self.text_index = (
            faiss.read_index(str(FAISS_TEXT_INDEX_PATH))
            if FAISS_TEXT_INDEX_PATH.exists()
            else None
        )
        self.index_meta: dict[str, Any] = (
            json.loads(INDEX_META_PATH.read_text(encoding="utf-8"))
            if INDEX_META_PATH.exists()
            else {"num_indexed": self.index.ntotal, "faiss_disk_mb": 0.0}
        )

        def _load_clip() -> tuple[Any, Any]:
            print(f"[Retriever] Đang nạp CLIP ({CLIP_MODEL_ID}) trên {DEVICE.upper()}...")
            proc = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
            mdl = CLIPModel.from_pretrained(CLIP_MODEL_ID, dtype=DTYPE).to(DEVICE)
            mdl.eval()
            return proc, mdl

        self.clip_processor, self.clip_model = MODEL_REGISTRY.get_or_load("clip", _load_clip)

        # Optional Multilingual Text Encoder when faiss_text.index is 384-d (paraphrase-multilingual-MiniLM-L12-v2)
        # Keep on CPU (single-query encode takes ~15ms) to preserve GPU VRAM headroom for Qwen2.5-3B + BLIP.
        self.mt_tokenizer: Any = None
        self.mt_model: Any = None
        if self.text_index is not None and self.text_index.d != 512:
            def _load_mt() -> tuple[Any, Any]:
                print(f"[Retriever] Đang nạp Multilingual Text Encoder ({MULTILINGUAL_TEXT_MODEL_ID}) trên CPU...")
                tok = AutoTokenizer.from_pretrained(MULTILINGUAL_TEXT_MODEL_ID)
                mdl = AutoModel.from_pretrained(MULTILINGUAL_TEXT_MODEL_ID).to("cpu")
                mdl.eval()
                return tok, mdl

            self.mt_tokenizer, self.mt_model = MODEL_REGISTRY.get_or_load("multilingual_text", _load_mt)

        self.blip_processor: BlipProcessor | None = None
        self.blip_model: BlipForImageTextRetrieval | None = None

        if preload_blip:
            self.ensure_blip_loaded()

    def ensure_blip_loaded(self) -> None:
        if self.blip_model is not None and self.blip_processor is not None:
            return

        def _load_blip_itm() -> tuple[BlipProcessor, BlipForImageTextRetrieval]:
            print(f"[Retriever] Đang nạp BLIP-ITM ({BLIP_ITM_MODEL_ID}) trên {DEVICE.upper()}...")
            proc = BlipProcessor.from_pretrained(BLIP_ITM_MODEL_ID)
            mdl = BlipForImageTextRetrieval.from_pretrained(BLIP_ITM_MODEL_ID, dtype=DTYPE).to(DEVICE)
            mdl.eval()
            return proc, mdl

        self.blip_processor, self.blip_model = MODEL_REGISTRY.get_or_load("blip_itm", _load_blip_itm)

    def _encode_text(self, query_text: str) -> np.ndarray:
        with self._gpu_lock, torch.inference_mode():
            inputs = self.clip_processor(
                text=[query_text],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            )
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
            feats = extract_tensor(self.clip_model.get_text_features(**inputs)).float()
            feats = feats / torch.linalg.norm(feats, dim=-1, keepdim=True).clamp(min=1e-12)
            return np.ascontiguousarray(feats.cpu().numpy(), dtype=np.float32)

    def _encode_multilingual_text(self, query_text: str) -> np.ndarray:
        assert self.mt_tokenizer is not None and self.mt_model is not None
        with torch.inference_mode():
            enc = self.mt_tokenizer(
                [query_text],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to("cpu")
            out = self.mt_model(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            pooled = pooled / torch.linalg.norm(pooled, dim=-1, keepdim=True).clamp(min=1e-12)
            return np.ascontiguousarray(pooled.cpu().numpy(), dtype=np.float32)

    def retrieve(
        self,
        question: str,
        top_n: int = DEFAULT_TOP_N_CANDIDATES,
        top_k: int = DEFAULT_TOP_K_EVIDENCE,
        use_blip_rerank: bool = True,
        clip_weight: float = DEFAULT_CLIP_WEIGHT,
        blip_weight: float = DEFAULT_BLIP_WEIGHT,
        auto_translate_vi: bool = True,
        use_idf: bool = True,
    ) -> dict[str, Any]:
        """Retrieve Top-K candidate evidence images for a natural language question."""
        raw_q = (question or "").strip()
        if not raw_q:
            return {"candidates": [], "effective_query": "", "translated": False, "clip_ms": 0.0, "blip_ms": 0.0}

        translated = False
        effective_q = raw_q
        if auto_translate_vi and looks_vietnamese(raw_q):
            tr = translate_vi_to_en(raw_q)
            if tr and tr.lower() != raw_q.lower():
                effective_q = tr
                translated = True

        visual_query = effective_q
        t0 = time.perf_counter()
        q_vec_vis = self._encode_text(f"a photo of {visual_query}")
        pool_size = min(max(top_k, top_n), self.index.ntotal)
        vis_scores_2d, vis_indices_2d = self.index.search(q_vec_vis, pool_size)

        if self.text_index is not None and self.text_index.ntotal == self.index.ntotal:
            # For Vietnamese cultural KB (384-d multilingual index), if user asks in English,
            # also translate EN -> VI so lexical + multilingual retrieval matches Vietnamese metadata accurately.
            query_for_text_idx = raw_q
            if self.mt_model is not None:
                if auto_translate_vi and not looks_vietnamese(raw_q):
                    vi_q = translate_en_to_vi(raw_q)
                    if vi_q and vi_q.lower() != raw_q.lower():
                        query_for_text_idx = vi_q
                q_vec_txt = self._encode_multilingual_text(query_for_text_idx)
            else:
                q_vec_txt = self._encode_text(effective_q)
            txt_scores_2d, txt_indices_2d = self.text_index.search(q_vec_txt, pool_size)

            # Fast Unicode lexical recall (Vietnamese + English) over cultural descriptions & QA pairs
            _lex_stop = {
                "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
                "did", "does", "has", "have", "had", "what", "who", "when", "where", "which",
                "about", "into", "over", "after", "before", "news", "evidence", "visual",
                "claim", "show", "says", "said", "supported", "refuted", "according", "photo",
                "của", "và", "là", "có", "trong", "cho", "với", "này", "được", "các", "một",
                "những", "về", "như", "thế", "nào", "gì", "không", "ảnh", "hình", "bức", "nói",
            }
            q_toks = {
                w
                for w in re.findall(r"\w+", f"{raw_q} {effective_q} {query_for_text_idx}".lower())
                if len(w) >= 2 and w not in _lex_stop
            }
            lex_scores_all = np.zeros(len(self.records), dtype=np.float32)
            lex_top_ids: list[int] = []
            q_phrase_blob = _strip_accents(f"{raw_q} {query_for_text_idx}")
            if q_toks:
                q_idf_sum = (
                    (sum(self._token_idf.get(t, 1.0) for t in q_toks) or 1.0)
                    if use_idf
                    else float(len(q_toks))
                )
                for r_i, tok_set in enumerate(self._news_token_sets):
                    score_i = 0.0
                    if tok_set:
                        matched = q_toks & tok_set
                        if matched:
                            if use_idf:
                                score_i = sum(self._token_idf.get(t, 1.0) for t in matched) / q_idf_sum
                            else:
                                score_i = len(matched) / q_idf_sum
                    # Accent-insensitive exact-phrase boost for Vietnamese cultural keywords
                    # (handles mixed-accent dataset keywords like "ao ba ba" vs "áo bà ba").
                    kw_i = self._record_keywords[r_i]
                    if kw_i and len(kw_i) >= 4 and kw_i in q_phrase_blob:
                        score_i += 2.0
                    if score_i > 0.0:
                        lex_scores_all[r_i] = score_i
                top_lex = np.argsort(-lex_scores_all)[: min(pool_size, 15)]
                lex_top_ids = [int(i) for i in top_lex if lex_scores_all[int(i)] > 0.0]

            # Merge candidate pools: lexical news hits first, then CLIP news-text, then CLIP visual
            merged_ids: list[int] = []
            seen: set[int] = set()
            for idx_arr in (lex_top_ids, txt_indices_2d[0], vis_indices_2d[0]):
                for idx_val in idx_arr:
                    iv = int(idx_val)
                    if iv >= 0 and iv not in seen:
                        seen.add(iv)
                        merged_ids.append(iv)
            # Limit merged pool to keep BLIP-ITM latency fast (<600ms)
            merged_ids = merged_ids[: min(len(merged_ids), max(pool_size, 18))]
            cand_indices = np.array(merged_ids, dtype=np.int64)

            vis_map = {int(i): float(s) for i, s in zip(vis_indices_2d[0], vis_scores_2d[0])}
            txt_map = {int(i): float(s) for i, s in zip(txt_indices_2d[0], txt_scores_2d[0])}
            clip_scores_list: list[float] = []
            news_scores_list: list[float] = []
            lex_scores_list: list[float] = []
            qv = q_vec_vis[0]
            qt = q_vec_txt[0]
            for iv in merged_ids:
                if iv in vis_map:
                    clip_scores_list.append(vis_map[iv])
                else:
                    vec = self.index.reconstruct(iv)
                    clip_scores_list.append(float(np.dot(qv, vec)))
                if iv in txt_map:
                    news_scores_list.append(txt_map[iv])
                else:
                    tvec = self.text_index.reconstruct(iv)
                    news_scores_list.append(float(np.dot(qt, tvec)))
                lex_scores_list.append(float(lex_scores_all[iv]))
            clip_scores = np.array(clip_scores_list, dtype=np.float32)
            news_text_scores = np.array(news_scores_list, dtype=np.float32)
            lex_scores = np.array(lex_scores_list, dtype=np.float32)
        else:
            clip_scores = vis_scores_2d[0].astype(np.float32)
            cand_indices = vis_indices_2d[0].astype(np.int64)
            news_text_scores = np.zeros_like(clip_scores, dtype=np.float32)
            lex_scores = np.zeros_like(clip_scores, dtype=np.float32)

        clip_ms = (time.perf_counter() - t0) * 1000.0
        clip_norm = minmax_normalize(clip_scores)
        news_norm = minmax_normalize(news_text_scores) if np.any(news_text_scores > 0) else np.zeros_like(clip_norm)
        lex_norm = minmax_normalize(lex_scores) if np.any(lex_scores > 0) else np.zeros_like(clip_norm)

        blip_ms = 0.0
        if use_blip_rerank and len(cand_indices) > 0:
            self.ensure_blip_loaded()
            assert self.blip_processor is not None and self.blip_model is not None

            t1 = time.perf_counter()
            pil_images = [load_resized_rgb(self.records[int(i)]["file_path"]) for i in cand_indices]
            probs_list: list[np.ndarray] = []
            for start in range(0, len(pil_images), BLIP_BATCH_SIZE):
                sub_imgs = pil_images[start : start + BLIP_BATCH_SIZE]
                sub_texts = [effective_q] * len(sub_imgs)
                inputs = self.blip_processor(
                    images=sub_imgs,
                    text=sub_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                )
                with self._gpu_lock, torch.inference_mode():
                    inputs = {
                        k: (v.to(device=DEVICE, dtype=DTYPE) if v.is_floating_point() else v.to(DEVICE))
                        for k, v in inputs.items()
                    }
                    outputs = self.blip_model(**inputs)
                    itm_logits = outputs.itm_score.float()
                    probs = torch.softmax(itm_logits, dim=-1)[:, 1]
                    probs_list.append(probs.cpu().numpy().astype(np.float32))
            blip_scores = np.concatenate(probs_list, axis=0)
            blip_ms = (time.perf_counter() - t1) * 1000.0

            blip_norm = minmax_normalize(blip_scores)
            w_sum = clip_weight + blip_weight
            wc = clip_weight / w_sum if w_sum > 1e-8 else 0.3
            wb = blip_weight / w_sum if w_sum > 1e-8 else 0.7
            if self.text_index is not None and np.any(news_text_scores > 0):
                # Hybrid Visual News score: Visual (CLIP+BLIP-ITM) + News Metadata Semantic + Lexical Match
                if np.any(lex_scores > 0):
                    visual_scores = 0.35 * (wc * clip_norm + wb * blip_norm) + 0.25 * news_norm + 0.40 * lex_norm
                else:
                    visual_scores = 0.55 * (wc * clip_norm + wb * blip_norm) + 0.45 * news_norm
            else:
                visual_scores = wc * clip_norm + wb * blip_norm
            order = np.argsort(-visual_scores)[:top_k]
        else:
            blip_scores = np.zeros_like(clip_scores)
            visual_scores = (
                0.50 * clip_norm + 0.50 * news_norm
                if (self.text_index is not None and np.any(news_text_scores > 0))
                else clip_scores.copy()
            )
            order = np.argsort(-visual_scores)[: min(top_k, len(cand_indices))]

        candidates: list[dict[str, Any]] = []
        for rank_idx, pool_pos in enumerate(order, start=1):
            rec_idx = int(cand_indices[pool_pos])
            rec = self.records[rec_idx]
            candidates.append(
                {
                    "rank": rank_idx,
                    "image_id": rec["image_id"],
                    "claim_id": rec.get("claim_id", ""),
                    "file_name": rec["file_name"],
                    "file_path": str(PROJECT_ROOT / rec["file_path"]),
                    "rel_path": rec["file_path"],
                    "source": rec.get("source", f"VietCulturalVQA#{rec.get('claim_id', rec['image_id'])}"),
                    "snopes_url": rec.get("snopes_url", ""),
                    "category_vi": rec.get("category_vi", ""),
                    "keyword": rec.get("keyword", ""),
                    "qa_pairs": rec.get("qa_pairs", []),
                    "claim": rec.get("claim", ""),
                    "label": rec.get("label", ""),
                    "ruling_outline": rec.get("ruling_outline", ""),
                    "text_evidence": rec.get("text_evidence", []),
                    "topics": rec.get("topics", []),
                    "categories": rec.get("categories", []),
                    "kb_captions": rec.get("captions", []),
                    "clip_score": float(clip_scores[pool_pos]),
                    "news_text_score": float(news_text_scores[pool_pos]),
                    "blip_score": float(blip_scores[pool_pos]),
                    "visual_score": float(visual_scores[pool_pos]),
                }
            )

        return {
            "candidates": candidates,
            "raw_query": raw_q,
            "effective_query": effective_q,
            "translated": translated,
            "clip_ms": round(clip_ms, 2),
            "blip_ms": round(blip_ms, 2),
        }
