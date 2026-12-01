"""Evidence Extraction, OCR, Text Cross-Encoder Reranking & NLI Contradiction Detection.

Implements:
- Targeted BLIP-VQA & BLIP Image Captioning for each retrieved evidence image.
- Bonus 1: OCR extraction via RapidOCR (CPU ONNX, zero VRAM overhead) for signs/text in images.
- Bonus 2: Text Cross-Encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) over evidence cards.
- Bonus 3: Pairwise NLI Contradiction Detection (`cross-encoder/nli-MiniLM2-L6-H768`) before generation.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import threading
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BlipForConditionalGeneration,
    BlipForQuestionAnswering,
    BlipProcessor,
)

from src.config import (
    BLIP_CAPTION_MODEL_ID,
    BLIP_VQA_MODEL_ID,
    DEFAULT_CONTRADICTION_THRESHOLD,
    DEVICE,
    DTYPE,
    NLI_CONTRADICTION_MODEL_ID,
    TEXT_RERANKER_MODEL_ID,
)
from src.cache_manager import EvidenceDiskCache
from src.model_registry import MODEL_REGISTRY


@lru_cache(maxsize=512)
def _cached_ocr_text(file_path: str) -> str:
    """Run RapidOCR on a resized image (cached in memory) for fast CPU inference."""
    ocr_engine = _get_ocr_engine()
    if ocr_engine is None:
        return ""
    try:
        with Image.open(file_path) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((960, 960), Image.Resampling.BICUBIC)
            img_arr = np.array(rgb)
        result, _ = ocr_engine(img_arr)
        if not result:
            return ""
        # Each item: [box, text, confidence]
        texts = [item[1].strip() for item in result if len(item) >= 3 and float(item[2]) >= 0.55 and item[1].strip()]
        return " | ".join(texts[:8])
    except Exception:
        return ""


_OCR_ENGINE_LOCK = threading.Lock()
_OCR_ENGINE_SINGLETON: Any = False  # False = uninitialized, None = unavailable


def _get_ocr_engine() -> Any:
    global _OCR_ENGINE_SINGLETON
    if _OCR_ENGINE_SINGLETON is not False:
        return _OCR_ENGINE_SINGLETON
    with _OCR_ENGINE_LOCK:
        if _OCR_ENGINE_SINGLETON is not False:
            return _OCR_ENGINE_SINGLETON
        try:
            from rapidocr_onnxruntime import RapidOCR

            _OCR_ENGINE_SINGLETON = RapidOCR()
        except Exception:
            _OCR_ENGINE_SINGLETON = None
    return _OCR_ENGINE_SINGLETON


class EvidenceProcessor:
    """Extracts structured visual + textual evidence, reranks text evidence, and checks contradictions."""

    def __init__(self, preload_models: bool = False) -> None:
        self._lock = threading.Lock()

        self.caption_processor: BlipProcessor | None = None
        self.caption_model: BlipForConditionalGeneration | None = None

        self.vqa_processor: BlipProcessor | None = None
        self.vqa_model: BlipForQuestionAnswering | None = None

        self.rerank_tokenizer: Any = None
        self.rerank_model: Any = None

        self.nli_tokenizer: Any = None
        self.nli_model: Any = None
        self._nli_contradiction_idx: int = 0

        self.disk_cache = EvidenceDiskCache()

        if preload_models:
            self.ensure_caption_loaded()
            self.ensure_vqa_loaded()
            self.ensure_text_reranker_loaded()
            self.ensure_nli_loaded()

    def ensure_caption_loaded(self) -> None:
        if self.caption_model is not None:
            return

        def _load_cap() -> tuple[BlipProcessor, BlipForConditionalGeneration]:
            print(f"[Evidence] Đang nạp BLIP Captioning ({BLIP_CAPTION_MODEL_ID})...")
            proc = BlipProcessor.from_pretrained(BLIP_CAPTION_MODEL_ID)
            mdl = BlipForConditionalGeneration.from_pretrained(BLIP_CAPTION_MODEL_ID, dtype=DTYPE).to(DEVICE)
            mdl.eval()
            return proc, mdl

        self.caption_processor, self.caption_model = MODEL_REGISTRY.get_or_load("blip_caption", _load_cap)

    def ensure_vqa_loaded(self) -> None:
        if self.vqa_model is not None:
            return

        def _load_vqa() -> tuple[BlipProcessor, BlipForQuestionAnswering]:
            print(f"[Evidence] Đang nạp BLIP-VQA ({BLIP_VQA_MODEL_ID})...")
            proc = BlipProcessor.from_pretrained(BLIP_VQA_MODEL_ID)
            mdl = BlipForQuestionAnswering.from_pretrained(BLIP_VQA_MODEL_ID, dtype=DTYPE).to(DEVICE)
            mdl.eval()
            return proc, mdl

        self.vqa_processor, self.vqa_model = MODEL_REGISTRY.get_or_load("blip_vqa", _load_vqa)

    def ensure_text_reranker_loaded(self) -> None:
        if self.rerank_model is not None:
            return

        def _load_rerank() -> tuple[Any, Any]:
            print(f"[Evidence] Đang nạp Text Cross-Encoder ({TEXT_RERANKER_MODEL_ID}) trên CPU...")
            tok = AutoTokenizer.from_pretrained(TEXT_RERANKER_MODEL_ID)
            mdl = AutoModelForSequenceClassification.from_pretrained(TEXT_RERANKER_MODEL_ID).to("cpu")
            mdl.eval()
            return tok, mdl

        self.rerank_tokenizer, self.rerank_model = MODEL_REGISTRY.get_or_load("text_reranker", _load_rerank)

    def ensure_nli_loaded(self) -> None:
        if self.nli_model is not None:
            return

        def _load_nli() -> tuple[Any, Any]:
            print(f"[Evidence] Đang nạp NLI Contradiction Checker ({NLI_CONTRADICTION_MODEL_ID}) trên CPU...")
            tok = AutoTokenizer.from_pretrained(NLI_CONTRADICTION_MODEL_ID)
            mdl = AutoModelForSequenceClassification.from_pretrained(NLI_CONTRADICTION_MODEL_ID).to("cpu")
            mdl.eval()
            return tok, mdl

        self.nli_tokenizer, self.nli_model = MODEL_REGISTRY.get_or_load("nli_contradiction", _load_nli)

        # Detect label index for 'contradiction' dynamically from config.id2label
        id2label = getattr(self.nli_model.config, "id2label", {}) or {}
        for idx, label in id2label.items():
            if "contradict" in str(label).lower():
                self._nli_contradiction_idx = int(idx)
                break

    def generate_captions_batch(self, pil_images: list[Image.Image], cache_keys: list[str]) -> list[str]:
        """Generate BLIP captions in a single batched GPU pass with persistent disk cache."""
        results = [""] * len(pil_images)
        missing_idx: list[int] = []
        missing_imgs: list[Image.Image] = []
        for idx, (im, ck) in enumerate(zip(pil_images, cache_keys)):
            cached = self.disk_cache.get_caption(ck)
            if cached is not None:
                results[idx] = cached
            else:
                missing_idx.append(idx)
                missing_imgs.append(im)
        if missing_imgs:
            self.ensure_caption_loaded()
            MODEL_REGISTRY.touch("blip_caption")
            assert self.caption_processor is not None and self.caption_model is not None
            with self._lock, torch.inference_mode():
                inputs = self.caption_processor(images=missing_imgs, return_tensors="pt")
                inputs = {
                    k: (v.to(device=DEVICE, dtype=DTYPE) if v.is_floating_point() else v.to(DEVICE))
                    for k, v in inputs.items()
                }
                out_ids = self.caption_model.generate(**inputs, max_new_tokens=28, num_beams=1)
                decoded = self.caption_processor.batch_decode(out_ids, skip_special_tokens=True)
            for idx, cap in zip(missing_idx, decoded):
                c = cap.strip()
                self.disk_cache.set_caption(cache_keys[idx], c)
                results[idx] = c
        return results

    def answer_vqa_batch(self, pil_images: list[Image.Image], question: str) -> list[str]:
        """Run targeted BLIP-VQA across all Top-K candidate images in one batched GPU forward pass."""
        if not pil_images:
            return []
        self.ensure_vqa_loaded()
        assert self.vqa_processor is not None and self.vqa_model is not None
        with self._lock, torch.inference_mode():
            inputs = self.vqa_processor(
                images=pil_images,
                text=[question] * len(pil_images),
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            inputs = {
                k: (v.to(device=DEVICE, dtype=DTYPE) if v.is_floating_point() else v.to(DEVICE))
                for k, v in inputs.items()
            }
            out_ids = self.vqa_model.generate(**inputs, max_new_tokens=16, num_beams=1)
            return [a.strip() for a in self.vqa_processor.batch_decode(out_ids, skip_special_tokens=True)]

    def generate_caption(self, pil_image: Image.Image, cache_key: str) -> str:
        return self.generate_captions_batch([pil_image], [cache_key])[0]

    def answer_vqa(self, pil_image: Image.Image, question: str) -> str:
        return self.answer_vqa_batch([pil_image], question)[0]

    def score_text_reranker(self, question: str, evidence_texts: list[str]) -> list[float]:
        """Compute cross-encoder relevance logits (mapped via sigmoid to [0, 1]) for evidence texts."""
        if not evidence_texts:
            return []
        self.ensure_text_reranker_loaded()
        assert self.rerank_tokenizer is not None and self.rerank_model is not None
        with self._lock, torch.inference_mode():
            pairs_q = [question] * len(evidence_texts)
            encoded = self.rerank_tokenizer(
                pairs_q,
                evidence_texts,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to("cpu")
            logits = self.rerank_model(**encoded).logits.squeeze(-1)
            probs = torch.sigmoid(logits).float().cpu().tolist()
            if isinstance(probs, float):
                return [probs]
            return [float(p) for p in probs]

    def check_contradictions(
        self,
        evidence_items: list[dict[str, Any]],
        question: str,
        threshold: float = DEFAULT_CONTRADICTION_THRESHOLD,
    ) -> dict[str, Any]:
        """Detect pairwise contradictions across top evidence answers/captions using NLI."""
        if len(evidence_items) < 2:
            return {"has_contradiction": False, "max_contradiction_prob": 0.0, "conflicts": []}

        # For text/sign reading questions, OCR is far more reliable than BLIP-VQA
        # (e.g., upside-down or stylized signs that BLIP-VQA misreads).
        q_low = (question or "").lower()
        is_text_question = any(
            kw in q_low
            for kw in ("text", "written", "sign", "word", "letter", "read", "say", "label", "number")
        )

        # Build concise answer statements from high-confidence evidence only.
        # Avoid feeding full image captions from different photos into NLI,
        # since distinct background scenes cause false-positive contradictions.
        statements: list[tuple[str, str, str]] = []
        for item in evidence_items[:3]:
            if item.get("blip_score", 0.0) < 0.30 and item.get("news_text_score", 0.0) < 0.70:
                continue
            cid = item["citation_id"]
            ocr_txt = item.get("ocr_text", "").strip()
            vqa_ans = item.get("vqa_answer", "").strip()
            effective_ans = ocr_txt if (is_text_question and ocr_txt) else vqa_ans
            if not effective_ans:
                continue
            stmt = f"For the question '{question}', the answer is {effective_ans}."
            statements.append((cid, effective_ans.lower(), stmt))

        # Quick lexical check for direct yes/no polarity conflict on top evidence
        yes_ids = [
            it["citation_id"]
            for it in evidence_items[:3]
            if it.get("vqa_answer", "").strip().lower() in ("yes", "true")
            and it.get("blip_score", 0.0) >= 0.45
        ]
        no_ids = [
            it["citation_id"]
            for it in evidence_items[:3]
            if it.get("vqa_answer", "").strip().lower() in ("no", "false")
            and it.get("blip_score", 0.0) >= 0.45
        ]

        pairs_a: list[str] = []
        pairs_b: list[str] = []
        pair_meta: list[tuple[str, str]] = []
        has_agreement = False
        for i in range(len(statements)):
            for j in range(i + 1, len(statements)):
                ans_a, ans_b = statements[i][1], statements[j][1]
                if ans_a == ans_b or ans_a in ans_b or ans_b in ans_a:
                    has_agreement = True
                    continue
                pairs_a.append(statements[i][2])
                pairs_b.append(statements[j][2])
                pair_meta.append((statements[i][0], statements[j][0]))

        conflicts: list[dict[str, Any]] = []
        max_prob = 0.0
        if pairs_a:
            self.ensure_nli_loaded()
            assert self.nli_tokenizer is not None and self.nli_model is not None

            with self._lock, torch.inference_mode():
                encoded = self.nli_tokenizer(
                    pairs_a,
                    pairs_b,
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                ).to("cpu")
                logits = self.nli_model(**encoded).logits.float()
                probs = torch.softmax(logits, dim=-1)[:, self._nli_contradiction_idx].cpu().tolist()

            for (cid_a, cid_b), p in zip(pair_meta, probs):
                p_val = float(p)
                if p_val > max_prob:
                    max_prob = p_val
                if p_val >= threshold:
                    conflicts.append(
                        {
                            "pair": f"{cid_a} vs {cid_b}",
                            "contradiction_prob": round(p_val, 3),
                            "reason": "NLI semantic contradiction",
                        }
                    )

        if yes_ids and no_ids:
            max_prob = max(max_prob, 0.90)
            conflicts.append(
                {
                    "pair": f"{yes_ids[0]} vs {no_ids[0]}",
                    "contradiction_prob": 0.90,
                    "reason": "Direct Yes/No VQA polarity conflict",
                }
            )

        # Only trigger hard contradiction if there is a direct Yes/No conflict
        # or no corroborating agreement among the top high-confidence evidence.
        has_hard_contradiction = bool(yes_ids and no_ids) or (len(conflicts) > 0 and not has_agreement)
        return {
            "has_contradiction": has_hard_contradiction,
            "max_contradiction_prob": round(max_prob, 3),
            "conflicts": conflicts,
        }

    def build_evidence_table(
        self,
        candidates: list[dict[str, Any]],
        question_en: str,
        enable_caption: bool = True,
        enable_vqa: bool = True,
        enable_ocr: bool = True,
        enable_text_rerank: bool = True,
        enable_contradiction_check: bool = True,
        contradiction_threshold: float = DEFAULT_CONTRADICTION_THRESHOLD,
    ) -> dict[str, Any]:
        """Extract evidence (Caption, VQA, OCR), optionally rerank via Cross-Encoder, and check NLI conflicts."""
        t0 = time.perf_counter()
        enriched: list[dict[str, Any]] = []
        if not candidates:
            return {
                "evidence_items": [],
                "contradiction": {"has_contradiction": False, "max_contradiction_prob": 0.0, "conflicts": []},
                "evidence_ms": 0.0,
            }

        pil_imgs: list[Image.Image] = []
        cache_keys: list[str] = []
        file_paths: list[str] = []
        for cand in candidates:
            fp = cand["file_path"]
            file_paths.append(fp)
            cache_keys.append(str(cand["image_id"]))
            with Image.open(fp) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail((448, 448), Image.Resampling.BICUBIC)
                pil_imgs.append(rgb.copy())

        # Run OCR in parallel on CPU ONLY for images missing from the persistent Disk Cache
        ocr_texts = [""] * len(file_paths)
        ocr_missing: list[tuple[int, str, str]] = []
        if enable_ocr:
            for idx, (fp, ck) in enumerate(zip(file_paths, cache_keys)):
                cached_ocr = self.disk_cache.get_ocr(ck)
                if cached_ocr is not None:
                    ocr_texts[idx] = cached_ocr
                else:
                    ocr_missing.append((idx, fp, ck))

        ocr_future = None
        ocr_pool = ThreadPoolExecutor(max_workers=min(4, len(ocr_missing))) if ocr_missing else None
        if ocr_pool is not None:
            ocr_future = [(idx, ck, ocr_pool.submit(_cached_ocr_text, fp)) for idx, fp, ck in ocr_missing]

        captions = (
            self.generate_captions_batch(pil_imgs, cache_keys)
            if enable_caption
            else [(c["kb_captions"][0] if c.get("kb_captions") else "") for c in candidates]
        )
        vqa_answers = (
            self.answer_vqa_batch(pil_imgs, question_en)
            if enable_vqa
            else [""] * len(candidates)
        )
        if ocr_pool is not None and ocr_future is not None:
            for idx, ck, fut in ocr_future:
                val = fut.result()
                self.disk_cache.set_ocr(ck, val)
                ocr_texts[idx] = val
            ocr_pool.shutdown(wait=False)

        for cand, caption, vqa_answer, ocr_text in zip(candidates, captions, vqa_answers, ocr_texts):

            news_claim = cand.get("claim", "").strip()
            news_label = cand.get("label", "").strip()
            news_ev_list = cand.get("text_evidence") or []
            news_ev = news_ev_list[0].strip() if news_ev_list else cand.get("ruling_outline", "").strip()
            kb_ref = cand["kb_captions"][0] if cand.get("kb_captions") else ""
            objects_str = ", ".join(cand.get("categories", [])[:6])
            card_parts: list[str] = []
            if news_claim:
                card_parts.append(f"News Claim: {news_claim}.")
            if news_label:
                card_parts.append(f"Fact-Check Verdict: {news_label}.")
            if news_ev:
                card_parts.append(f"News Evidence: {news_ev[:260]}.")
            card_parts.append(f"Visual Caption: {caption}.")
            if not news_claim and kb_ref:
                card_parts.append(f"KB Description: {kb_ref}.")
            if objects_str and not news_claim:
                card_parts.append(f"Objects: {objects_str}.")
            if vqa_answer:
                card_parts.append(f"VQA Answer: {vqa_answer}.")
            if ocr_text:
                card_parts.append(f"OCR Text: {ocr_text}.")
            evidence_card = " ".join(card_parts)

            item = dict(cand)
            item["caption"] = caption
            item["vqa_answer"] = vqa_answer
            item["ocr_text"] = ocr_text
            item["evidence_card"] = evidence_card
            item["text_rerank_score"] = 0.0
            enriched.append(item)

        if enable_text_rerank and enriched:
            text_scores = self.score_text_reranker(
                question=question_en,
                evidence_texts=[it["evidence_card"] for it in enriched],
            )
            for it, ts in zip(enriched, text_scores):
                it["text_rerank_score"] = round(ts, 4)
                # Blend visual+IDF+multilingual score with English cross-encoder score.
                # For Vietnamese KB records, keep higher weight (0.75) on visual_score so English
                # cross-encoder overlap on generic words ("Vietnam", "children", "game") doesn't
                # override IDF-weighted specific Vietnamese terms (e.g. "thả diều").
                if it.get("category_vi"):
                    w_text = 0.25
                elif it.get("claim"):
                    w_text = 0.55
                else:
                    w_text = 0.35
                it["combined_evidence_score"] = round((1.0 - w_text) * it["visual_score"] + w_text * ts, 4)
            enriched.sort(key=lambda x: x["combined_evidence_score"], reverse=True)
        else:
            for it in enriched:
                it["combined_evidence_score"] = round(it["visual_score"], 4)

        # Assign standardized citation IDs [IMG-01], [IMG-02], ...
        for idx, it in enumerate(enriched, start=1):
            it["citation_id"] = f"[IMG-{idx:02d}]"

        contradiction_info = (
            self.check_contradictions(enriched, question_en, threshold=contradiction_threshold)
            if enable_contradiction_check
            else {"has_contradiction": False, "max_contradiction_prob": 0.0, "conflicts": []}
        )

        evidence_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "evidence_items": enriched,
            "contradiction": contradiction_info,
            "evidence_ms": round(evidence_ms, 2),
        }
