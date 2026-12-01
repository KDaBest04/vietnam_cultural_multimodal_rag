"""End-to-End Grounded Multimodal RAG Pipeline (Retrieval + Evidence + Abstention + FLAN-T5 Citations)."""

from __future__ import annotations

import json
from pathlib import Path
import re
import threading
import time
from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    LogitsProcessor,
    LogitsProcessorList,
)

from src.config import (
    DATA_DIR,
    DEFAULT_BLIP_WEIGHT,
    DEFAULT_CLIP_WEIGHT,
    DEFAULT_CONTRADICTION_THRESHOLD,
    DEFAULT_MIN_BLIP_SCORE,
    DEFAULT_MIN_CLIP_SCORE,
    DEFAULT_MIN_NEWS_TEXT_SCORE,
    DEFAULT_MIN_TEXT_RERANK_SCORE,
    DEFAULT_TOP_K_EVIDENCE,
    DEFAULT_TOP_N_CANDIDATES,
    DEVICE,
    GENERATOR_LOAD_IN_4BIT,
    GENERATOR_MODEL_ID,
    MAX_CONTEXT_CHARS,
    MAX_NEW_TOKENS,
    T5_DTYPE,
)
from src.cache_manager import QueryResultCache
from src.evidence import EvidenceProcessor
from src.model_registry import MODEL_REGISTRY
from src.retriever import (
    VIETNAMESE_CHARS_RE,
    VisualRetriever,
    _clean_keyword_core,
    _strip_accents,
    looks_vietnamese,
    translate_en_to_vi,
    translate_vi_to_en,
)

CITATION_RE = re.compile(r"\[IMG-\d{2}\]")
# Block non-Latin foreign scripts (CJK, Cyrillic like Russian 'и', Arabic, Thai, Hangul) during Vietnamese decoding
CJK_CHAR_RE = re.compile(
    r"[\u0400-\u04ff\u0600-\u06ff\u0e00-\u0e7f\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]"
)
CULTURAL_KB_PATH = DATA_DIR / "viet_cultural_raw" / "cultural_kb" / "vietnamese_cultural_knowledge.json"
_CULTURAL_KB_CACHE: dict[str, str] | None = None


class _SuppressCJKLogitsProcessor(LogitsProcessor):
    """Mask CJK (Chinese/Japanese/Korean) token IDs during Vietnamese decoding to prevent Qwen CJK leakage."""

    def __init__(self, tokenizer: Any) -> None:
        vocab = tokenizer.get_vocab()
        cjk_ids = [
            tid
            for tid in range(len(vocab))
            if CJK_CHAR_RE.search(tokenizer.decode([tid], skip_special_tokens=True))
        ]
        self._cjk_ids_cpu = torch.tensor(cjk_ids, dtype=torch.long) if cjk_ids else None
        self._cjk_ids_by_device: dict[str, torch.Tensor] = {}

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self._cjk_ids_cpu is None:
            return scores
        dev_key = str(scores.device)
        idx = self._cjk_ids_by_device.get(dev_key)
        if idx is None:
            idx = self._cjk_ids_cpu.to(scores.device)
            self._cjk_ids_by_device[dev_key] = idx
        scores[:, idx] = -float("inf")
        return scores


def _is_mostly_vietnamese(text: str) -> bool:
    """True only when text genuinely remains untranslated Vietnamese (ignores isolated proper nouns like 'Phở')."""
    if not text:
        return False
    vn_chars = len(VIETNAMESE_CHARS_RE.findall(text))
    alpha_chars = sum(1 for ch in text if ch.isalpha())
    return vn_chars >= 12 and (vn_chars / max(alpha_chars, 1)) >= 0.04


def _load_cultural_kb_entries() -> dict[str, str]:
    """Load optional structured cultural_kb entries (phở, áo dài, Tết Nguyên Đán, ...)."""
    global _CULTURAL_KB_CACHE
    if _CULTURAL_KB_CACHE is not None:
        return _CULTURAL_KB_CACHE
    entries: dict[str, str] = {}
    if CULTURAL_KB_PATH.exists():
        try:
            raw = json.loads(CULTURAL_KB_PATH.read_text(encoding="utf-8"))
            for section in raw.values():
                if not isinstance(section, dict):
                    continue
                for key, obj in section.items():
                    if not isinstance(obj, dict):
                        continue
                    parts = [f"{obj.get('name', key)}: {obj.get('description', '')}"]
                    for field, label in (
                        ("duration", "Thời gian"),
                        ("activities", "Hoạt động"),
                        ("symbols", "Biểu tượng"),
                        ("ingredients", "Nguyên liệu"),
                        ("occasions", "Dịp"),
                        ("architectural_features", "Đặc điểm kiến trúc"),
                        ("visual_features", "Đặc điểm hình ảnh"),
                        ("usage", "Công dụng"),
                        ("cultural_significance", "Ý nghĩa văn hóa"),
                    ):
                        val = obj.get(field)
                        if isinstance(val, list) and val:
                            parts.append(f"{label}: {', '.join(str(v) for v in val)}")
                        elif isinstance(val, str) and val.strip():
                            parts.append(f"{label}: {val.strip()}")
                    entries[key.lower()] = ". ".join(parts) + "."
        except Exception:
            pass
    _CULTURAL_KB_CACHE = entries
    return entries


def _lookup_cultural_kb(query: str) -> str:
    q_low = (query or "").lower()
    if not q_low:
        return ""
    matched = [val for key, val in _load_cultural_kb_entries().items() if key in q_low]
    return " ".join(matched[:2])


def extract_cited_ids(text: str, valid_ids: set[str]) -> list[str]:
    """Extract unique valid citation tags like [IMG-01] in order of appearance."""
    found: list[str] = []
    for match in CITATION_RE.findall(text or ""):
        if match in valid_ids and match not in found:
            found.append(match)
    return found


_QA_STOPWORDS = {
    "của", "và", "là", "có", "trong", "cho", "với", "này", "được", "các", "một",
    "những", "về", "như", "thế", "nào", "gì", "không", "ảnh", "hình", "bức", "đây",
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "what", "why",
}


def _select_best_qa(qa_pairs: list[dict[str, Any]], query: str = "") -> dict[str, Any]:
    """Select the QA pair from an image that best matches the user's question."""
    if not qa_pairs:
        return {}
    if not query or len(qa_pairs) == 1:
        return qa_pairs[0]
    q_toks = {w for w in re.findall(r"\w+", query.lower()) if len(w) >= 2 and w not in _QA_STOPWORDS}
    if not q_toks:
        return qa_pairs[0]
    best_qa = qa_pairs[0]
    best_score = -1.0
    for qa in qa_pairs:
        q_txt = str(qa.get("question", "")).lower()
        a_txt = str(qa.get("answer", "")).lower()
        e_txt = str(qa.get("explanation", "")).lower()
        q_set = {w for w in re.findall(r"\w+", q_txt) if len(w) >= 2 and w not in _QA_STOPWORDS}
        ae_set = {w for w in re.findall(r"\w+", f"{a_txt} {e_txt}") if len(w) >= 2 and w not in _QA_STOPWORDS}
        # Weight question match higher than answer/explanation overlap
        score = 2.0 * len(q_toks & q_set) + 0.6 * len(q_toks & ae_set)
        if score > best_score:
            best_score = score
            best_qa = qa
    return best_qa


def build_bounded_context(
    evidence_items: list[dict[str, Any]],
    max_chars: int = MAX_CONTEXT_CHARS,
    translate_to_en: bool = False,
    query: str = "",
) -> str:
    """Build length-bounded textual context from the Evidence Table for FLAN-T5."""
    blocks: list[str] = []
    total_len = 0
    for item in evidence_items:
        cid = item["citation_id"]
        src = item["source"]
        cap = item.get("caption", "").strip()
        vqa = item.get("vqa_answer", "").strip()
        ocr = item.get("ocr_text", "").strip()
        claim = item.get("claim", "").strip()
        label = item.get("label", "").strip()
        ruling = item.get("ruling_outline", "").strip()
        ev_list = item.get("text_evidence") or []
        news_ev = ev_list[0].strip() if ev_list else ""
        if len(news_ev) > 400:
            news_ev = news_ev[:400].rsplit(" ", 1)[0] + "..."
        cultural_ctx = ev_list[1].strip() if len(ev_list) > 1 else ruling
        if len(cultural_ctx) > 450:
            cultural_ctx = cultural_ctx[:450].rsplit(" ", 1)[0] + "..."

        qa_pairs = item.get("qa_pairs") or []
        qa_snippet = ""
        if qa_pairs:
            q_best = _select_best_qa(qa_pairs, query)
            ans_txt = q_best.get("answer", "").strip()
            exp_txt = q_best.get("explanation", "").strip()
            qa_snippet = f"{ans_txt}. {exp_txt[:400]}" if exp_txt else ans_txt

        if translate_to_en:
            # Combine Vietnamese fields into ONE single translation call per image
            vi_fields = [x for x in (claim, news_ev, cultural_ctx, qa_snippet) if x and looks_vietnamese(x)]
            if vi_fields:
                joined_en = translate_vi_to_en(" ||| ".join(vi_fields))
                parts_en = [p.strip() for p in joined_en.split("|||")]
                if len(parts_en) == len(vi_fields):
                    it_en = iter(parts_en)
                    if claim and looks_vietnamese(claim):
                        claim = next(it_en)
                    if news_ev and looks_vietnamese(news_ev):
                        news_ev = next(it_en)
                    if cultural_ctx and looks_vietnamese(cultural_ctx):
                        cultural_ctx = next(it_en)
                    if qa_snippet and looks_vietnamese(qa_snippet):
                        qa_snippet = next(it_en)
                else:
                    if cultural_ctx and looks_vietnamese(cultural_ctx):
                        cultural_ctx = translate_vi_to_en(cultural_ctx)
                    if qa_snippet and looks_vietnamese(qa_snippet):
                        qa_snippet = translate_vi_to_en(qa_snippet)

        verdict_part = f", Category: {label}" if label else ""
        parts = [f"{cid} (Source: {src}{verdict_part}, BLIP-ITM: {item['blip_score']:.2f}):"]
        if claim:
            parts.append(f"Topic: {claim}.")
        if news_ev:
            parts.append(f"Description: {news_ev}.")
        if cultural_ctx and cultural_ctx != news_ev:
            parts.append(f"Cultural Context: {cultural_ctx}.")
        if qa_snippet:
            parts.append(f"Cultural Reference: {qa_snippet}.")
        if cap:
            parts.append(f"Visual Caption: {cap}.")
        if vqa:
            parts.append(f"Targeted VQA: {vqa}.")
        if ocr:
            parts.append(f"OCR Text: {ocr}.")

        block = " ".join(parts)
        if total_len + len(block) + 1 > max_chars:
            remaining = max_chars - total_len - 1
            if remaining > 60:
                blocks.append(block[:remaining].rsplit(" ", 1)[0] + "...")
            break
        blocks.append(block)
        total_len += len(block) + 1

    return "\n".join(blocks)


def verify_and_repair_citations(
    raw_ans: str,
    cited_ids: list[str],
    evidence_items: list[dict[str, Any]],
    token_idf: dict[str, float] | None = None,
) -> tuple[str, list[str]]:
    """Verify cited [IMG-XX] tags against evidence lexical support (IDF-weighted) and repair misattributed IDs."""
    if not evidence_items:
        return raw_ans, cited_ids

    body = CITATION_RE.sub("", raw_ans or "")
    ans_tokens = {w for w in re.findall(r"\w+", body.lower()) if len(w) >= 2}
    if not ans_tokens:
        if not cited_ids:
            best_cid = evidence_items[0]["citation_id"]
            return f"{raw_ans.rstrip('.')} {best_cid}.", [best_cid]
        return raw_ans, cited_ids

    idf_map = token_idf or {}
    scores_by_cid: dict[str, float] = {}
    best_cid = evidence_items[0]["citation_id"]
    best_score = -1.0

    for ev in evidence_items:
        qa_blob = " ".join(
            f"{qa.get('answer', '')} {qa.get('explanation', '')}" for qa in (ev.get("qa_pairs") or [])[:4]
        )
        ev_text = " ".join(
            [
                ev.get("keyword", ""),
                ev.get("claim", ""),
                ev.get("label", ""),
                ev.get("ruling_outline", ""),
                " ".join(ev.get("text_evidence", [])[:2]),
                qa_blob,
                ev.get("ocr_text", ""),
                ev.get("vqa_answer", ""),
                ev.get("caption", ""),
            ]
        ).lower()
        ev_tokens = {w for w in re.findall(r"\w+", ev_text) if len(w) >= 2}
        matched = ans_tokens & ev_tokens
        score = sum(idf_map.get(tok, 1.0) for tok in matched)
        cid = ev["citation_id"]
        scores_by_cid[cid] = score
        if score > best_score:
            best_score = score
            best_cid = cid

    if not cited_ids:
        return f"{raw_ans.rstrip('.')} {best_cid}.", [best_cid]

    if best_score <= 0.0:
        return raw_ans, cited_ids

    repaired_ans = raw_ans
    repaired_ids: list[str] = []
    for cid in cited_ids:
        cid_score = scores_by_cid.get(cid, 0.0)
        if cid != best_cid and cid_score < best_score * 0.45:
            # Misattributed citation (e.g. LLM cited [IMG-04] food photo while text came from [IMG-01] Kiệu Hoa)
            if best_cid in repaired_ids or best_cid in repaired_ans:
                repaired_ans = re.sub(rf"\s*{re.escape(cid)}", "", repaired_ans)
            else:
                repaired_ans = repaired_ans.replace(cid, best_cid)
                repaired_ids.append(best_cid)
        else:
            if cid not in repaired_ids:
                repaired_ids.append(cid)

    if not repaired_ids:
        repaired_ids = [best_cid]
        repaired_ans = f"{repaired_ans.rstrip('.')} {best_cid}."

    return repaired_ans.strip(), repaired_ids


class MultimodalRAGPipeline:
    """Unified Multimodal RAG system supporting no-RAG, retrieval-only, and full grounded RAG."""

    def __init__(self, preload_all: bool = False) -> None:
        self._gen_lock = threading.Lock()
        self.retriever = VisualRetriever(preload_blip=True)
        self.evidence_processor = EvidenceProcessor(preload_models=preload_all)
        self.query_cache = QueryResultCache(maxsize=256)

        self.gen_tokenizer: Any = None
        self.gen_model: Any = None
        self._cjk_suppressor: LogitsProcessorList | None = None
        if preload_all:
            self.ensure_generator_loaded()

    def clear_caches(self, include_disk: bool = False) -> None:
        """Clear in-memory Query LRU cache and optionally persistent Disk Caption/OCR cache."""
        self.query_cache.clear()
        if include_disk:
            self.evidence_processor.disk_cache.clear()

    def get_system_telemetry(self) -> dict[str, Any]:
        """Return live Model Registry status, 2-tier Cache stats, and GPU/RAM memory metrics."""
        return {
            "models": MODEL_REGISTRY.list_status(),
            "memory": MODEL_REGISTRY.get_memory_stats(),
            "query_cache": self.query_cache.stats(),
            "evidence_disk_cache": self.evidence_processor.disk_cache.stats(),
        }

    def ensure_generator_loaded(self) -> None:
        if self.gen_model is not None:
            return
        self._is_causal_lm = "t5" not in GENERATOR_MODEL_ID.lower()

        def _load_gen() -> tuple[Any, Any, LogitsProcessorList | None]:
            if self._is_causal_lm:
                quant_tag = "4-bit NF4" if (DEVICE == "cuda" and GENERATOR_LOAD_IN_4BIT) else str(T5_DTYPE)
                print(f"[Generator] Đang nạp {GENERATOR_MODEL_ID} ({quant_tag}) trên {DEVICE.upper()}...")
                tok = AutoTokenizer.from_pretrained(GENERATOR_MODEL_ID)
                if DEVICE == "cuda" and GENERATOR_LOAD_IN_4BIT:
                    bnb_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=T5_DTYPE,
                    )
                    mdl = AutoModelForCausalLM.from_pretrained(
                        GENERATOR_MODEL_ID,
                        quantization_config=bnb_config,
                        device_map={"": 0},
                    )
                else:
                    mdl = AutoModelForCausalLM.from_pretrained(
                        GENERATOR_MODEL_ID,
                        dtype=T5_DTYPE,
                    ).to(DEVICE)
                mdl.eval()
                cjk_proc = LogitsProcessorList([_SuppressCJKLogitsProcessor(tok)])
                return tok, mdl, cjk_proc

            print(f"[Generator] Đang nạp {GENERATOR_MODEL_ID} ({T5_DTYPE}) trên {DEVICE.upper()}...")
            tok = AutoTokenizer.from_pretrained(GENERATOR_MODEL_ID)
            mdl = AutoModelForSeq2SeqLM.from_pretrained(GENERATOR_MODEL_ID, dtype=T5_DTYPE).to(DEVICE)
            mdl.eval()
            return tok, mdl, None

        self.gen_tokenizer, self.gen_model, self._cjk_suppressor = MODEL_REGISTRY.get_or_load(
            "generator", _load_gen
        )

    def _generate_text(
        self,
        prompt: str,
        max_new_tokens: int = MAX_NEW_TOKENS,
        min_new_tokens: int = 0,
        length_penalty: float = 1.0,
        system_prompt: str = "",
    ) -> str:
        self.ensure_generator_loaded()
        assert self.gen_tokenizer is not None and self.gen_model is not None
        with self._gen_lock, torch.inference_mode():
            if getattr(self, "_is_causal_lm", False):
                messages: list[dict[str, str]] = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})
                chat_text = self.gen_tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                inputs = self.gen_tokenizer(
                    chat_text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=2048,
                ).to(DEVICE)
                input_len = inputs["input_ids"].shape[1]
                gen_kwargs_causal: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "do_sample": False,
                    "repetition_penalty": 1.08,
                    "pad_token_id": self.gen_tokenizer.eos_token_id,
                }
                if self._cjk_suppressor is not None:
                    gen_kwargs_causal["logits_processor"] = self._cjk_suppressor
                out_ids = self.gen_model.generate(
                    **inputs,
                    **gen_kwargs_causal,
                )
                gen_tokens = out_ids[0][input_len:]
                return self.gen_tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

            inputs = self.gen_tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=1024,
            ).to(DEVICE)
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "num_beams": 2,
                "early_stopping": True,
                "no_repeat_ngram_size": 3,
                "length_penalty": length_penalty,
            }
            if min_new_tokens > 0:
                gen_kwargs["min_new_tokens"] = min_new_tokens
            out_ids = self.gen_model.generate(
                **inputs,
                **gen_kwargs,
            )
            return self.gen_tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()

    def answer_no_rag(self, question: str) -> dict[str, Any]:
        """Baseline 1: Answer directly from LLM parametric knowledge (no image retrieval)."""
        t0 = time.perf_counter()
        self.ensure_generator_loaded()
        if getattr(self, "_is_causal_lm", False):
            if looks_vietnamese(question):
                sys_p = (
                    "Bạn là trợ lý AI kiến thức tổng quát. Hãy trả lời câu hỏi ngắn gọn, rõ ràng bằng tiếng Việt "
                    "trong 2 đến 3 câu hoàn chỉnh dựa trên kiến thức sẵn có của bạn."
                )
                user_p = f"Câu hỏi: {question}"
            else:
                sys_p = "You are a helpful AI assistant. Answer the question concisely in 2 to 3 complete sentences."
                user_p = f"Question: {question}"
            ans = self._generate_text(user_p, max_new_tokens=MAX_NEW_TOKENS, system_prompt=sys_p)
        else:
            prompt = (
                "Answer the following question concisely based only on your general knowledge.\n"
                f"Question: {question}\n"
                "Answer:"
            )
            ans = self._generate_text(prompt, max_new_tokens=96)
        gen_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "mode": "no_rag",
            "question": question,
            "effective_question": question,
            "answer": ans,
            "abstained": False,
            "abstention_reason": "",
            "cited_ids": [],
            "evidence_items": [],
            "contradiction": {"has_contradiction": False, "max_contradiction_prob": 0.0, "conflicts": []},
            "context_used": "",
            "timings_ms": {"clip_ms": 0.0, "blip_ms": 0.0, "evidence_ms": 0.0, "gen_ms": round(gen_ms, 2), "total_ms": round(gen_ms, 2)},
        }

    def run(
        self,
        question: str,
        mode: str = "full_rag",
        top_n: int = DEFAULT_TOP_N_CANDIDATES,
        top_k: int = DEFAULT_TOP_K_EVIDENCE,
        clip_weight: float = DEFAULT_CLIP_WEIGHT,
        blip_weight: float = DEFAULT_BLIP_WEIGHT,
        min_blip_score: float = DEFAULT_MIN_BLIP_SCORE,
        min_clip_score: float = DEFAULT_MIN_CLIP_SCORE,
        enable_ocr: bool = True,
        enable_text_rerank: bool = True,
        enable_contradiction_check: bool = True,
        contradiction_threshold: float = DEFAULT_CONTRADICTION_THRESHOLD,
        auto_translate_vi: bool = True,
        use_cache: bool = True,
        use_blip_rerank: bool = True,
        use_idf: bool = True,
        enable_abstention: bool = True,
    ) -> dict[str, Any]:
        """Run the selected RAG mode end-to-end and return structured grounded output."""
        raw_q = (question or "").strip()
        if not raw_q:
            return {
                "mode": mode,
                "question": "",
                "effective_question": "",
                "answer": "Vui lòng nhập câu hỏi.",
                "abstained": False,
                "abstention_reason": "",
                "cited_ids": [],
                "evidence_items": [],
                "contradiction": {"has_contradiction": False, "max_contradiction_prob": 0.0, "conflicts": []},
                "context_used": "",
                "cache_hit": False,
                "timings_ms": {"clip_ms": 0.0, "blip_ms": 0.0, "evidence_ms": 0.0, "gen_ms": 0.0, "total_ms": 0.0},
            }

        t_total = time.perf_counter()
        cache_key = None
        if use_cache and use_blip_rerank and use_idf and enable_abstention:
            cache_key = self.query_cache.make_key(
                question=raw_q,
                mode=mode,
                top_n=top_n,
                top_k=top_k,
                min_blip_score=min_blip_score,
                min_clip_score=min_clip_score,
                enable_ocr=enable_ocr,
                enable_text_rerank=enable_text_rerank,
                enable_contradiction_check=enable_contradiction_check,
                contradiction_threshold=contradiction_threshold,
                auto_translate_vi=auto_translate_vi,
            )
            cached_res = self.query_cache.get(cache_key)
            if cached_res is not None:
                hit_ms = (time.perf_counter() - t_total) * 1000.0
                cached_res["cache_hit"] = True
                cached_res["original_total_ms"] = cached_res.get("timings_ms", {}).get("total_ms", 0.0)
                cached_res["timings_ms"] = {
                    "clip_ms": 0.0,
                    "blip_ms": 0.0,
                    "evidence_ms": 0.0,
                    "gen_ms": 0.0,
                    "total_ms": round(hit_ms, 2),
                }
                return cached_res

        if mode == "no_rag":
            res_nr = self.answer_no_rag(raw_q)
            res_nr["cache_hit"] = False
            if cache_key is not None:
                self.query_cache.set(cache_key, res_nr)
            return res_nr

        # Stage 1: Visual Retrieval (CLIP + FAISS + IDF + BLIP-ITM Rerank)
        ret = self.retriever.retrieve(
            question=raw_q,
            top_n=top_n,
            top_k=top_k,
            use_blip_rerank=use_blip_rerank,
            clip_weight=clip_weight,
            blip_weight=blip_weight,
            auto_translate_vi=auto_translate_vi,
            use_idf=use_idf,
        )
        effective_q = ret["effective_query"]
        candidates = ret["candidates"]

        # Stage 2: Evidence Extraction (BLIP Caption + VQA + OCR + Text Rerank + NLI Check)
        ev_out = self.evidence_processor.build_evidence_table(
            candidates=candidates,
            question_en=effective_q,
            enable_caption=True,
            enable_vqa=True,
            enable_ocr=enable_ocr,
            enable_text_rerank=enable_text_rerank,
            enable_contradiction_check=(enable_contradiction_check and mode == "full_rag"),
            contradiction_threshold=contradiction_threshold,
        )
        evidence_items = ev_out["evidence_items"]
        contradiction = ev_out["contradiction"]
        valid_ids = {it["citation_id"] for it in evidence_items}

        # Baseline 2: Retrieval-only (no FLAN-T5 synthesis, no abstention)
        if mode == "retrieval_only":
            if not evidence_items:
                ans = "Không tìm thấy ảnh liên quan trong kho tri thức."
                cited = []
            else:
                top1 = evidence_items[0]
                ans = (
                    f"{top1['vqa_answer']} (Dựa trên ảnh hàng đầu: {top1['caption']}) "
                    f"{top1['citation_id']}"
                )
                cited = [top1["citation_id"]]
            total_ms = (time.perf_counter() - t_total) * 1000.0
            return {
                "mode": mode,
                "question": raw_q,
                "effective_question": effective_q,
                "translated": ret["translated"],
                "answer": ans,
                "abstained": False,
                "abstention_reason": "",
                "cited_ids": cited,
                "evidence_items": evidence_items,
                "contradiction": contradiction,
                "context_used": build_bounded_context(evidence_items),
                "timings_ms": {
                    "clip_ms": ret["clip_ms"],
                    "blip_ms": ret["blip_ms"],
                    "evidence_ms": ev_out["evidence_ms"],
                    "gen_ms": 0.0,
                    "total_ms": round(total_ms, 2),
                },
            }

        # Stage 3: Abstention Check (Low visual & multilingual semantic confidence OR Evidence Contradiction)
        max_blip = max((it["blip_score"] for it in evidence_items), default=0.0)
        max_clip = max((it["clip_score"] for it in evidence_items), default=0.0)
        max_news_text = max((it.get("news_text_score", 0.0) for it in evidence_items), default=0.0)
        max_text_rerank = max((it.get("text_rerank_score", 0.0) for it in evidence_items), default=0.0)
        is_vietnamese_kb = any(bool(it.get("category_vi")) for it in evidence_items)
        q_ascii = _strip_accents(raw_q)
        has_exact_keyword_match = any(
            (kw := _clean_keyword_core(it.get("keyword", "") or "")) and len(kw) >= 4 and kw in q_ascii
            for it in evidence_items[:2]
        )

        has_strong_news_match = has_exact_keyword_match or (
            max_news_text >= DEFAULT_MIN_NEWS_TEXT_SCORE
            and (is_vietnamese_kb or not enable_text_rerank or max_text_rerank >= 0.45)
        )
        has_strong_visual_match = max_blip >= min_blip_score and max_clip >= min_clip_score

        # Gate on English Cross-Encoder for English news KB, or Multilingual Semantic Similarity for Vietnamese KB.
        # Short keyword queries (e.g. "Đàn Nhị") dilute cosine similarity against long 900-char docs,
        # so allow exact cultural keyword matches through.
        # Conversely, generic Vietnamese framing (e.g. "Trò chơi Delta Force của người Việt Nam") can score
        # ~0.43-0.50 on Multilingual-Sim against unrelated games while BLIP-ITM and Text Rerank are near zero;
        # require either strong Cultural-Sim (>= 0.55) OR corroboration from BLIP-ITM / Text Rerank.
        weak_cross_signal = (
            (not has_exact_keyword_match)
            and (max_news_text < 0.55)
            and (max_blip < min_blip_score)
            and (max_text_rerank < DEFAULT_MIN_TEXT_RERANK_SCORE)
        )
        if is_vietnamese_kb:
            text_rerank_rejected = (not has_exact_keyword_match) and (
                max_news_text < DEFAULT_MIN_NEWS_TEXT_SCORE or weak_cross_signal
            )
        else:
            text_rerank_rejected = (
                enable_text_rerank
                and any(it.get("claim") for it in evidence_items)
                and max_text_rerank < DEFAULT_MIN_TEXT_RERANK_SCORE
            )

        abstained = False
        abstention_reason = ""
        if not enable_abstention:
            abstained = False
        elif not evidence_items or text_rerank_rejected or (not has_strong_visual_match and not has_strong_news_match):
            abstained = True
            if text_rerank_rejected:
                abstention_reason = (
                    f"Không tìm thấy dữ liệu văn hóa/du lịch nào thực sự liên quan tới câu hỏi "
                    f"(max Cultural-Sim={max_news_text:.3f}, "
                    f"max Text Rerank={max_text_rerank:.3f}, max BLIP-ITM={max_blip:.2f})."
                )
            else:
                abstention_reason = (
                    f"Độ tin cậy bằng chứng quá thấp (max BLIP-ITM={max_blip:.2f} < {min_blip_score:.2f}, "
                    f"max CLIP={max_clip:.2f} < {min_clip_score:.2f}, max Cultural-Sim={max_news_text:.2f} < {DEFAULT_MIN_NEWS_TEXT_SCORE:.2f})."
                )
        elif enable_contradiction_check and contradiction.get("has_contradiction"):
            has_yes_no_conflict = any(
                "Yes/No" in str(c.get("reason", "")) for c in contradiction.get("conflicts", [])
            )
            top1_confident = max_blip >= 0.65 or max_news_text >= 0.55
            if has_yes_no_conflict or not top1_confident:
                conflict_pairs = ", ".join(c["pair"] for c in contradiction["conflicts"][:2])
                abstained = True
                abstention_reason = (
                    f"Phát hiện mâu thuẫn giữa các bằng chứng ({conflict_pairs}, "
                    f"xác suất mâu thuẫn={contradiction['max_contradiction_prob']:.2f})."
                )

        # Display context in original language (Vietnamese/English) for Inspector tab
        selected_for_ctx = (
            evidence_items[:1]
            if (not abstained and enable_contradiction_check and contradiction.get("has_contradiction") and evidence_items)
            else evidence_items
        )
        context_text = build_bounded_context(
            selected_for_ctx, max_chars=MAX_CONTEXT_CHARS, translate_to_en=False, query=raw_q
        )

        if abstained:
            answer = (
                f"ABSTAINED — Không đủ bằng chứng nhất quán trong kho ảnh Văn hóa & Du lịch Việt Nam để trả lời chắc chắn. "
                f"Lý do: {abstention_reason}"
            )
            cited_ids: list[str] = []
            gen_ms = 0.0
        else:
            # Stage 4: Grounded Generation with LLM (Qwen2.5-3B-Instruct native Vietnamese or FLAN-T5) + Inline Citations
            t_gen = time.perf_counter()
            self.ensure_generator_loaded()
            is_causal_lm = getattr(self, "_is_causal_lm", False)
            strong_evidence = [
                it
                for it in evidence_items
                if it["blip_score"] >= min_blip_score or it.get("news_text_score", 0.0) >= DEFAULT_MIN_NEWS_TEXT_SCORE
            ]
            if not strong_evidence:
                strong_evidence = evidence_items[:2]

            raw_gen_ctx = ""
            if is_vietnamese_kb:
                if is_causal_lm:
                    # Native Vietnamese CausalLM (Qwen2.5): pass ALL Top-4 evidence images directly (NO translation round-trip!)
                    raw_gen_ctx = build_bounded_context(
                        selected_for_ctx[:4], max_chars=2200, translate_to_en=False, query=raw_q
                    )
                else:
                    # FLAN-T5 lacks Vietnamese diacritics: keep compact Top-2 context for fast single-call HTTP translation
                    raw_gen_ctx = build_bounded_context(
                        selected_for_ctx[:2], max_chars=1400, translate_to_en=False, query=raw_q
                    )
                kb_extra_vi = _lookup_cultural_kb(raw_q)
                if kb_extra_vi:
                    context_text = f"{context_text}\n[Cultural KB] {kb_extra_vi}"
                    raw_gen_ctx = f"{raw_gen_ctx}\n[IMG-01] Cơ sở tri thức văn hóa: {kb_extra_vi}"
                if is_causal_lm:
                    gen_context = raw_gen_ctx
                else:
                    gen_context = translate_vi_to_en(raw_gen_ctx) if looks_vietnamese(raw_gen_ctx) else raw_gen_ctx
            else:
                gen_context = context_text

            if is_causal_lm:
                if DEVICE == "cuda":
                    torch.cuda.empty_cache()
                if looks_vietnamese(raw_q) or is_vietnamese_kb:
                    sys_prompt = (
                        "Bạn là trợ lý AI hỏi-đáp có dẫn chứng về Du lịch, Di sản và Văn hóa Việt Nam.\n"
                        "Quy tắc BẮT BUỘC:\n"
                        "1. CHỈ sử dụng thông tin có trong phần Bằng chứng bên dưới; tuyệt đối không tự bịa kiến thức bên ngoài.\n"
                        "2. Đọc kỹ TẤT CẢ các ảnh bằng chứng ([IMG-01] đến [IMG-04]) và chọn những ảnh thực sự khớp trực tiếp với chủ thể trong câu hỏi.\n"
                        "3. Viết trực tiếp câu trả lời tự nhiên bằng tiếng Việt chuẩn (2 đến 3 câu hoàn chỉnh), tuyệt đối KHÔNG dùng chữ Trung Quốc/Hán tự và không lặp lại câu hỏi.\n"
                        "4. Luôn ghi đúng mã ảnh dẫn chứng đã dùng (như [IMG-01], [IMG-02]...) ở cuối câu trả lời.\n"
                        "5. QUAN TRỌNG: Nếu KHÔNG có ảnh nào trong bằng chứng nói về đúng chủ thể/trò chơi/món ăn/địa danh/lễ hội của câu hỏi, "
                        "HOẶC không chứa dữ kiện cụ thể mà câu hỏi hỏi (ví dụ giá tiền, năm, số liệu không có trong bằng chứng), "
                        "chỉ trả lời duy nhất: INSUFFICIENT_EVIDENCE"
                    )
                    prompt = (
                        f"Bằng chứng:\n{gen_context}\n\n"
                        f"Câu hỏi: {raw_q}\n"
                        "Trả lời:"
                    )
                else:
                    sys_prompt = (
                        "You are a grounded Vietnamese tourism, heritage, and culture assistant.\n"
                        "Rules:\n"
                        "1. Use ONLY the evidence provided below. Never hallucinate outside facts.\n"
                        "2. Write a clear, informative answer in 2 to 3 complete sentences and cite the supporting image ID like [IMG-01].\n"
                        "3. CRITICAL: If the evidence is about a DIFFERENT subject/entity than the question, or lacks the specific fact asked, reply ONLY: INSUFFICIENT_EVIDENCE"
                    )
                    prompt = f"Evidence:\n{gen_context}\n\nQuestion: {effective_q}\nAnswer:"
                raw_ans = self._generate_text(prompt, max_new_tokens=MAX_NEW_TOKENS, system_prompt=sys_prompt)
                raw_ans = re.sub(r"^(?:Câu trả lời[^:\n]*|Trả lời|Answer)\s*:\s*", "", raw_ans, flags=re.IGNORECASE).strip()
                translation_degraded = False
            else:
                prompt = (
                    "You are a grounded Vietnamese tourism, heritage, and culture assistant. "
                    "Write a detailed, informative answer in 2 to 3 complete sentences explaining what is shown, "
                    "its main characteristics, and its cultural or historical significance using ONLY the visual and cultural evidence below. "
                    "Do not reply with only a short phrase or title. "
                    "Evidence is ranked from most relevant ([IMG-01]) to least relevant; prefer [IMG-01] if images differ. "
                    "Include the supporting image ID like [IMG-01] at the end of your answer. "
                    "CRITICAL: If the evidence is about a DIFFERENT subject, game, dish, place, or festival than the question, "
                    "or does not contain the specific information asked, reply ONLY: INSUFFICIENT_EVIDENCE.\n\n"
                    f"Evidence:\n{gen_context}\n\n"
                    f"Question: {effective_q}\n"
                    "Detailed Answer:"
                )
                raw_ans = self._generate_text(
                    prompt,
                    max_new_tokens=MAX_NEW_TOKENS,
                    length_penalty=1.5,
                )
                translation_degraded = is_vietnamese_kb and (
                    (bool(raw_gen_ctx.strip()) and gen_context.strip() == raw_gen_ctx.strip())
                    or _is_mostly_vietnamese(gen_context)
                )

            stripped_text = re.sub(
                r"^(?:A|Answer|Detailed Answer|Câu trả lời)\s*:\s*", "", CITATION_RE.sub("", raw_ans), flags=re.IGNORECASE
            ).strip(" .,:;-")
            upper_ans = raw_ans.upper()
            refusal_markers = (
                "INSUFFICIENT_EVIDENCE",
                "NOT ENOUGH INFORMATION",
                "DOES NOT CONTAIN",
                "DOES NOT MENTION",
                "NO INFORMATION",
                "NOT MENTIONED",
                "CANNOT BE ANSWERED",
                "CANNOT ANSWER",
                "KHÔNG ĐỦ BẰNG CHỨNG",
                "KHÔNG CÓ THÔNG TIN",
                "KHÔNG ĐỀ CẬP",
            )
            is_refusal = (
                any(m in upper_ans for m in refusal_markers)
                or stripped_text.lower() in {"no", "none", "n/a", "unknown", "unanswerable", "not available", "không"}
                or (not translation_degraded and len(stripped_text) < 4)
            )

            # Detect whether the query is asking for a specific factual detail (price, year, location, person, count)
            # vs. a general cultural topic / descriptive query (e.g. "Khăn piêu Đầu của người Việt").
            q_lower_ascii = _strip_accents(raw_q)
            is_specific_fact_q = bool(
                re.search(
                    r"\b(bao nhieu|gia|nam nao|khi nao|o dau|tai dau|tinh nao|ai la|so luong|may|cao bao|nang bao|20\d{2}|19\d{2}|how many|how much|what year|when was|where is|who is|price)\b",
                    q_lower_ascii,
                )
            )
            confirmed_topic_match = (
                has_exact_keyword_match
                and (not is_specific_fact_q)
                and (max_blip >= 0.35 or max_news_text >= 0.48 or max_text_rerank >= 0.35)
            )

            if is_refusal and confirmed_topic_match and not translation_degraded and not is_causal_lm:
                topic_prompt = (
                    "Using ONLY the visual and cultural evidence below, write a clear, informative explanation "
                    "of 2 to 3 complete sentences describing what is shown, its key features, and its cultural significance in Vietnam. "
                    "End with the supporting image ID such as [IMG-01].\n\n"
                    f"Evidence:\n{gen_context}\n\n"
                    f"Topic: {effective_q}\n"
                    "Detailed 2-3 sentence explanation:"
                )
                raw_ans = self._generate_text(
                    topic_prompt,
                    max_new_tokens=MAX_NEW_TOKENS,
                    min_new_tokens=45,
                    length_penalty=1.6,
                )
                stripped_text = re.sub(
                    r"^(?:A|Answer|Detailed Answer|Câu trả lời)\s*:\s*", "", CITATION_RE.sub("", raw_ans), flags=re.IGNORECASE
                ).strip(" .,:;-")
                is_refusal = len(stripped_text) < 4

            if is_refusal:
                gen_ms = (time.perf_counter() - t_gen) * 1000.0
                abstained = True
                abstention_reason = "Mô hình sinh câu trả lời xác định bằng chứng không chứa thông tin khớp với câu hỏi."
                answer = "ABSTAINED — Không đủ bằng chứng trong kho ảnh để trả lời câu hỏi này."
                cited_ids = []
            else:
                # Only needed for FLAN-T5 (Seq2Seq) which sometimes outputs overly terse 2-word spans.
                if (not is_causal_lm) and (not translation_degraded) and len(stripped_text) >= 4 and len(stripped_text.split()) < 18:
                    expand_prompt = (
                        "Using ONLY the evidence below, write a clear, complete explanation of 2 to 3 sentences "
                        "describing the subject, its visual details, and its cultural or historical significance in Vietnam. "
                        "End with the supporting image ID such as [IMG-01]. "
                        "If the evidence does not directly answer the question, reply INSUFFICIENT_EVIDENCE.\n\n"
                        f"Evidence:\n{gen_context}\n\n"
                        f"Question: {effective_q}\n"
                        "Detailed 2-3 sentence explanation:"
                    )
                    expanded_ans = self._generate_text(
                        expand_prompt,
                        max_new_tokens=MAX_NEW_TOKENS,
                        min_new_tokens=45,
                        length_penalty=1.6,
                    )
                    expanded_clean = re.sub(
                        r"^(?:A|Answer|Detailed Answer)\s*:\s*",
                        "",
                        CITATION_RE.sub("", expanded_ans),
                        flags=re.IGNORECASE,
                    ).strip(" .,:;-")
                    if (
                        "INSUFFICIENT_EVIDENCE" not in expanded_ans.upper()
                        and len(expanded_clean.split()) > len(stripped_text.split())
                    ):
                        raw_ans = expanded_ans
                        stripped_text = expanded_clean

                gen_ms = (time.perf_counter() - t_gen) * 1000.0
                cited_ids = extract_cited_ids(raw_ans, valid_ids)
                used_vi_fallback = False
                # Guard: ONLY fall back to the Vietnamese cultural QA/description when translation genuinely failed
                # (leaving raw Vietnamese in gen_context, which causes FLAN-T5's SentencePiece to drop diacritics).
                # Never overwrite a normal FLAN-T5 refusal with an unrelated QA pair.
                if translation_degraded and strong_evidence:
                    top_ev = strong_evidence[0]
                    top_cid = top_ev["citation_id"]
                    qa_best = _select_best_qa(top_ev.get("qa_pairs") or [], raw_q)
                    if qa_best.get("answer"):
                        exp = qa_best.get("explanation", "").strip()
                        if len(exp) > 1000:
                            exp = exp[:1000].rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."
                        raw_ans = f"{qa_best['answer']} — {exp} {top_cid}." if exp else f"{qa_best['answer']} {top_cid}."
                    elif top_ev.get("captions"):
                        raw_ans = f"{top_ev['captions'][0]} {top_cid}."
                    else:
                        raw_ans = f"{top_ev.get('vqa_answer') or top_ev.get('caption')} {top_cid}."
                    cited_ids = [top_cid]
                    used_vi_fallback = True
                if not used_vi_fallback and evidence_items:
                    answer, cited_ids = verify_and_repair_citations(
                        raw_ans=raw_ans,
                        cited_ids=cited_ids,
                        evidence_items=evidence_items,
                        token_idf=getattr(self.retriever, "_token_idf", None),
                    )
                else:
                    answer = raw_ans

                # If user asked in Vietnamese and FLAN-T5 answered in English, translate cleanly back to Vietnamese
                if auto_translate_vi and looks_vietnamese(raw_q) and not used_vi_fallback and not _is_mostly_vietnamese(answer):
                    body = CITATION_RE.sub("", answer).strip()
                    vi_body = translate_en_to_vi(body) if body else body
                    cite_str = " ".join(cited_ids)
                    answer = f"{vi_body.rstrip('.')} {cite_str}." if cite_str else vi_body

        total_ms = (time.perf_counter() - t_total) * 1000.0
        result_payload = {
            "mode": mode,
            "question": raw_q,
            "effective_question": effective_q,
            "translated": ret["translated"],
            "answer": answer,
            "abstained": abstained,
            "abstention_reason": abstention_reason,
            "cited_ids": cited_ids,
            "evidence_items": evidence_items,
            "contradiction": contradiction,
            "context_used": context_text,
            "cache_hit": False,
            "timings_ms": {
                "clip_ms": ret["clip_ms"],
                "blip_ms": ret["blip_ms"],
                "evidence_ms": ev_out["evidence_ms"],
                "gen_ms": round(gen_ms, 2),
                "total_ms": round(total_ms, 2),
            },
        }
        if cache_key is not None:
            self.query_cache.set(cache_key, result_payload)
        return result_payload
