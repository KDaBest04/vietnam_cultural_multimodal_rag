"""End-to-End Evaluation, Ablation Study, Memory Profiling & Error Analysis (Project 3).

Measures across 3 Baselines + 6 Ablation Configurations:
- Retrieval Recall@K
- Answer Correctness (on answerable questions)
- Citation Accuracy (% of cited [IMG-XX] tags pointing to ground-truth relevant images)
- Groundedness (% of non-abstained answers lexically grounded in retrieved evidence context)
- Abstention Accuracy (overall & breakdown on unanswerable/distractor questions)
- Latency (Avg & P95 ms)
- Memory (Peak GPU VRAM GB & Process RAM RSS GB)
- Automatic Error Analysis & Model Registry Load Profile

Exports:
- `reports/rag_comparison.csv`
- `reports/rag_ablation.csv`
- `reports/error_analysis.json`
- `reports/model_registry_status.json`
- `reports/rag_evaluation_report.md`
"""

from __future__ import annotations

import argparse
import json
import re
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.build_eval_dataset import build_rag_eval_dataset
from src.config import EVAL_QUESTIONS_PATH, GENERATOR_MODEL_ID, REPORTS_DIR, ensure_dirs
from src.model_registry import MODEL_REGISTRY
from src.rag_pipeline import MultimodalRAGPipeline

TOKEN_RE = re.compile(r"\w+")
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "of", "to", "for",
    "with", "and", "or", "by", "from", "that", "this", "it", "img", "image", "photo",
    "there", "their", "they", "based", "evidence", "source", "shown", "visible",
}


def _content_tokens(text: str) -> set[str]:
    return {t for t in TOKEN_RE.findall((text or "").lower()) if len(t) > 2 and t not in STOPWORDS}


def compute_answer_correctness(answer: str, expected_keywords: list[str], abstained: bool) -> float:
    if abstained or not expected_keywords:
        return 0.0
    ans_low = (answer or "").lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in ans_low)
    return 1.0 if hits > 0 else 0.0


def compute_groundedness(answer: str, context_used: str, abstained: bool) -> float:
    if abstained:
        return 1.0  # Abstaining never hallucinates
    if not context_used.strip():
        return 0.0  # No-RAG has no visual grounding
    ans_toks = _content_tokens(answer)
    ctx_toks = _content_tokens(context_used)
    if not ans_toks:
        return 0.0
    overlap = len(ans_toks & ctx_toks) / len(ans_toks)
    return 1.0 if overlap >= 0.35 else overlap


def compute_citation_accuracy(
    cited_ids: list[str], evidence_items: list[dict[str, Any]], relevant_ids: set[int]
) -> float:
    if not cited_ids or not relevant_ids:
        return 0.0
    id_to_img = {it["citation_id"]: it["image_id"] for it in evidence_items}
    valid_hits = sum(1 for cid in cited_ids if id_to_img.get(cid) in relevant_ids)
    return valid_hits / len(cited_ids)


def _df_to_markdown(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except ImportError:
        cols = [str(c) for c in df.columns]
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        rows = [
            "| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |"
            for row in df.itertuples(index=False, name=None)
        ]
        return "\n".join([header, sep, *rows])


def _stratified_slice(questions: list[dict[str, Any]], total_n: int) -> list[dict[str, Any]]:
    by_type: dict[str, list[dict[str, Any]]] = {"answerable": [], "unanswerable": [], "distractor": []}
    for q in questions:
        by_type.setdefault(q["question_type"], []).append(q)
    per_bucket = max(1, total_n // 3)
    return (
        by_type["answerable"][:per_bucket]
        + by_type["unanswerable"][:per_bucket]
        + by_type["distractor"][:per_bucket]
    )


def _run_config_eval(
    pipeline: MultimodalRAGPipeline,
    questions: list[dict[str, Any]],
    label: str,
    mode_key: str,
    run_kwargs: dict[str, Any],
    collect_samples: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    print(f"\nĐang đánh giá: {label} ({len(questions)} câu hỏi)...")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    recalls: list[float] = []
    correctness: list[float] = []
    cit_accs: list[float] = []
    grounded_scores: list[float] = []
    abst_correct: list[float] = []
    latencies: list[float] = []
    samples: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    for q in tqdm(questions, desc=label):
        res = pipeline.run(question=q["question"], mode=mode_key, **run_kwargs)
        latencies.append(float(res["timings_ms"]["total_ms"]))
        rel_set = set(q.get("relevant_image_ids", []))
        ret_ids = [it["image_id"] for it in res["evidence_items"]]
        abstained = bool(res["abstained"])
        expected_abstain = bool(q["expected_abstain"])

        abst_ok = abstained == expected_abstain
        abst_correct.append(1.0 if abst_ok else 0.0)
        g_score = compute_groundedness(res["answer"], res["context_used"], abstained)
        grounded_scores.append(g_score)

        ans_ok = 1.0
        cit_acc = 1.0
        rec_ok = 1.0
        if not expected_abstain:
            rec_ok = 1.0 if any(i in rel_set for i in ret_ids) else 0.0
            ans_ok = compute_answer_correctness(res["answer"], q["expected_keywords"], abstained)
            cit_acc = compute_citation_accuracy(res["cited_ids"], res["evidence_items"], rel_set)
            recalls.append(rec_ok)
            correctness.append(ans_ok)
            cit_accs.append(cit_acc)

        if collect_samples:
            samples.append({"q": q, "res": res})
            err_types: list[str] = []
            if not abst_ok:
                err_types.append("False_Abstain" if abstained else "Missed_Abstain")
            if (not expected_abstain) and (not abstained):
                if ans_ok < 1.0:
                    err_types.append("Wrong_Answer")
                if cit_acc < 1.0:
                    err_types.append("Wrong_Citation")
            if err_types:
                top1 = res["evidence_items"][0] if res["evidence_items"] else {}
                errors.append(
                    {
                        "question_id": q["question_id"],
                        "question_type": q["question_type"],
                        "question": q["question"],
                        "error_types": err_types,
                        "expected_abstain": expected_abstain,
                        "got_abstain": abstained,
                        "cited_ids": res["cited_ids"],
                        "relevant_image_ids": q.get("relevant_image_ids", []),
                        "top1_image_id": top1.get("image_id"),
                        "top1_keyword": top1.get("keyword", ""),
                        "top1_blip": round(float(top1.get("blip_score", 0.0)), 3),
                        "top1_sim": round(float(top1.get("news_text_score", 0.0)), 3),
                        "answer": res["answer"],
                    }
                )

    mem = MODEL_REGISTRY.get_memory_stats()
    row = {
        "System": label,
        "Recall@K": round(float(np.mean(recalls)) if recalls else 0.0, 4),
        "Answer_Correctness": round(float(np.mean(correctness)) if correctness else 0.0, 4),
        "Citation_Accuracy": round(float(np.mean(cit_accs)) if cit_accs else 0.0, 4),
        "Groundedness": round(float(np.mean(grounded_scores)) if grounded_scores else 0.0, 4),
        "Abstention_Accuracy": round(float(np.mean(abst_correct)) if abst_correct else 0.0, 4),
        "Avg_Latency_ms": round(float(np.mean(latencies)) if latencies else 0.0, 1),
        "P95_Latency_ms": round(float(np.percentile(latencies, 95)) if latencies else 0.0, 1),
        "Peak_VRAM_GB": mem["vram_peak_gb"],
        "RAM_RSS_GB": mem["ram_rss_gb"],
    }
    return row, samples, errors


def evaluate_system(
    max_questions: int | None = None,
    enable_ocr: bool = False,
    run_ablation: bool = True,
    ablation_questions: int = 45,
) -> None:
    ensure_dirs()
    if not EVAL_QUESTIONS_PATH.exists():
        build_rag_eval_dataset()

    dataset = json.loads(EVAL_QUESTIONS_PATH.read_text(encoding="utf-8"))
    questions: list[dict[str, Any]] = dataset["questions"]
    if max_questions is not None:
        questions = _stratified_slice(questions, max_questions)

    pipeline = MultimodalRAGPipeline(preload_all=False)
    llm_short = GENERATOR_MODEL_ID.split("/")[-1]
    modes = [
        (
            f"no-RAG ({llm_short} only)",
            "no_rag",
            {"use_cache": False},
        ),
        (
            "retrieval-only (CLIP+BLIP+VQA)",
            "retrieval_only",
            {"enable_ocr": enable_ocr, "enable_text_rerank": False, "enable_contradiction_check": False, "auto_translate_vi": True, "use_cache": False},
        ),
        (
            f"full grounded RAG ({llm_short} + All Bonuses)",
            "full_rag",
            {"enable_ocr": enable_ocr, "enable_text_rerank": True, "enable_contradiction_check": True, "auto_translate_vi": True, "use_cache": False},
        ),
    ]

    summary_rows: list[dict[str, Any]] = []
    full_rag_samples: list[dict[str, Any]] = []
    full_rag_errors: list[dict[str, Any]] = []

    for label, mode_key, kwargs in modes:
        row, samples, errors = _run_config_eval(
            pipeline=pipeline,
            questions=questions,
            label=label,
            mode_key=mode_key,
            run_kwargs=kwargs,
            collect_samples=(mode_key == "full_rag"),
        )
        summary_rows.append(row)
        if mode_key == "full_rag":
            full_rag_samples = samples
            full_rag_errors = errors

    df = pd.DataFrame(summary_rows)
    csv_path = REPORTS_DIR / "rag_comparison.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # Optional Ablation Study on stratified subset (15 answerable + 15 unanswerable + 15 distractor)
    ablation_rows: list[dict[str, Any]] = []
    if run_ablation:
        ab_qs = _stratified_slice(questions, min(ablation_questions, len(questions)))
        ablation_configs = [
            (
                "Full Grounded RAG (Baseline đầy đủ)",
                {"enable_ocr": enable_ocr, "enable_text_rerank": True, "enable_contradiction_check": True, "auto_translate_vi": True, "use_cache": True, "use_blip_rerank": True, "use_idf": True, "enable_abstention": True},
            ),
            (
                "Full Grounded RAG (Warm Query Cache Hit)",
                {"enable_ocr": enable_ocr, "enable_text_rerank": True, "enable_contradiction_check": True, "auto_translate_vi": True, "use_cache": True, "use_blip_rerank": True, "use_idf": True, "enable_abstention": True},
            ),
            (
                "w/o BLIP-ITM Reranker",
                {"enable_ocr": enable_ocr, "enable_text_rerank": True, "enable_contradiction_check": True, "auto_translate_vi": True, "use_cache": False, "use_blip_rerank": False, "use_idf": True, "enable_abstention": True},
            ),
            (
                "w/o IDF Keyword Weighting",
                {"enable_ocr": enable_ocr, "enable_text_rerank": True, "enable_contradiction_check": True, "auto_translate_vi": True, "use_cache": False, "use_blip_rerank": True, "use_idf": False, "enable_abstention": True},
            ),
            (
                "w/o Text Cross-Encoder Reranker",
                {"enable_ocr": enable_ocr, "enable_text_rerank": False, "enable_contradiction_check": True, "auto_translate_vi": True, "use_cache": False, "use_blip_rerank": True, "use_idf": True, "enable_abstention": True},
            ),
            (
                "w/o Stage-3 Abstention & NLI Check",
                {"enable_ocr": enable_ocr, "enable_text_rerank": True, "enable_contradiction_check": False, "auto_translate_vi": True, "use_cache": False, "use_blip_rerank": True, "use_idf": True, "enable_abstention": False},
            ),
        ]
        pipeline.clear_caches(include_disk=False)
        for ab_label, ab_kwargs in ablation_configs:
            ab_row, _, _ = _run_config_eval(
                pipeline=pipeline,
                questions=ab_qs,
                label=ab_label,
                mode_key="full_rag",
                run_kwargs=ab_kwargs,
                collect_samples=False,
            )
            ablation_rows.append(ab_row)

        ab_df = pd.DataFrame(ablation_rows)
        ab_csv = REPORTS_DIR / "rag_ablation.csv"
        ab_df.to_csv(ab_csv, index=False, encoding="utf-8-sig")
    else:
        ab_df = pd.DataFrame()

    # Export Error Analysis & Model Registry telemetry JSON
    err_path = REPORTS_DIR / "error_analysis.json"
    err_path.write_text(json.dumps(full_rag_errors, ensure_ascii=False, indent=2), encoding="utf-8")

    reg_payload = {
        "models": MODEL_REGISTRY.list_status(),
        "memory": MODEL_REGISTRY.get_memory_stats(),
        "query_cache": pipeline.query_cache.stats(),
        "evidence_disk_cache": pipeline.evidence_processor.disk_cache.stats(),
    }
    reg_path = REPORTS_DIR / "model_registry_status.json"
    reg_path.write_text(json.dumps(reg_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build Markdown report
    domain_name = pipeline.retriever.index_meta.get("domain", "Viet-Cultural-VQA (Du lịch, Di sản & Văn hóa Việt Nam)")
    lines = [
        "# Báo Cáo Đánh Giá End-to-End: Multimodal RAG Có Dẫn Chứng (Project 3)",
        "",
        f"- **Tổng số câu hỏi đánh giá:** `{len(questions)}`",
        f"- **Mô hình sinh câu trả lời (LLM):** `{GENERATOR_MODEL_ID}` (4-bit NF4)",
        f"- **Kho tri thức:** `{pipeline.retriever.index.ntotal:,}` ảnh — {domain_name} (`{pipeline.retriever.index_meta.get('faiss_disk_mb', 0):.2f} MB` FAISS index)",
        "",
        "## 1. Bảng So Sánh Baseline: no-RAG vs Retrieval-only vs Full Grounded RAG",
        _df_to_markdown(df),
        "",
    ]

    if not ab_df.empty:
        lines.extend(
            [
                f"## 2. Nghiên Cứu Cắt Bỏ (Ablation Study — {min(ablation_questions, len(questions))} câu phân tầng)",
                _df_to_markdown(ab_df),
                "",
            ]
        )

    lines.extend(
        [
            "## 3. Model Registry & Tài Nguyên Bộ Nhớ (VRAM / RAM)",
            _df_to_markdown(pd.DataFrame(reg_payload["models"])),
            "",
            f"## 4. Phân Tích Lỗi Tự Động (Error Analysis — {len(full_rag_errors)}/{len(questions)} ca có lỗi)",
        ]
    )
    if not full_rag_errors:
        lines.append("Không phát hiện ca lỗi nào trên bộ đánh giá.")
    else:
        for err in full_rag_errors[:12]:
            lines.extend(
                [
                    f"- **`{err['question_id']}`** (`{err['question_type']}` | `{', '.join(err['error_types'])}`): \"{err['question']}\"",
                    f"  - Kỳ vọng Abstain=`{err['expected_abstain']}`, Thực tế=`{err['got_abstain']}` | Citations=`{err['cited_ids']}` | Top-1=`{err['top1_keyword']}` (BLIP={err['top1_blip']}, Sim={err['top1_sim']})",
                    f"  - Trả lời: {err['answer'][:220]}",
                ]
            )
    lines.append("")
    lines.append("## 5. Một Số Ví Dụ Tiêu Biểu (Full Grounded RAG)")
    for sample in full_rag_samples[:6]:
        q = sample["q"]
        r = sample["res"]
        lines.extend(
            [
                f"### `{q['question_id']}` ({q['question_type']}): \"{q['question']}\"",
                f"- **Trả lời:** {r['answer']}",
                f"- **Trạng thái:** `{'ABSTAINED' if r['abstained'] else 'GROUNDED'}` | **Citations:** `{r['cited_ids']}` | **Latency:** `{r['timings_ms']['total_ms']} ms`",
                "",
            ]
        )

    md_path = REPORTS_DIR / "rag_evaluation_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print("\n================ KẾT QUẢ SO SÁNH MULTIMODAL RAG ================")
    print(df.to_string(index=False))
    if not ab_df.empty:
        print("\n================ KẾT QUẢ ABLATION STUDY ================")
        print(ab_df.to_string(index=False))
    print(f"\nTổng số ca lỗi Full RAG: {len(full_rag_errors)}/{len(questions)}")
    print(f"Đã lưu CSV so sánh tại : {csv_path}")
    print(f"Đã lưu báo cáo MD tại  : {md_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Multimodal RAG End-to-End with Ablation & Error Analysis.")
    parser.add_argument("--max-questions", type=int, default=None, help="Limit number of questions for quick test.")
    parser.add_argument("--with-ocr", action="store_true", help="Enable OCR during full benchmark (slower).")
    parser.add_argument("--skip-ablation", action="store_true", help="Skip ablation study.")
    parser.add_argument("--ablation-questions", type=int, default=45, help="Stratified subset size for ablation study.")
    args = parser.parse_args()
    evaluate_system(
        max_questions=args.max_questions,
        enable_ocr=args.with_ocr,
        run_ablation=(not args.skip_ablation),
        ablation_questions=args.ablation_questions,
    )


if __name__ == "__main__":
    main()
