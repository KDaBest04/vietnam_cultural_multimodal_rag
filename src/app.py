"""Gradio UI for Project 3: Grounded Multimodal RAG with Citations.

Light Mode "Giấy Dó & Son Trầm" (Vietnamese Heritage) Design:
- Forces pure Light Mode even on dark-mode browsers (gr.themes.Base + CSS variable override).
- Parchment page (#F5F1E9), crisp cards (#FAF8F4 / #FFFFFF), charcoal ink (#1F1D1A).
- Lacquer crimson (#8C1D18) primary accents & bronze gold (#B89352) sliders/checkboxes/selection borders.
- 4-column horizontal Evidence Gallery (preview=False, columns=4, rows=1) + custom Bronze Sun loader.
"""

from __future__ import annotations

import argparse
import inspect
from typing import Any

import gradio as gr
import pandas as pd

from src.config import (
    DEFAULT_CONTRADICTION_THRESHOLD,
    DEFAULT_MIN_BLIP_SCORE,
    DEFAULT_MIN_CLIP_SCORE,
    DEFAULT_TOP_K_EVIDENCE,
    DEFAULT_TOP_N_CANDIDATES,
    DEVICE,
    GENERATOR_MODEL_ID,
    IMAGES_DIR,
)
from src.rag_pipeline import MultimodalRAGPipeline

LLM_SHORT_NAME = GENERATOR_MODEL_ID.split("/")[-1]

MODE_MAP = {
    f"Full Grounded RAG (CLIP + BLIP-ITM + VQA/OCR + {LLM_SHORT_NAME})": "full_rag",
    "Retrieval-only (Chỉ truy xuất + VQA, không sinh LLM)": "retrieval_only",
    f"No-RAG (Chỉ {LLM_SHORT_NAME}, không dùng kho ảnh)": "no_rag",
}

SAMPLE_QUESTIONS = [
    "Kiệu Hoa là phương tiện để làm gì?",
    "Các đặc trưng của kiến trúc nhà sàn Tây Bắc",
    "Lễ hội Đền Hùng được tổ chức ở đâu?",
    "Trò chơi thả diều của trẻ em Việt Nam",
    "Khăn piêu Đầu của người Việt",
    "Trò chơi Delta Force của người Việt Nam",
]

FORCE_LIGHT_HEAD = """
<script>
(function() {
    const stripDark = () => {
        document.documentElement.classList.remove('dark');
        if (document.body) document.body.classList.remove('dark');
    };
    stripDark();
    document.addEventListener('DOMContentLoaded', stripDark);
    new MutationObserver(stripDark).observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
})();
</script>
"""

CUSTOM_CSS = """
:root, .dark, body, .gradio-container {
    --bg-main: #F5F1E9;
    --bg-card: #FFFFFF;
    --bg-card-soft: #FAF8F4;
    --accent-primary: #8C1D18;
    --accent-hover: #6E1410;
    --accent-gold: #B89352;
    --text-main: #1F1D1A;
    --text-muted: #5E5A54;
    --border-soft: #E2D9C8;
    --border-input: #DCD4C6;

    /* Force Gradio 5/6 Light Mode tokens everywhere */
    --body-background-fill: #F5F1E9 !important;
    --body-text-color: #1F1D1A !important;
    --body-text-color-subdued: #5E5A54 !important;
    --background-fill-primary: #FFFFFF !important;
    --background-fill-secondary: #FAF8F4 !important;
    --block-background-fill: #FAF8F4 !important;
    --block-border-color: #E2D9C8 !important;
    --block-border-width: 1px !important;
    --block-label-background-fill: transparent !important;
    --block-label-border-width: 0px !important;
    --block-label-text-color: #1F1D1A !important;
    --block-title-text-color: #1F1D1A !important;
    --input-background-fill: #FFFFFF !important;
    --input-border-color: #DCD4C6 !important;
    --input-placeholder-color: #8C857B !important;
    --checkbox-background-color: #FFFFFF !important;
    --checkbox-background-color-selected: #B89352 !important;
    --checkbox-border-color: #C9BFA9 !important;
    --checkbox-border-color-selected: #B89352 !important;
    --checkbox-label-background-fill: #FFFFFF !important;
    --checkbox-label-background-fill-selected: #FAF5EA !important;
    --checkbox-label-border-color: #E2D9C8 !important;
    --checkbox-label-text-color: #1F1D1A !important;
    --checkbox-label-text-color-selected: #1F1D1A !important;
    --slider-color: #B89352 !important;
    --color-accent: #B89352 !important;
    --color-accent-soft: rgba(184, 147, 82, 0.16) !important;
    --button-secondary-background-fill: #F2EFE9 !important;
    --button-secondary-border-color: #DCD4C6 !important;
    --button-secondary-text-color: #1F1D1A !important;
    --table-text-color: #1F1D1A !important;
    --table-even-background-fill: #FFFFFF !important;
    --table-odd-background-fill: #FAF8F4 !important;
    --table-border-color: #E2D9C8 !important;
    --border-color-primary: #E2D9C8 !important;
    --shadow-drop: none !important;
    --shadow-drop-lg: none !important;
}

html, body, .gradio-container {
    background-color: #F5F1E9 !important;
    color: #1F1D1A !important;
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}
.gradio-container {
    max-width: 1480px !important;
    margin: 0 auto !important;
    padding: 12px 16px 18px 16px !important;
}

/* 2. HEADER TRÊN CÙNG */
.app-header {
    background: linear-gradient(135deg, #4A1C19 0%, #2D110F 100%);
    color: #FFFFFF;
    padding: 18px 26px;
    border-radius: 12px;
    margin-bottom: 14px;
    border-bottom: 3px solid #B89352;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    box-shadow: 0 4px 14px rgba(45, 17, 15, 0.14);
}
.app-header h1 {
    margin: 0;
    font-size: 1.44rem;
    font-weight: 800;
    color: #FFFFFF !important;
    letter-spacing: 0.2px;
}
.app-header p {
    margin: 4px 0 0 0;
    font-size: 0.89rem;
    color: #E2D9C8 !important;
}
.tech-badge {
    background: rgba(184, 147, 82, 0.25);
    border: 1px solid rgba(243, 229, 171, 0.42);
    color: #F3E5AB !important;
    padding: 4px 11px;
    border-radius: 8px;
    font-size: 0.77rem;
    font-weight: 600;
}

/* THẺ CHUNG (Giấy Dó sáng) */
.panel-card {
    background: #FAF8F4 !important;
    border: 1px solid #E2D9C8 !important;
    border-radius: 10px !important;
    padding: 14px 16px !important;
    box-shadow: 0 2px 6px rgba(31, 29, 26, 0.03) !important;
    color: #1F1D1A !important;
}
.panel-card-white {
    background: #FFFFFF !important;
    border: 1px solid #E2D9C8 !important;
    border-radius: 10px !important;
    padding: 16px 18px !important;
    box-shadow: 0 2px 6px rgba(31, 29, 26, 0.03) !important;
    color: #1F1D1A !important;
}
.panel-card .block,
.panel-card-white .block {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}

/* Đảm bảo mọi chữ bên trong thẻ đều màu đen than #1F1D1A */
.panel-card label,
.panel-card span,
.panel-card p,
.panel-card-white label,
.panel-card-white span,
.panel-card-white p,
.panel-card-white li,
.panel-card-white h1,
.panel-card-white h2,
.panel-card-white h3,
.panel-card-white h4,
.panel-card-white strong,
.panel-card-white em {
    color: #1F1D1A !important;
}
.panel-card-white .prose code,
.panel-card .prose code {
    background: #F3ECE0 !important;
    color: #7A1A15 !important;
    border: 1px solid #E2D9C8 !important;
    padding: 1px 6px !important;
    border-radius: 5px !important;
    font-weight: 600 !important;
}
.panel-card-white .prose pre,
.panel-card-white .prose pre code {
    background: #FAF8F4 !important;
    color: #1F1D1A !important;
    border: 1px solid #E2D9C8 !important;
    white-space: pre-wrap !important;
}

/* 3. CỘT TRÁI — Textbox, Buttons, Radio, Accordion sáng */
.light-textbox textarea {
    background: #FFFFFF !important;
    border: 1px solid #DCD4C6 !important;
    border-radius: 8px !important;
    color: #1F1D1A !important;
    font-size: 0.96rem !important;
}
.light-textbox textarea::placeholder {
    color: #8C857B !important;
}

button.primary-btn {
    background: #8C1D18 !important;
    color: #FFFFFF !important;
    border: 1px solid #6E1410 !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
}
button.primary-btn:hover {
    background: #6E1410 !important;
}
button.secondary-btn {
    background: #F2EFE9 !important;
    color: #1F1D1A !important;
    border: 1px solid #DCD4C6 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}
button.secondary-btn:hover {
    background: #E8E2D7 !important;
}

/* Radio mỗi lựa chọn trong khung trắng bo góc */
.heritage-radio .wrap {
    display: flex !important;
    flex-direction: column !important;
    gap: 6px !important;
}
.heritage-radio label {
    background: #FFFFFF !important;
    border: 1px solid #E2D9C8 !important;
    border-radius: 8px !important;
    padding: 8px 11px !important;
    color: #1F1D1A !important;
    font-size: 0.88rem !important;
}
.heritage-radio label.selected {
    border-color: #B89352 !important;
    background: #FCF9F2 !important;
}
.heritage-radio input[type="radio"] {
    accent-color: #8C1D18 !important;
}

/* Accordion Cấu hình nâng cao & Câu hỏi mẫu: nền sáng #FAF8F4 */
.heritage-accordion {
    background: #FAF8F4 !important;
    border: 1px solid #E2D9C8 !important;
    border-radius: 10px !important;
    padding: 10px 14px !important;
    margin-top: 10px !important;
}
.heritage-accordion > button.label-wrap {
    background: transparent !important;
    color: #1F1D1A !important;
    font-weight: 700 !important;
    padding: 4px 0 !important;
}
.heritage-accordion > button.label-wrap span {
    color: #1F1D1A !important;
    font-weight: 700 !important;
}
.heritage-accordion .block {
    background: transparent !important;
    border: none !important;
    padding: 4px 0 !important;
}
.heritage-accordion input[type="number"] {
    background: #FFFFFF !important;
    border: 1px solid #DCD4C6 !important;
    border-radius: 6px !important;
    color: #1F1D1A !important;
    font-weight: 600 !important;
}
.heritage-accordion input[type="range"] {
    accent-color: #B89352 !important;
    background: #E5DFD3 !important;
}
.heritage-accordion input[type="checkbox"] {
    accent-color: #B89352 !important;
}
.heritage-accordion .examples-table button,
.heritage-accordion .gallery-item {
    background: #FFFFFF !important;
    color: #1F1D1A !important;
    border: 1px solid #E2D9C8 !important;
    border-radius: 7px !important;
}
.heritage-accordion .examples-table button:hover,
.heritage-accordion .gallery-item:hover {
    background: #8C1D18 !important;
    color: #FFFFFF !important;
    border-color: #8C1D18 !important;
}

/* 4. CỘT PHẢI — Thẻ 1: Câu trả lời */
.answer-card {
    background: #FFFFFF !important;
    border: 1px solid #E2D9C8 !important;
    border-left: 4px solid #8C1D18 !important;
    border-radius: 10px !important;
    padding: 16px 20px !important;
    margin-bottom: 12px !important;
    box-shadow: 0 2px 8px rgba(31, 29, 26, 0.04) !important;
}
.answer-card-abstain {
    border-left-color: #D97706 !important;
    background: #FFFDF7 !important;
}
.answer-card-norag {
    border-left-color: #64748B !important;
    background: #F8FAFC !important;
}
.answer-card-retrieval {
    border-left-color: #0284C7 !important;
    background: #F8FCFF !important;
}
.ans-header-row {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 8px;
}
.ans-title {
    font-size: 0.92rem;
    font-weight: 800;
    letter-spacing: 0.4px;
    color: #8C1D18 !important;
    text-transform: uppercase;
}
.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 6px;
    font-weight: 700;
    font-size: 0.78rem;
}
.badge-grounded { background: #3B8A56; color: #FFFFFF !important; }
.badge-source { background: #F3ECE0; color: #7A1A15 !important; border: 1px solid #DFD3BE; }
.badge-abstain { background: #D97706; color: #FFFFFF !important; }
.badge-norag { background: #64748B; color: #FFFFFF !important; }
.badge-retrieval { background: #0284C7; color: #FFFFFF !important; }
.badge-cache { background: #2563EB; color: #FFFFFF !important; }
.ans-body {
    font-size: 1.03rem;
    font-weight: 500;
    line-height: 1.58;
    color: #1F1D1A !important;
}
.meta-row {
    font-size: 0.82rem;
    color: #5E5A54 !important;
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px dashed #E2D9C8;
}
.meta-row b, .meta-row i {
    color: #4A1C19 !important;
}

/* Custom Bronze Sun / Lotus Loading Card */
@keyframes heritageSpin {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}
@keyframes heritageShimmer {
    0% { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}
.heritage-loader-card {
    background: linear-gradient(135deg, #FFFFFF 0%, #FAF5EA 100%) !important;
    border: 1px solid #E2D9C8 !important;
    border-left: 4px solid #B89352 !important;
    border-radius: 10px !important;
    padding: 16px 20px !important;
    margin-bottom: 12px !important;
    display: flex;
    align-items: center;
    gap: 15px;
}
.heritage-emblem {
    width: 42px;
    height: 42px;
    flex-shrink: 0;
    animation: heritageSpin 3.2s linear infinite;
}
.heritage-loader-bar {
    height: 4px;
    width: 100%;
    border-radius: 999px;
    margin-top: 8px;
    background: linear-gradient(90deg, #8C1D18 0%, #B89352 50%, #8C1D18 100%);
    background-size: 200% 100%;
    animation: heritageShimmer 1.6s linear infinite;
}

/* 4. CỘT PHẢI — Thẻ 2: Gallery 4 ảnh dàn ngang 1 hàng, không nền đen */
.section-heading {
    font-size: 1.02rem;
    font-weight: 700;
    color: #1F1D1A !important;
    margin: 0 0 10px 0 !important;
}
.heritage-gallery,
.heritage-gallery .gallery-container,
.heritage-gallery .grid-wrap,
.heritage-gallery .grid-container {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 2px 0 !important;
}
.heritage-gallery button.thumbnail-item {
    border-radius: 8px !important;
    border: 2px solid #E2D9C8 !important;
    overflow: hidden !important;
    background: #FAF8F4 !important;
    aspect-ratio: 4 / 3 !important;
}
.heritage-gallery button.thumbnail-item.selected,
.heritage-gallery button.thumbnail-item:focus {
    border: 3px solid #B89352 !important;
    box-shadow: 0 0 0 2px rgba(184, 147, 82, 0.25) !important;
}
.heritage-gallery .caption-label {
    background: rgba(45, 17, 15, 0.82) !important;
    color: #FAF8F4 !important;
    font-size: 0.74rem !important;
}

/* 4. CỘT PHẢI — Thẻ 3: Chi tiết ảnh đang chọn & Tabs */
.heritage-tabs .tab-nav {
    border-bottom: 1.5px solid #E2D9C8 !important;
    background: transparent !important;
    display: flex !important;
    gap: 6px !important;
    margin-bottom: 12px !important;
}
.heritage-tabs .tab-nav button {
    color: #5E5A54 !important;
    font-weight: 600 !important;
    background: transparent !important;
    border: none !important;
    border-bottom: 3px solid transparent !important;
    padding: 8px 14px !important;
    font-size: 0.9rem !important;
}
.heritage-tabs .tab-nav button.selected {
    color: #1F1D1A !important;
    font-weight: 700 !important;
    border-bottom: 3px solid #8C1D18 !important;
    background: transparent !important;
}

/* Footer */
.app-footer {
    text-align: center;
    font-size: 0.82rem;
    color: #5E5A54 !important;
    margin-top: 12px;
    padding: 6px 0;
}
"""


def build_loading_html(question: str) -> str:
    """Custom bronze-gold Dong Son Sun animated emblem shown during retrieval & generation."""
    safe_q = (question or "").replace("<", "&lt;").replace(">", "&gt;")
    return f"""
    <div class="heritage-loader-card">
        <svg class="heritage-emblem" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg">
            <circle cx="32" cy="32" r="28" fill="none" stroke="#B89352" stroke-width="2.5" stroke-dasharray="6 4"/>
            <circle cx="32" cy="32" r="19" fill="none" stroke="#8C1D18" stroke-width="2.2"/>
            <g fill="#8C1D18">
                <polygon points="32,6 35,17 29,17"/>
                <polygon points="32,58 35,47 29,47"/>
                <polygon points="6,32 17,35 17,29"/>
                <polygon points="58,32 47,35 47,29"/>
                <polygon points="13.6,13.6 22.8,19.4 19.4,22.8"/>
                <polygon points="50.4,50.4 41.2,44.6 44.6,41.2"/>
                <polygon points="50.4,13.6 44.6,22.8 41.2,19.4"/>
                <polygon points="13.6,50.4 19.4,41.2 22.8,44.6"/>
            </g>
            <circle cx="32" cy="32" r="7" fill="#B89352"/>
            <circle cx="32" cy="32" r="3.5" fill="#FFFFFF"/>
        </svg>
        <div style="flex:1;">
            <div style="font-weight:700; color:#8C1D18; font-size:0.96rem;">
                Đang truy xuất kho 3,953 ảnh Di sản &amp; tổng hợp bằng {LLM_SHORT_NAME}...
            </div>
            <div style="font-size:0.84rem; color:#5E5A54; margin-top:2px;">
                Câu hỏi: <i>"{safe_q}"</i> — Dual FAISS + IDF → BLIP-ITM + OCR + NLI → Grounded LLM
            </div>
            <div class="heritage-loader-bar"></div>
        </div>
    </div>
    """


def format_answer_html(result: dict[str, Any]) -> str:
    mode = result.get("mode", "full_rag")
    abstained = result.get("abstained", False)
    cited_ids = result.get("cited_ids", [])
    timings = result.get("timings_ms", {})
    answer_text = result.get("answer", "")
    effective_q = result.get("effective_question", "")
    translated = result.get("translated", False)
    cache_hit = bool(result.get("cache_hit", False))

    cache_badge = '<span class="badge badge-cache">⚡ CACHE HIT</span>' if cache_hit else ""

    if mode == "no_rag":
        card_cls = "answer-card answer-card-norag"
        badges = f'<span class="badge badge-norag">NO-RAG (Chỉ LLM)</span> {cache_badge}'
    elif mode == "retrieval_only":
        card_cls = "answer-card answer-card-retrieval"
        cites_str = " ".join(cited_ids) if cited_ids else "—"
        badges = (
            f'<span class="badge badge-retrieval">🔎 RETRIEVAL-ONLY (VQA)</span> '
            f'<span class="badge badge-source">Ảnh top-1: {cites_str}</span> {cache_badge}'
        )
    elif abstained:
        card_cls = "answer-card answer-card-abstain"
        badges = f'<span class="badge badge-abstain">🛑 ABSTAINED</span> {cache_badge}'
    else:
        card_cls = "answer-card"
        cites_str = " ".join(cited_ids) if cited_ids else "—"
        badges = (
            f'<span class="badge badge-grounded">✓ GROUNDED</span> '
            f'<span class="badge badge-source">Nguồn: {cites_str}</span> {cache_badge}'
        )

    tr_note = f" | 🌐 Dịch CLIP/BLIP: <i>\"{effective_q}\"</i>" if translated else ""
    if cache_hit:
        orig_ms = result.get("original_total_ms", 0.0)
        timing_str = (
            f"⚡ Cache Hit: <b>{timings.get('total_ms', 0):.2f} ms</b> "
            f"(tiết kiệm ~{orig_ms:.0f} ms so với chạy gốc)"
        )
    else:
        timing_str = (
            f"⏱ Tổng thời gian: <b>{timings.get('total_ms', 0):.0f} ms</b> "
            f"(CLIP {timings.get('clip_ms', 0):.0f}ms • BLIP-ITM {timings.get('blip_ms', 0):.0f}ms • "
            f"VQA/OCR/NLI {timings.get('evidence_ms', 0):.0f}ms • {LLM_SHORT_NAME} {timings.get('gen_ms', 0):.0f}ms)"
        )

    return (
        f'<div class="{card_cls}">'
        f'<div class="ans-header-row"><span class="ans-title">CÂU TRẢ LỜI</span>{badges}</div>'
        f'<div class="ans-body">{answer_text}</div>'
        f'<div class="meta-row">{timing_str}{tr_note}</div>'
        f"</div>"
    )


def format_evidence_dataframe(evidence_items: list[dict[str, Any]], cited_ids: list[str]) -> pd.DataFrame:
    if not evidence_items:
        return pd.DataFrame(
            columns=[
                "ID",
                "Trích dẫn?",
                "Chủ đề",
                "Combined",
                "BLIP-ITM",
                "Cultural-Sim",
                "Text Rerank",
                "Thông tin Văn hóa / Du lịch",
                "Caption",
                "VQA Answer",
                "OCR Text",
                "Nguồn",
            ]
        )
    cited_set = set(cited_ids)
    rows = []
    for it in evidence_items:
        desc_txt = (it.get("text_evidence") or [it.get("claim", "")])[0]
        if len(desc_txt) > 130:
            desc_txt = desc_txt[:130].rsplit(" ", 1)[0] + "..."
        rows.append(
            {
                "ID": it["citation_id"],
                "Trích dẫn?": "⭐ CÓ" if it["citation_id"] in cited_set else "",
                "Chủ đề": it.get("category_vi") or it.get("label", "") or "—",
                "Combined": round(it.get("combined_evidence_score", 0.0), 3),
                "BLIP-ITM": round(it.get("blip_score", 0.0), 3),
                "Cultural-Sim": round(it.get("news_text_score", 0.0), 3),
                "Text Rerank": round(it.get("text_rerank_score", 0.0), 3),
                "Thông tin Văn hóa / Du lịch": desc_txt or "—",
                "Caption": it.get("caption", ""),
                "VQA Answer": it.get("vqa_answer", ""),
                "OCR Text": it.get("ocr_text", "") or "—",
                "Nguồn": it.get("source", ""),
            }
        )
    return pd.DataFrame(rows)


def format_evidence_gallery(evidence_items: list[dict[str, Any]], cited_ids: list[str]) -> list[tuple[str, str]]:
    cited_set = set(cited_ids)
    gallery_items: list[tuple[str, str]] = []
    for it in evidence_items:
        prefix = "⭐ " if it["citation_id"] in cited_set else ""
        cat_label = it.get("category_vi") or it.get("label", "")
        label = f"{prefix}{it['citation_id']} • {cat_label} (BLIP:{it['blip_score']:.2f})"
        gallery_items.append((it["file_path"], label))
    return gallery_items


def format_cultural_detail_md(evidence_items: list[dict[str, Any]], idx: int) -> str:
    """Format Vietnamese heritage & cultural context for the selected gallery image."""
    if not evidence_items or idx < 0 or idx >= len(evidence_items):
        return "*Bấm vào một ảnh ở trên để xem mô tả chi tiết, nguồn dữ liệu và ngữ cảnh văn hóa / lịch sử.*"

    it = evidence_items[idx]
    cid = it.get("citation_id", f"[IMG-{idx + 1:02d}]")
    cat = it.get("category_vi") or it.get("label") or "—"
    kw = it.get("keyword") or "—"
    src = it.get("source") or "—"
    ev_texts = it.get("text_evidence") or []
    desc = ev_texts[0] if ev_texts else (it.get("claim") or "—")
    cultural_note = ev_texts[1] if len(ev_texts) > 1 else (it.get("ruling_outline") or "")
    qa_pairs = it.get("qa_pairs") or []

    lines = [
        f"**Ảnh đang chọn:** `{cid}` — {cat} (`{kw}`)",
        "",
        f"**Nguồn:** `{src}`",
        "",
        f"**Mô tả chi tiết:** {desc}",
    ]
    if cultural_note:
        lines.extend(["", f"**Ngữ cảnh văn hóa · Lịch sử:** {cultural_note}"])
    if qa_pairs:
        lines.extend(["", "**Thông tin hỏi–đáp tham chiếu:**"])
        for qa in qa_pairs[:2]:
            q_str = qa.get("question", "").strip()
            a_str = qa.get("answer", "").strip()
            exp_str = qa.get("explanation", "").strip()
            if q_str and a_str:
                extra = f" — _{exp_str}_" if exp_str else ""
                lines.append(f"- **{q_str}** → {a_str}{extra}")
    return "\n".join(lines)


def format_tech_detail_md(evidence_items: list[dict[str, Any]], idx: int) -> str:
    """Format technical scores, BLIP Caption/VQA, and OCR text for the selected gallery image."""
    if not evidence_items or idx < 0 or idx >= len(evidence_items):
        return "*Hiển thị điểm Combined, BLIP-ITM, CLIP-Sim, Cultural-Sim, Text Rerank, OCR Text và BLIP Caption.*"

    it = evidence_items[idx]
    cid = it.get("citation_id", f"[IMG-{idx + 1:02d}]")
    lines = [
        f"**Phân tích kỹ thuật cho `{cid}`** (`{it.get('source', '—')}`)",
        "",
        f"- **Combined Evidence Score:** `{it.get('combined_evidence_score', 0.0):.3f}`",
        f"- **BLIP-ITM Score:** `{it.get('blip_score', 0.0):.3f}` | **CLIP Visual Score:** `{it.get('clip_score', 0.0):.3f}`",
        f"- **Cultural-Sim (Multilingual):** `{it.get('news_text_score', 0.0):.3f}` | **Text Cross-Encoder Rerank:** `{it.get('text_rerank_score', 0.0):.3f}`",
        f"- **BLIP Caption:** `{it.get('caption', '') or '—'}`",
        f"- **BLIP-VQA Answer:** `{it.get('vqa_answer', '') or '—'}`",
        f"- **OCR Text (RapidOCR):** `{it.get('ocr_text', '') or '—'}`",
    ]
    return "\n".join(lines)


def format_inspector_md(result: dict[str, Any]) -> str:
    contr = result.get("contradiction", {})
    conflicts = contr.get("conflicts", [])
    lines = [
        "#### 1. Kiểm tra Mâu thuẫn Bằng chứng (NLI Contradiction Check)",
        f"- **Phát hiện mâu thuẫn:** `{'CÓ' if contr.get('has_contradiction') else 'KHÔNG'}`",
        f"- **Xác suất mâu thuẫn cao nhất:** `{contr.get('max_contradiction_prob', 0.0):.3f}`",
    ]
    if conflicts:
        for c in conflicts:
            lines.append(f"  - ⚠️ **{c['pair']}**: `{c['contradiction_prob']:.3f}` ({c['reason']})")
    if result.get("abstention_reason"):
        lines.append(f"- **Lý do từ chối trả lời:** {result['abstention_reason']}")

    lines.extend(
        [
            "",
            f"#### 2. Bounded Context đã đưa vào {LLM_SHORT_NAME}",
            "```text",
            result.get("context_used", "") or "(Không dùng context ảnh ở chế độ No-RAG)",
            "```",
        ]
    )
    return "\n".join(lines)


def _build_heritage_theme() -> gr.themes.Base:
    return gr.themes.Base(
        primary_hue=gr.themes.colors.amber,
        neutral_hue=gr.themes.colors.stone,
    ).set(
        body_background_fill="#F5F1E9",
        body_text_color="#1F1D1A",
        body_text_color_subdued="#5E5A54",
        background_fill_primary="#FFFFFF",
        background_fill_secondary="#FAF8F4",
        block_background_fill="#FAF8F4",
        block_border_color="#E2D9C8",
        block_title_text_color="#1F1D1A",
        block_label_text_color="#1F1D1A",
        input_background_fill="#FFFFFF",
        input_border_color="#DCD4C6",
        slider_color="#B89352",
        checkbox_background_color_selected="#B89352",
        checkbox_border_color_selected="#B89352",
        button_secondary_background_fill="#F2EFE9",
        button_secondary_border_color="#DCD4C6",
        button_secondary_text_color="#1F1D1A",
    )


def create_app(preload_all: bool = False) -> gr.Blocks:
    pipeline = MultimodalRAGPipeline(preload_all=preload_all)

    def format_telemetry(pipe: MultimodalRAGPipeline) -> tuple[str, pd.DataFrame]:
        tel = pipe.get_system_telemetry()
        mem = tel["memory"]
        qc = tel["query_cache"]
        dc = tel["evidence_disk_cache"]
        md = (
            f"#### 💾 Bộ nhớ & Cache 2 tầng\n"
            f"- **GPU VRAM:** đang dùng `{mem['vram_allocated_gb']:.2f} GB` | "
            f"đỉnh (Peak): `{mem['vram_peak_gb']:.2f} GB` / `{mem['vram_total_gb']:.2f} GB` | "
            f"**RAM tiến trình:** `{mem['ram_rss_gb']:.2f} GB`\n"
            f"- **Tier-2 Query LRU Cache:** `{qc['size']}/{qc['maxsize']}` mục | "
            f"Hits: `{qc['hits']}` • Misses: `{qc['misses']}` • Hit rate: `{qc['hit_rate']*100:.1f}%`\n"
            f"- **Tier-1 Disk Evidence Cache (`artifacts/evidence_cache.json`):** "
            f"Caption cached: `{dc['cached_captions']}` (hits `{dc['caption_hits']}`) • "
            f"OCR cached: `{dc['cached_ocr']}` (hits `{dc['ocr_hits']}`)\n"
        )
        return md, pd.DataFrame(tel["models"])

    def on_ask(
        question: str,
        mode_label: str,
        top_k: int,
        top_n: int,
        min_blip: float,
        min_clip: float,
        enable_ocr: bool,
        enable_text_rerank: bool,
        enable_contradiction: bool,
        contr_thresh: float,
        use_cache: bool,
    ):
        yield (
            build_loading_html(question),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
        )

        mode = MODE_MAP.get(mode_label, "full_rag")
        res = pipeline.run(
            question=question,
            mode=mode,
            top_n=int(top_n),
            top_k=int(top_k),
            min_blip_score=float(min_blip),
            min_clip_score=float(min_clip),
            enable_ocr=bool(enable_ocr),
            enable_text_rerank=bool(enable_text_rerank),
            enable_contradiction_check=bool(enable_contradiction),
            contradiction_threshold=float(contr_thresh),
            auto_translate_vi=True,
            use_cache=bool(use_cache),
        )
        ans_html = format_answer_html(res)
        gal = format_evidence_gallery(res["evidence_items"], res["cited_ids"])
        df = format_evidence_dataframe(res["evidence_items"], res["cited_ids"])
        insp = format_inspector_md(res)
        cult_md = format_cultural_detail_md(res["evidence_items"], 0)
        tech_md = format_tech_detail_md(res["evidence_items"], 0)
        tel_md, reg_df = format_telemetry(pipeline)
        yield ans_html, gal, cult_md, tech_md, df, insp, res["evidence_items"], tel_md, reg_df

    def on_select_gallery(evt: gr.SelectData, evidence_items: list[dict[str, Any]]) -> tuple[str, str]:
        idx = evt.index if isinstance(evt.index, int) else (evt.index[0] if evt.index else 0)
        items = evidence_items or []
        return format_cultural_detail_md(items, int(idx)), format_tech_detail_md(items, int(idx))

    def on_clear_cache():
        pipeline.clear_caches(include_disk=False)
        return format_telemetry(pipeline)

    theme = _build_heritage_theme()
    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs: dict[str, Any] = {"title": "Di sản & Văn hóa Việt Nam — Multimodal RAG"}
    if "theme" in blocks_params:
        blocks_kwargs["theme"] = theme
    if "css" in blocks_params:
        blocks_kwargs["css"] = CUSTOM_CSS
    if "head" in blocks_params:
        blocks_kwargs["head"] = FORCE_LIGHT_HEAD

    with gr.Blocks(**blocks_kwargs) as demo:
        # 1. HEADER TRÊN CÙNG (Nâu đỏ đậm + Vàng đồng)
        gr.HTML(
            f"""
            <div class="app-header">
                <div>
                    <h1>DI SẢN &amp; VĂN HÓA VIỆT NAM — HỎI ĐÁP ĐA PHƯƠNG THỨC</h1>
                    <p>Hệ thống truy xuất &amp; trả lời có dẫn chứng hình ảnh (Grounded Multimodal RAG)</p>
                </div>
                <div style="display:flex; gap:8px; flex-wrap:wrap;">
                    <span class="tech-badge">CLIP + FAISS</span>
                    <span class="tech-badge">BLIP-ITM + OCR</span>
                    <span class="tech-badge">{LLM_SHORT_NAME}</span>
                    <span class="tech-badge">⚡ {DEVICE.upper()}</span>
                </div>
            </div>
            """
        )

        with gr.Row(equal_height=False):
            # 2. CỘT TRÁI (scale=4) — Chia thành 2 thẻ sáng tách biệt
            with gr.Column(scale=4, min_width=340):
                # Thẻ 1: Nhập liệu & Chế độ
                with gr.Column(elem_classes="panel-card"):
                    question_box = gr.Textbox(
                        label="",
                        show_label=False,
                        placeholder="Ví dụ: Kiệu Hoa là phương tiện để làm gì?",
                        lines=2,
                        elem_classes="light-textbox",
                    )
                    with gr.Row():
                        ask_btn = gr.Button("🔍 Hỏi đáp có dẫn chứng", elem_classes="primary-btn", scale=3)
                        clear_btn = gr.Button("Xoá", elem_classes="secondary-btn", scale=1)

                    mode_radio = gr.Radio(
                        choices=list(MODE_MAP.keys()),
                        value=list(MODE_MAP.keys())[0],
                        label="Chế độ so sánh (Full RAG vs Retrieval-only vs No-RAG)",
                        elem_classes="heritage-radio",
                    )

                    with gr.Accordion("💡 Câu hỏi mẫu nhanh", open=False, elem_classes="heritage-accordion"):
                        gr.Examples(
                            examples=[[q] for q in SAMPLE_QUESTIONS],
                            inputs=[question_box],
                            label="",
                        )

                # Thẻ 2: Cấu hình nâng cao (nền sáng #FAF8F4, thanh trượt & tick vàng đồng #B89352)
                with gr.Accordion("⚙️ Cấu hình nâng cao (Evidence, Ngưỡng & Cache)", open=True, elem_classes="heritage-accordion"):
                    top_k = gr.Slider(2, 6, value=DEFAULT_TOP_K_EVIDENCE, step=1, label="Số ảnh bằng chứng (Top-K Evidence)")
                    top_n = gr.Slider(10, 40, value=DEFAULT_TOP_N_CANDIDATES, step=5, label="Top-N ứng viên từ CLIP")
                    min_blip = gr.Slider(0.10, 0.85, value=DEFAULT_MIN_BLIP_SCORE, step=0.05, label="Ngưỡng từ chối BLIP-ITM tối thiểu")
                    min_clip = gr.Slider(0.15, 0.32, value=DEFAULT_MIN_CLIP_SCORE, step=0.01, label="Ngưỡng từ chối CLIP tối thiểu")
                    enable_ocr = gr.Checkbox(value=True, label="🔤 Bật OCR đọc chữ biển báo / tài liệu trong ảnh")
                    enable_text_rerank = gr.Checkbox(value=True, label="📑 Bật Text Cross-Encoder Reranker cho bằng chứng")
                    enable_contradiction = gr.Checkbox(value=True, label="⚖️ Bật Kiểm tra Mâu thuẫn (NLI Contradiction Check)")
                    contr_thresh = gr.Slider(0.40, 0.95, value=DEFAULT_CONTRADICTION_THRESHOLD, step=0.05, label="Ngưỡng xác suất mâu thuẫn NLI")
                    use_cache = gr.Checkbox(value=True, label="⚡ Bật Cache 2 tầng (Query LRU + Disk OCR/Caption)")
                    clear_cache_btn = gr.Button("🗑️ Xóa Query Cache", elem_classes="secondary-btn", size="sm")

            # 3. CỘT PHẢI (scale=8) — 3 thẻ xếp dọc
            with gr.Column(scale=8, min_width=560):
                # Thẻ 1: Câu trả lời
                answer_html = gr.HTML(
                    value=(
                        '<div class="answer-card">'
                        '<div class="ans-header-row"><span class="ans-title">CÂU TRẢ LỜI</span></div>'
                        '<div class="ans-body" style="color:#5E5A54; font-style:italic;">'
                        'Nhập câu hỏi bên trái rồi bấm <b>Hỏi đáp có dẫn chứng</b> để hệ thống truy xuất bằng chứng và tổng hợp câu trả lời...'
                        '</div></div>'
                    )
                )

                # Thẻ 2: Gallery ảnh bằng chứng dàn ngang 4 cột (preview=False)
                evidence_state = gr.State([])
                with gr.Column(elem_classes="panel-card-white"):
                    gr.HTML('<div class="section-heading">Ảnh bằng chứng truy xuất được (Top-K Evidence)</div>')
                    evidence_gallery = gr.Gallery(
                        label="",
                        show_label=False,
                        columns=4,
                        rows=1,
                        preview=False,
                        allow_preview=True,
                        object_fit="cover",
                        height="auto",
                        elem_classes="heritage-gallery",
                    )

                # Thẻ 3: Chi tiết ảnh đang chọn + Tabs
                with gr.Column(elem_classes="panel-card-white"):
                    gr.HTML('<div class="section-heading">Chi tiết ảnh đang chọn</div>')
                    with gr.Tabs(elem_classes="heritage-tabs"):
                        with gr.Tab("📖 Thông tin Di sản & Ngữ cảnh"):
                            cultural_detail_md = gr.Markdown(
                                "*Bấm vào một ảnh ở trên để xem mô tả chi tiết và ngữ cảnh văn hóa / lịch sử.*"
                            )
                        with gr.Tab("🔬 Phân tích Kỹ thuật"):
                            tech_detail_md = gr.Markdown(
                                "*Hiển thị điểm Combined, BLIP-ITM, CLIP-Sim, Cultural-Sim, Text Rerank, OCR Text và BLIP Caption.*"
                            )
                        with gr.Tab("📊 Bảng Evidence tổng hợp"):
                            evidence_df = gr.Dataframe(
                                value=format_evidence_dataframe([], []),
                                interactive=False,
                                wrap=True,
                            )
                        with gr.Tab("🔍 Mâu thuẫn NLI & Context"):
                            inspector_md = gr.Markdown("Chưa có dữ liệu.")
                        with gr.Tab("⚙️ Model Registry & Cache"):
                            init_tel_md, init_reg_df = format_telemetry(pipeline)
                            telemetry_md = gr.Markdown(init_tel_md)
                            registry_df = gr.Dataframe(value=init_reg_df, interactive=False, wrap=True)

        gr.HTML(
            '<div class="app-footer">Hệ thống hỏi đáp Multimodal RAG — Di sản văn hóa Việt Nam (Viet-Cultural-VQA • 3,953 ảnh)</div>'
        )

        inputs = [
            question_box,
            mode_radio,
            top_k,
            top_n,
            min_blip,
            min_clip,
            enable_ocr,
            enable_text_rerank,
            enable_contradiction,
            contr_thresh,
            use_cache,
        ]
        outputs = [
            answer_html,
            evidence_gallery,
            cultural_detail_md,
            tech_detail_md,
            evidence_df,
            inspector_md,
            evidence_state,
            telemetry_md,
            registry_df,
        ]

        ask_btn.click(fn=on_ask, inputs=inputs, outputs=outputs, show_progress="hidden")
        question_box.submit(fn=on_ask, inputs=inputs, outputs=outputs, show_progress="hidden")
        evidence_gallery.select(
            fn=on_select_gallery,
            inputs=[evidence_state],
            outputs=[cultural_detail_md, tech_detail_md],
            show_progress="hidden",
        )
        clear_cache_btn.click(fn=on_clear_cache, outputs=[telemetry_md, registry_df], show_progress="hidden")
        clear_btn.click(
            fn=lambda: (
                "",
                '<div class="answer-card"><div class="ans-header-row"><span class="ans-title">CÂU TRẢ LỜI</span></div><div class="ans-body" style="color:#5E5A54; font-style:italic;">Đã xoá.</div></div>',
                [],
                format_cultural_detail_md([], -1),
                format_tech_detail_md([], -1),
                format_evidence_dataframe([], []),
                "Chưa có dữ liệu.",
                [],
                *format_telemetry(pipeline),
            ),
            outputs=[question_box, *outputs],
            show_progress="hidden",
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Grounded Multimodal RAG Gradio App.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--preload-all", action="store_true", help="Preload all models on startup.")
    args = parser.parse_args()

    demo = create_app(preload_all=args.preload_all)
    launch_params = inspect.signature(demo.launch).parameters
    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    launch_kwargs: dict[str, Any] = {
        "server_name": args.host,
        "server_port": args.port,
        "inbrowser": True,
        "allowed_paths": [str(IMAGES_DIR), str(IMAGES_DIR.resolve())],
    }
    if "css" in launch_params and "css" not in blocks_params:
        launch_kwargs["css"] = CUSTOM_CSS
    if "theme" in launch_params and "theme" not in blocks_params:
        launch_kwargs["theme"] = _build_heritage_theme()
    if "head" in launch_params and "head" not in blocks_params:
        launch_kwargs["head"] = FORCE_LIGHT_HEAD
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
