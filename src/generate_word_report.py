"""Generate High-Resolution Charts, 12-Category Visual Grid & Final Academic Word Report (.docx).

Formatted following the standard University of Transport and Communications (UTC - Khoa Đào tạo Quốc tế)
assignment report layout:
- Cover page, Table of Contents, List of Tables, List of Figures, Abbreviations & Glossary
- Acknowledgments & Preface
- Chapter 1: Overview, Problem Statement, Requirements, Technology Stack
- Chapter 2: System Analysis & Design (Offline/Online Pipelines, 3,953-image KB, Dual FAISS + IDF,
  Evidence & Verification, 2-Layer Abstention, Qwen2.5-3B-Instruct 4-bit + CJK Blocker + Citation Verifier)
- Chapter 3: Implementation & Quantitative Evaluation (105q Baseline, 36q 6-config Ablation,
  Latency/VRAM/RAM Profiling, Gradio Light-Mode UI)
- Chapter 4: Testing, Real Query Case Studies, Automatic Error Analysis, 8-Bug Fix Log & Unit/E2E Suite
- Conclusion, Strengths/Weaknesses, Roadmap, References, Appendix A (Tree) & Appendix B (config.py)

Exports: `reports/Bao_Cao_Project3_Multimodal_RAG.docx`
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.config import (
    ARTIFACTS_DIR,
    DEFAULT_BLIP_WEIGHT,
    DEFAULT_CLIP_WEIGHT,
    DEFAULT_CONTRADICTION_THRESHOLD,
    DEFAULT_MIN_BLIP_SCORE,
    DEFAULT_MIN_CLIP_SCORE,
    DEFAULT_MIN_NEWS_TEXT_SCORE,
    DEFAULT_MIN_TEXT_RERANK_SCORE,
    DEFAULT_TOP_K_EVIDENCE,
    DEFAULT_TOP_N_CANDIDATES,
    GENERATOR_MODEL_ID,
    MAX_CONTEXT_CHARS,
    MAX_NEW_TOKENS,
    METADATA_PATH,
    PROJECT_ROOT,
    REPORTS_DIR,
    ensure_dirs,
)

CHARTS_DIR = REPORTS_DIR / "charts"
DOCX_PATH = REPORTS_DIR / "Bao_Cao_Project3_Multimodal_RAG.docx"

# Uploaded real screenshots of the new Light Mode "Giấy Dó & Son Trầm" UI
UPLOAD_DIR = Path(r"C:\Users\ASUS\.gemini\antigravity\brain\1890deb9-ad50-4a5c-842d-7da0cd7cb6d6\.user_uploaded")
UI_SHOT_GROUNDED_ANS = UPLOAD_DIR / "media_1796031094630_ae5043db.png"
UI_SHOT_RETRIEVAL = UPLOAD_DIR / "media_1796030410293_a4e60365.jpg"
UI_SHOT_ABSTAINED = UPLOAD_DIR / "media_1796028991692_9919409d.jpg"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
CRIMSON = RGBColor(0x8C, 0x1D, 0x18)
TEAL = RGBColor(0x0E, 0x74, 0x90)
DARK_TEXT = RGBColor(0x1F, 0x29, 0x37)
MUTED_TEXT = RGBColor(0x4B, 0x55, 0x63)


def _setup_matplotlib() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8


def generate_architecture_diagram(out_path: Path) -> None:
    """Figure 2.1: Offline Indexing vs Online Multimodal RAG Architecture."""
    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=220)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    def draw_box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.6
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.26, title, ha="center", va="top", fontsize=9.1, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h - 0.54, body, ha="center", va="top", fontsize=7.5, color="#334155", linespacing=1.28)

    def arrow(x1: float, y1: float, x2: float, y2: float, label: str = "") -> None:
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", color="#334155", lw=1.4)
        )
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.10, label, ha="center", va="bottom", fontsize=7.2, color="#0F172A")

    off_bg = mpatches.FancyBboxPatch((0.2, 4.78), 11.6, 1.82, boxstyle="round,pad=0.05", facecolor="#F0F9FF", edgecolor="#0284C7", lw=1.2, ls="--")
    on_bg = mpatches.FancyBboxPatch((0.2, 0.25), 11.6, 4.22, boxstyle="round,pad=0.05", facecolor="#F8FAFC", edgecolor="#1E3A8A", lw=1.2)
    ax.add_patch(off_bg)
    ax.add_patch(on_bg)
    ax.text(0.4, 6.45, "PIPELINE 1: OFFLINE INDEXING (build_viet_cultural_index.py)", fontsize=9.4, fontweight="bold", color="#0369A1")
    ax.text(0.4, 4.30, "PIPELINE 2: ONLINE GROUNDED MULTIMODAL RAG (rag_pipeline.py + model_registry.py + cache_manager.py)", fontsize=9.2, fontweight="bold", color="#1E3A8A")

    draw_box(0.45, 4.98, 2.5, 1.22, "1. Kho Viet-Cultural-VQA", "3,953 anh (12 chu de VN)\nMo ta + Ngu canh + 4 QA", "#E0F2FE", "#0284C7")
    draw_box(3.45, 4.98, 2.7, 1.22, "2. Dual Feature Encoder", "CLIP ViT-B/32 (512-d, CUDA)\nMultilingual MiniLM (384-d)", "#DBEAFE", "#2563EB")
    draw_box(6.65, 4.98, 2.4, 1.22, "3. Dual FAISS Index", "faiss.index (7.72 MB)\nfaiss_text.index (5.79 MB)", "#E0E7FF", "#4F46E5")
    draw_box(9.5, 4.98, 2.1, 1.22, "4. IDF & Disk Cache", "metadata.json + Cultural KB\nBang IDF + evidence_cache", "#EDE9FE", "#7C3AED")
    arrow(2.95, 5.59, 3.45, 5.59)
    arrow(6.15, 5.59, 6.65, 5.59)
    arrow(9.05, 5.59, 9.5, 5.59)

    draw_box(0.45, 2.65, 2.1, 1.4, "User Query (Vi/En)", "Tier-2 LRU Query Cache\n(Hit -> 0.2 ms)\nModel Registry (8 models)", "#FEF3C7", "#D97706")
    draw_box(2.95, 2.65, 2.6, 1.4, "Stage 1: Hybrid Retrieval", "CLIP + Multilingual FAISS\n+ IDF Rare-Word & No-Accent\n+ BLIP-ITM Rerank (Top-4)", "#DCFCE7", "#16A34A")
    draw_box(5.95, 2.65, 2.75, 1.4, "Stage 2: Evidence & Verify", "Batched BLIP Caption & VQA\nParallel RapidOCR (Disk Cache)\nText Reranker + NLI (CPU)", "#CCFBF1", "#0D9488")
    draw_box(9.1, 2.65, 2.5, 1.4, "Stage 3: Abstention Gate", "Kiem duyet da tin hieu:\nCultural-Sim, BLIP, Rerank\n+ NLI Conflict -> ABSTAIN", "#FEE2E2", "#DC2626")

    arrow(2.55, 3.35, 2.95, 3.35)
    arrow(5.55, 3.35, 5.95, 3.35)
    arrow(8.7, 3.35, 9.1, 3.35)

    ax.plot([7.85, 7.85, 4.25], [4.98, 4.56, 4.56], color="#0369A1", lw=1.5)
    ax.annotate("", xy=(4.25, 4.05), xytext=(4.25, 4.56), arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", color="#0369A1", lw=1.5))
    ax.text(6.05, 4.56, "Dual FAISS + IDF", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0369A1",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#0369A1", lw=0.8))

    draw_box(0.45, 0.52, 5.05, 1.55, "Stage 4: Grounded LLM (Qwen2.5-3B-Instruct 4-bit NF4)",
             "Doc truc tiep Top-4 anh bang Tieng Viet (khong dich 2 chieu)\n"
             "SuppressCJKLogitsProcessor (0% ky tu ngoai lai) + INSUFFICIENT_EVIDENCE\n"
             "verify_and_repair_citations() doi chieu ma [IMG-XX] theo trong so IDF", "#EDE9FE", "#6D28D9")
    draw_box(6.0, 0.52, 5.6, 1.55, "Gradio Web UI (Giay Do & Son Tram) + Telemetry",
             "Answer Card (GROUNDED / ABSTAINED / RETRIEVAL-ONLY / NO-RAG / CACHE)\n"
             "4-Column Gallery + Tab Di san & Ky thuat + Evidence Table + NLI Inspector\n"
             "Tab Model Registry, Lazy Loading, Cache Stats & Peak VRAM / RAM", "#E0F2FE", "#0369A1")

    arrow(10.35, 2.65, 10.35, 2.24)
    ax.plot([10.35, 2.95], [2.24, 2.24], color="#334155", lw=1.4)
    arrow(2.95, 2.24, 2.95, 2.08, "Dat nguong -> Sinh cau tra loi")
    arrow(5.5, 1.30, 6.0, 1.30)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate_12_category_grid(meta_records: list[dict[str, Any]], out_path: Path) -> None:
    """Figure 2.2: Visual 3x4 grid showcasing 12 Vietnamese cultural categories from actual KB images."""
    seen_cats: dict[str, dict[str, Any]] = {}
    for rec in meta_records:
        cat = rec.get("category_vi", "")
        fp = PROJECT_ROOT / rec.get("file_path", "")
        if cat and cat not in seen_cats and fp.exists():
            seen_cats[cat] = rec
        if len(seen_cats) >= 12:
            break

    items = list(seen_cats.items())[:12]
    if not items:
        return

    fig, axes = plt.subplots(3, 4, figsize=(11.6, 8.2), dpi=200)
    fig.suptitle("MINH HỌA 12 CHỦ ĐỀ VĂN HÓA, DI SẢN & DU LỊCH VIỆT NAM (VIET-CULTURAL-VQA)", fontsize=11.5, fontweight="bold", color="#1B365D", y=0.97)
    for ax, (cat, rec) in zip(axes.flat, items):
        fp = PROJECT_ROOT / rec["file_path"]
        try:
            with Image.open(fp) as im:
                rgb = im.convert("RGB")
                # Center-crop to 4:3 aspect ratio for neat grid
                w, h = rgb.size
                target_ratio = 4.0 / 3.0
                if w / max(h, 1) > target_ratio:
                    nw = int(h * target_ratio)
                    left = (w - nw) // 2
                    rgb = rgb.crop((left, 0, left + nw, h))
                else:
                    nh = int(w / target_ratio)
                    top = (h - nh) // 2
                    rgb = rgb.crop((0, top, w, top + nh))
                ax.imshow(rgb)
        except Exception:
            pass
        kw = rec.get("keyword", "")
        ax.set_title(f"{cat}\n({kw})", fontsize=8.4, fontweight="bold", color="#1F2937", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#B89352")
            spine.set_linewidth(1.4)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.89, bottom=0.02, wspace=0.10, hspace=0.34)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_baseline_chart(df: pd.DataFrame, out_path: Path) -> None:
    """Figure 3.1: Baseline Quality Comparison across 5 Metrics."""
    metrics = ["Recall@K", "Answer_Correctness", "Citation_Accuracy", "Groundedness", "Abstention_Accuracy"]
    labels = ["Recall@K", "Answer\nCorrectness", "Citation\nAccuracy", "Groundedness", "Abstention\nAccuracy"]
    short_names = []
    for s in df["System"]:
        if "no-RAG" in s:
            short_names.append("No-RAG (Qwen2.5-3B)")
        elif "retrieval-only" in s:
            short_names.append("Retrieval-only")
        else:
            short_names.append("Full Grounded RAG")

    x = np.arange(len(metrics))
    width = 0.25
    colors = ["#94A3B8", "#38BDF8", "#0F766E"]

    fig, ax = plt.subplots(figsize=(10.2, 4.6), dpi=220)
    for i, (_, row) in enumerate(df.iterrows()):
        vals = [float(row[m]) * 100.0 for m in metrics]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=short_names[i], color=colors[i % len(colors)], edgecolor="#1E293B", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.set_ylabel("Ty le dat duoc (%)", fontsize=9.8, fontweight="bold")
    ax.set_title("So sanh Hieu nang 3 Che do Baseline tren 105 Cau hoi (Viet-Cultural-VQA)", fontsize=11.2, fontweight="bold", pad=26)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=3, frameon=True, fontsize=8.8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate_ablation_chart(ab_df: pd.DataFrame, out_path: Path) -> None:
    """Figure 3.2: Ablation Study (Quality vs Latency including Warm Cache)."""
    if ab_df.empty:
        return
    names = [str(s).replace("Full Grounded RAG ", "Full RAG\n").replace("w/o ", "Khong co\n") for s in ab_df["System"]]
    y = np.arange(len(names))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.8), dpi=220, gridspec_kw={"width_ratios": [1.35, 1.0]})
    h = 0.25
    ax1.barh(y - h, ab_df["Recall@K"] * 100, h, label="Recall@K", color="#2563EB")
    ax1.barh(y, ab_df["Citation_Accuracy"] * 100, h, label="Citation Acc", color="#0D9488")
    ax1.barh(y + h, ab_df["Abstention_Accuracy"] * 100, h, label="Abstention Acc", color="#F59E0B")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 112)
    ax1.set_xlabel("Ty le (%)", fontsize=9.3, fontweight="bold")
    ax1.set_title("Ablation Study — Dong gop tung thanh phan", fontsize=10.0, fontweight="bold", pad=24)
    ax1.grid(axis="x", linestyle="--", alpha=0.45)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, frameon=True, fontsize=7.8)

    lat_vals = ab_df["Avg_Latency_ms"].astype(float).tolist()
    bar_colors = ["#10B981" if v < 100 else "#3B82F6" for v in lat_vals]
    bars = ax2.barh(y, lat_vals, height=0.52, color=bar_colors, edgecolor="#1E293B", linewidth=0.6)
    for b, v in zip(bars, lat_vals):
        ax2.text(v + max(lat_vals) * 0.02, b.get_y() + b.get_height() / 2, f"{v:.1f} ms", va="center", fontsize=8.1, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(names))
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(lat_vals) * 1.28 if lat_vals else 1000)
    ax2.set_xlabel("Do tre trung binh (ms)", fontsize=9.3, fontweight="bold")
    ax2.set_title("Do tre TB & Hieu qua Query Cache (0.2 ms)", fontsize=10.0, fontweight="bold", pad=24)
    ax2.grid(axis="x", linestyle="--", alpha=0.45)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate_latency_memory_chart(df: pd.DataFrame, out_path: Path) -> None:
    """Figure 3.3: Latency (Avg & P95) and Memory Footprint (Peak VRAM & RAM)."""
    short_names = []
    for s in df["System"]:
        if "no-RAG" in s:
            short_names.append("No-RAG\n(Qwen2.5-3B)")
        elif "retrieval-only" in s:
            short_names.append("Retrieval-only\n(CLIP+BLIP+VQA)")
        else:
            short_names.append("Full Grounded\nRAG")

    x = np.arange(len(short_names))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), dpi=220)
    w = 0.34
    b1 = ax1.bar(x - w / 2, df["Avg_Latency_ms"], w, label="Avg Latency (ms)", color="#2563EB")
    b2 = ax1.bar(x + w / 2, df["P95_Latency_ms"], w, label="P95 Latency (ms)", color="#93C5FD")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v + 120, f"{v:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.axhline(10000, color="#DC2626", linestyle="--", linewidth=1.1, label="Muc tran 10,000 ms (10s)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, fontsize=8.6)
    ax1.set_ylabel("Thoi gian (ms)", fontsize=9.3, fontweight="bold")
    ax1.set_title("Do tre Trung binh & P95 theo Che do", fontsize=10.0, fontweight="bold")
    ax1.set_ylim(0, max(float(df["P95_Latency_ms"].max()) * 1.22, 11200))
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.legend(fontsize=7.8)

    b3 = ax2.bar(x - w / 2, df["Peak_VRAM_GB"], w, label="Peak GPU VRAM (GB)", color="#0D9488")
    b4 = ax2.bar(x + w / 2, df["RAM_RSS_GB"], w, label="Process RAM RSS (GB)", color="#F59E0B")
    for bars in (b3, b4):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.axhline(6.14, color="#DC2626", linestyle="--", linewidth=1.1, label="Gioi han RTX 3060 (6.14 GB)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, fontsize=8.6)
    ax2.set_ylabel("Bo nho (GB)", fontsize=9.3, fontweight="bold")
    ax2.set_title("Tai nguyen Peak GPU VRAM & RAM", fontsize=10.0, fontweight="bold")
    ax2.set_ylim(0, max(float(df["RAM_RSS_GB"].max()) * 1.25, 7.2))
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.legend(fontsize=7.8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


# ------------------------- DOCX Helpers -------------------------

def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell: Any, top: int = 60, bottom: int = 60, left: int = 95, right: int = 95) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _add_page_number_footer(section: Any) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run_pre = p.add_run("Báo cáo Bài tập lớn — Multimodal RAG Có Dẫn Chứng (Du lịch & Văn hóa Việt Nam)  |  Trang ")
    run_pre.font.name = "Times New Roman"
    run_pre.font.size = Pt(9.0)
    run_pre.font.color.rgb = MUTED_TEXT
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    p._p.append(fld)


def _add_toc_field(doc: Document, instr: str, placeholder: str = "Nhấn chuột phải -> Update Field để cập nhật mục lục tự động.") -> None:
    """Insert a native clickable Word TOC field (hyperlinked with dotted leaders & live page numbers)."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    fld_instr = OxmlElement("w:instrText")
    fld_instr.set(qn("xml:space"), "preserve")
    fld_instr.text = f" {instr} "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(fld_instr)
    run._r.append(fld_sep)
    r_ph = p.add_run(placeholder)
    r_ph.italic = True
    r_ph.font.name = "Times New Roman"
    r_ph.font.size = Pt(10.5)
    r_ph.font.color.rgb = MUTED_TEXT
    r_end = p.add_run()
    r_end._r.append(fld_end)


def _add_front_title(doc: Document, text: str, is_major: bool = True) -> None:
    """Non-heading title for MỤC LỤC / DANH MỤC BẢNG / DANH MỤC HÌNH ẢNH so they don't self-list."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(11 if is_major else 9)
    p.paragraph_format.space_after = Pt(5 if is_major else 3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(14 if is_major else 12.5)
    r.font.color.rgb = NAVY if is_major else TEAL
    if is_major:
        pPr = p._p.get_or_add_pPr()
        pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="10" w:space="3" w:color="1B365D"/></w:pBdr>')
        pPr.append(pBdr)


def _add_h1(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="Heading 1")
    p.paragraph_format.space_before = Pt(11)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(14)
    r.font.color.rgb = NAVY
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="10" w:space="3" w:color="1B365D"/></w:pBdr>')
    pPr.append(pBdr)


def _add_h2(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="Heading 2")
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(12.5)
    r.font.color.rgb = TEAL


def _add_h3(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="Heading 3")
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(11.5)
    r.font.color.rgb = DARK_TEXT


def _add_p(doc: Document, text: str, bold_prefix: str = "", italic: bool = False, space_after: float = 4.0) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(11.5)
        rb.font.color.rgb = DARK_TEXT
    r = p.add_run(text)
    r.italic = italic
    r.font.name = "Times New Roman"
    r.font.size = Pt(11.5)
    r.font.color.rgb = DARK_TEXT


def _add_bullet(doc: Document, bold_prefix: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.line_spacing = 1.13
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(11)
        rb.font.color.rgb = DARK_TEXT
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(11)
    r.font.color.rgb = DARK_TEXT


def _add_code_block(doc: Document, code_text: str) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    _set_cell_shading(cell, "F8FAFC")
    _set_cell_margins(cell, top=80, bottom=80, left=120, right=120)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        '<w:left w:val="single" w:sz="16" w:space="0" w:color="1B365D"/>'
        '<w:top w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '</w:tcBorders>'
    ))
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.08
    r = p.add_run(code_text)
    r.font.name = "Consolas"
    r.font.size = Pt(8.6)
    r.font.color.rgb = DARK_TEXT
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def _add_styled_table(doc: Document, headers: list[str], rows: list[list[str]], font_size: float = 9.0, caption: str = "") -> None:
    if caption:
        pc = doc.add_paragraph(style="TableCaption")
        pc.paragraph_format.space_before = Pt(5)
        pc.paragraph_format.space_after = Pt(2)
        pc.paragraph_format.keep_with_next = True
        rc = pc.add_run(caption)
        rc.bold = True
        rc.italic = True
        rc.font.name = "Times New Roman"
        rc.font.size = Pt(10.5)
        rc.font.color.rgb = NAVY

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.style = "Table Grid"
    for c_idx, h in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        _set_cell_shading(cell, "1B365D")
        _set_cell_margins(cell, top=65, bottom=65, left=80, right=80)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(str(h))
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for r_idx, row in enumerate(rows):
        bg = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx + 1, c_idx)
            _set_cell_shading(cell, bg)
            _set_cell_margins(cell, top=55, bottom=55, left=75, right=75)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.10
            r = p.add_run(str(val))
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
            r.font.color.rgb = DARK_TEXT
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def _add_figure(doc: Document, img_path: Path, caption: str, width_inches: float = 5.7) -> None:
    if not img_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    w = Inches(min(width_inches, 5.8))
    try:
        p_img.add_run().add_picture(str(img_path), width=w)
    except Exception:
        import io
        from PIL import Image as PILImage
        buf = io.BytesIO()
        with PILImage.open(img_path) as im:
            im.convert("RGB").save(buf, format="PNG")
        buf.seek(0)
        p_img.add_run().add_picture(buf, width=w)

    p_cap = doc.add_paragraph(style="FigureCaption")
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(6)
    rc = p_cap.add_run(caption)
    rc.italic = True
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(10.0)
    rc.font.color.rgb = MUTED_TEXT


def _file_mb(path: Path) -> str:
    return f"{path.stat().st_size / (1024 * 1024):.2f} MB" if path.exists() else "—"


def build_word_report() -> Path:
    ensure_dirs()
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    _setup_matplotlib()

    comp_df = pd.read_csv(REPORTS_DIR / "rag_comparison.csv")
    ab_csv = REPORTS_DIR / "rag_ablation.csv"
    ab_df = pd.read_csv(ab_csv) if ab_csv.exists() else pd.DataFrame()
    err_path = REPORTS_DIR / "error_analysis.json"
    errors: list[dict[str, Any]] = json.loads(err_path.read_text(encoding="utf-8")) if err_path.exists() else []
    reg_path = REPORTS_DIR / "model_registry_status.json"
    reg_data: dict[str, Any] = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else {}
    meta_records: list[dict[str, Any]] = json.loads(METADATA_PATH.read_text(encoding="utf-8")) if METADATA_PATH.exists() else []
    cat_counts = Counter(rec.get("category_vi", "Khác") for rec in meta_records)

    # Generate high-res figures
    fig_arch = CHARTS_DIR / "fig1_architecture.png"
    fig_12cat = CHARTS_DIR / "fig2_12_categories.png"
    fig_base = CHARTS_DIR / "fig2_baseline_metrics.png"
    fig_abl = CHARTS_DIR / "fig3_ablation_study.png"
    fig_lat = CHARTS_DIR / "fig4_latency_memory.png"

    generate_architecture_diagram(fig_arch)
    generate_12_category_grid(meta_records, fig_12cat)
    generate_baseline_chart(comp_df, fig_base)
    generate_ablation_chart(ab_df, fig_abl)
    generate_latency_memory_chart(comp_df, fig_lat)

    full_row = comp_df.iloc[-1]
    norag_row = comp_df.iloc[0]
    ret_row = comp_df.iloc[1]
    warm_cache_ms = (
        float(ab_df[ab_df["System"].str.contains("Warm Query Cache", na=False)]["Avg_Latency_ms"].iloc[0])
        if (not ab_df.empty and ab_df["System"].str.contains("Warm Query Cache", na=False).any())
        else 0.2
    )

    doc = Document()

    # Section 0: Cover Page ONLY (exact UTC REPORT.docx margins + double navy border, no header/footer)
    sec_cover = doc.sections[0]
    sec_cover.page_width = Cm(21.0)
    sec_cover.page_height = Cm(29.7)
    sec_cover.top_margin = Cm(2.4)
    sec_cover.bottom_margin = Cm(2.4)
    sec_cover.left_margin = Cm(3.0)
    sec_cover.right_margin = Cm(2.0)
    sec_cover.different_first_page_header_footer = True
    pg_borders = parse_xml(
        f'<w:pgBorders {nsdecls("w")} w:offsetFrom="page">'
        '  <w:top w:val="double" w:color="1B365D" w:sz="12" w:space="24"/>'
        '  <w:left w:val="double" w:color="1B365D" w:sz="12" w:space="24"/>'
        '  <w:bottom w:val="double" w:color="1B365D" w:sz="12" w:space="24"/>'
        '  <w:right w:val="double" w:color="1B365D" w:sz="12" w:space="24"/>'
        '</w:pgBorders>'
    )
    sec_cover._sectPr.append(pg_borders)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(11.5)

    # Custom caption styles so Word can generate clickable List of Tables & List of Figures
    for style_name in ("TableCaption", "FigureCaption"):
        if style_name not in [s.name for s in doc.styles]:
            st = doc.styles.add_style(style_name, WD_STYLE_TYPE.PARAGRAPH)
            st.base_style = doc.styles["Normal"]
            st.font.name = "Times New Roman"
            st.font.size = Pt(10.0)

    # Style TOC 1/2/3 cleanly in Times New Roman
    for toc_lvl, (sz, is_b) in {"TOC 1": (11.0, True), "TOC 2": (10.5, False), "TOC 3": (10.0, False)}.items():
        if toc_lvl in [s.name for s in doc.styles]:
            st_toc = doc.styles[toc_lvl]
        else:
            st_toc = doc.styles.add_style(toc_lvl, WD_STYLE_TYPE.PARAGRAPH)
        st_toc.font.name = "Times New Roman"
        st_toc.font.size = Pt(sz)
        st_toc.font.bold = is_b

    # Tell Word to auto-update fields on open as an extra safeguard
    doc.settings.element.append(parse_xml(f'<w:updateFields {nsdecls("w")} w:val="true"/>'))

    # ===================== TRANG BÌA (CHUẨN 100% MẪU ĐH GTVT) =====================
    def _cover_line(text: str, size_pt: float, bold: bool = True, align=WD_ALIGN_PARAGRAPH.CENTER, sb: float = 6.0, sa: float = 6.0) -> None:
        p = doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.space_before = Pt(sb)
        p.paragraph_format.space_after = Pt(sa)
        p.paragraph_format.line_spacing = 1.25
        r = p.add_run(text)
        r.bold = bold
        r.font.name = "Times New Roman"
        r.font.size = Pt(size_pt)
        r.font.color.rgb = DARK_TEXT

    _cover_line("TRƯỜNG ĐẠI HỌC GIAO THÔNG VẬN TẢI", 16.0, bold=True, sb=6, sa=6)
    _cover_line("KHOA ĐÀO TẠO QUỐC TẾ", 16.0, bold=True, sb=6, sa=6)

    for _ in range(2):
        sp = doc.add_paragraph()
        sp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        sp.paragraph_format.space_after = Pt(6)

    # Official UTC Logo extracted from template
    utc_logo = CHARTS_DIR / "utc_logo.png"
    if utc_logo.exists():
        p_logo = doc.add_paragraph()
        p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_logo.paragraph_format.space_before = Pt(6)
        p_logo.paragraph_format.space_after = Pt(6)
        p_logo.add_run().add_picture(str(utc_logo), width=Inches(2.33))

    sp_after_logo = doc.add_paragraph()
    sp_after_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sp_after_logo.paragraph_format.space_after = Pt(6)

    _cover_line("BÁO CÁO BÀI TẬP LỚN", 13.0, bold=True, sb=6, sa=6)
    _cover_line("HỌC PHẦN: CHUYÊN ĐỀ CÔNG NGHỆ THÔNG TIN", 13.0, bold=True, sb=6, sa=6)
    _cover_line("NĂM HỌC: 2026-2027", 13.0, bold=True, sb=6, sa=6)
    _cover_line("ĐỀ TÀI:", 13.0, bold=True, sb=6, sa=6)
    _cover_line(
        "XÂY DỰNG HỆ THỐNG HỎI ĐÁP ĐA PHƯƠNG THỨC CÓ DẪN CHỨNG VỀ DU LỊCH, DI SẢN VÀ VĂN HÓA VIỆT NAM",
        16.5,
        bold=True,
        sb=0,
        sa=26,
    )

    sp_mid = doc.add_paragraph()
    sp_mid.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sp_mid.paragraph_format.space_after = Pt(6)

    # Exact 4-line metadata block matching template REPORT.docx
    meta_cover_rows = [
        ("Giảng viên hướng dẫn: ", "TS. Bùi Ngọc Dũng", True),
        ("Lớp: ", "[Điền lớp của bạn]", False),
        ("Sinh viên thực hiện: ", "[Điền họ tên sinh viên]", False),
        ("Mã sinh viên: ", "[Điền mã sinh viên]", False),
    ]
    for label, val, val_bold in meta_cover_rows:
        pm = doc.add_paragraph()
        pm.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pm.paragraph_format.space_before = Pt(6)
        pm.paragraph_format.space_after = Pt(6)
        pm.paragraph_format.line_spacing = 1.25
        rl = pm.add_run(label)
        rl.bold = True
        rl.font.name = "Times New Roman"
        rl.font.size = Pt(13.0)
        rl.font.color.rgb = DARK_TEXT
        rv = pm.add_run(val)
        rv.bold = val_bold
        rv.font.name = "Times New Roman"
        rv.font.size = Pt(13.0)
        rv.font.color.rgb = DARK_TEXT

    sp_bot = doc.add_paragraph()
    sp_bot.paragraph_format.space_before = Pt(6)
    sp_bot.paragraph_format.space_after = Pt(6)

    _cover_line("Hà Nội, tháng 11 năm 2026", 12.0, bold=True, sb=42, sa=0)

    # Section 1: Main Report Body (NO page border, with standard header & page-number footer)
    sec_body = doc.add_section(WD_SECTION.NEW_PAGE)
    sec_body.page_width = Cm(21.0)
    sec_body.page_height = Cm(29.7)
    sec_body.top_margin = Cm(1.85)
    sec_body.bottom_margin = Cm(1.85)
    sec_body.left_margin = Cm(2.3)
    sec_body.right_margin = Cm(1.85)
    sec_body.different_first_page_header_footer = False
    sec_body.header.is_linked_to_previous = False
    sec_body.footer.is_linked_to_previous = False
    for child in list(sec_body._sectPr):
        if child.tag.endswith("pgBorders"):
            sec_body._sectPr.remove(child)
    _add_page_number_footer(sec_body)

    # ===================== MỤC LỤC, DANH MỤC BẢNG & HÌNH (CLICKABLE WORD FIELDS) =====================
    _add_front_title(doc, "MỤC LỤC", is_major=True)
    _add_toc_field(
        doc,
        r'TOC \o "1-3" \h \z \u',
        placeholder="Mục lục tự động (giữ Ctrl + Click vào từng mục để chuyển nhanh đến trang tương ứng).",
    )

    _add_front_title(doc, "DANH MỤC BẢNG", is_major=False)
    _add_toc_field(
        doc,
        r'TOC \h \z \t "TableCaption,1"',
        placeholder="Danh mục bảng tự động (giữ Ctrl + Click vào tên bảng để chuyển nhanh).",
    )

    _add_front_title(doc, "DANH MỤC HÌNH ẢNH", is_major=False)
    _add_toc_field(
        doc,
        r'TOC \h \z \t "FigureCaption,1"',
        placeholder="Danh mục hình ảnh tự động (giữ Ctrl + Click vào tên hình để chuyển nhanh).",
    )

    doc.add_page_break()

    # ===================== TỪ VIẾT TẮT, THUẬT NGỮ, LỜI CẢM ƠN & LỜI MỞ ĐẦU =====================
    _add_h1(doc, "DANH MỤC TỪ VIẾT TẮT VÀ THUẬT NGỮ")
    _add_styled_table(
        doc,
        ["Từ viết tắt", "Tên đầy đủ", "Giải thích"],
        [
            ["AI / LLM", "Artificial Intelligence / Large Language Model", "Trí tuệ nhân tạo / Mô hình ngôn ngữ lớn chạy cục bộ"],
            ["BLIP / ITM", "Bootstrapping Language-Image Pre-training / Image-Text Matching", "Họ mô hình thị giác–ngôn ngữ cho Caption, VQA và đối khớp ảnh–chữ"],
            ["CLIP", "Contrastive Language-Image Pre-training", "Mô hình học tương phản ánh xạ ảnh và văn bản vào không gian 512-d"],
            ["CJK", "Chinese, Japanese, Korean", "Khối ký tự chữ Hán/Nhật/Hàn cần chặn khi sinh văn bản tiếng Việt"],
            ["FAISS", "Facebook AI Similarity Search", "Thư viện lập chỉ mục và tìm kiếm vector tương đồng hiệu năng cao"],
            ["IDF", "Inverse Document Frequency", "Trọng số nghịch đảo tần suất tài liệu ưu tiên từ khóa hiếm đặc trưng"],
            ["NF4", "4-bit NormalFloat", "Định dạng lượng tử hóa 4-bit tối ưu cho trọng số mạng nơ-ron (bitsandbytes)"],
            ["NLI", "Natural Language Inference", "Suy luận ngôn ngữ tự nhiên phát hiện mâu thuẫn giữa các bằng chứng"],
            ["OCR", "Optical Character Recognition", "Nhận dạng ký tự quang học trích xuất chữ trên ảnh (RapidOCR)"],
            ["RAG", "Retrieval-Augmented Generation", "Kiến trúc sinh câu trả lời tăng cường bằng truy xuất tri thức ngoài"],
            ["VQA / VRAM", "Visual Question Answering / Video RAM", "Hỏi đáp trên nội dung ảnh / Bộ nhớ đồ họa GPU (RTX 3060 6.14 GB)"],
        ],
        font_size=8.6,
        caption="Bảng A.1. Danh mục các từ viết tắt sử dụng trong báo cáo",
    )

    _add_styled_table(
        doc,
        ["Thuật ngữ", "Định nghĩa trong phạm vi đồ án"],
        [
            ["Abstention", "Cơ chế chủ động từ chối trả lời (ABSTAINED) khi bằng chứng thiếu độ tin cậy, lệch chủ thể hoặc mâu thuẫn NLI."],
            ["Dual FAISS", "Kiến trúc duy trì song song 2 chỉ mục FAISS: Visual CLIP (512-d) và Multilingual MiniLM (384-d) trên cùng 3,953 ảnh."],
            ["Evidence Card", "Đoạn văn bản tóm tắt cấu trúc ghép từ Mô tả + Caption + VQA + OCR của mỗi ảnh để nạp cho Text Cross-Encoder."],
            ["Groundedness", "Thước đo tỷ lệ nội dung câu trả lời bám sát từ vựng của bằng chứng truy xuất (Abstain = 1.0 vì không sinh bịa)."],
            ["Lazy Loading", "Kỹ thuật chỉ nạp mô hình vào RAM/VRAM đúng lần đầu tiên cần sử dụng, quản lý tập trung qua Model Registry."],
            ["SuppressCJKLogitsProcessor", "Bộ lọc ở tầng decode gán xác suất -∞ cho các token ngoại lai (CJK, Cyrillic...) giúp 0% rò rỉ chữ nước ngoài."],
            ["Two-Tier Cache", "Kiến trúc đệm 2 tầng gồm Tier-1 Disk Cache (Caption/OCR) và Tier-2 LRU Query Cache (trả kết quả < 1 ms)."],
        ],
        font_size=8.6,
        caption="Bảng A.2. Danh mục các thuật ngữ kỹ thuật cốt lõi trong đồ án",
    )

    _add_h1(doc, "LỜI CẢM ƠN & LỜI MỞ ĐẦU")
    _add_p(
        doc,
        "Trong suốt quá trình nghiên cứu, thiết kế và hoàn thiện đề tài \"Xây dựng Hệ thống Hỏi đáp Đa phương thức có Dẫn chứng cho Dữ liệu Du lịch, Di sản và Văn hóa Việt Nam\", "
        "em xin gửi lời cảm ơn chân thành tới TS. Bùi Ngọc Dũng — Giảng viên hướng dẫn học phần Chuyên đề Công nghệ thông tin — đã tận tình truyền đạt kiến thức chuyên môn, "
        "định hướng phương pháp đánh giá thực nghiệm chặt chẽ (Baseline, Ablation Study, Memory Profiling và Error Analysis) và đưa ra nhiều góp ý quý báu giúp hoàn thiện sản phẩm."
    )
    _add_p(
        doc,
        "Bối cảnh thực tiễn cho thấy các mô hình ngôn ngữ lớn cục bộ (No-RAG) thường xuyên mắc lỗi ảo giác nghiêm trọng khi trả lời các câu hỏi về di sản, địa danh và phong tục "
        "Việt Nam (ví dụ khẳng định Lễ hội Đền Hùng tổ chức tại tỉnh Thái Nguyên thay vì Phú Thọ), trong khi các hệ thống tìm kiếm ảnh kết hợp VQA thuần túy (Retrieval-only) "
        "lại trả về đáp án tiếng Anh ngắn ngủn, thiên lệch phương Tây (như nhận nhầm Lễ hội Đền Hùng thành 'chinese new year'). Xuất phát từ đó, đồ án tập trung vào 4 mục tiêu chính:"
    )
    _add_bullet(doc, "Mục tiêu 1 (Kho tri thức & Chỉ mục Offline): ",
                f"Chuẩn hóa {len(meta_records):,} ảnh thuộc {len(cat_counts)} chủ đề văn hóa Việt Nam từ Dangindev/viet-cultural-vqa, xây dựng Dual FAISS Index (CLIP 512-d + Multilingual 384-d) và bảng trọng số từ hiếm IDF.")
    _add_bullet(doc, "Mục tiêu 2 (Pipeline Đa phương thức Có Dẫn chứng): ",
                "Thiết kế pipeline 4 tầng gồm Hybrid Retrieval + BLIP-ITM Reranking, Batched BLIP Caption/VQA + Parallel RapidOCR + Text Cross-Encoder + NLI Contradiction Check, "
                "cổng Abstention 2 lớp và sinh câu trả lời thuần tiếng Việt bằng Qwen/Qwen2.5-3B-Instruct (4-bit NF4) có chặn ký tự ngoại lai và hậu kiểm mã trích dẫn [IMG-XX].")
    _add_bullet(doc, "Mục tiêu 3 (Kỹ thuật Hệ thống & Thực nghiệm Chặt chẽ): ",
                "Xây dựng Model Registry tập trung hỗ trợ Lazy Loading, Cache 2 tầng (Disk OCR/Caption + Query LRU < 1 ms), tối ưu Peak VRAM ≤ 4.2 GB trên RTX 3060 6GB; "
                "đánh giá định lượng 3 Baseline trên 105 câu hỏi, 6 cấu hình Ablation Study, đo Latency/VRAM/RAM và phân tích lỗi tự động.")
    _add_bullet(doc, "Mục tiêu 4 (Giao diện & Kiểm thử): ",
                "Xây dựng giao diện web Gradio phong cách Light Mode \"Giấy Dó & Son Trầm\" minh bạch trích dẫn, độ trễ, Model Registry và hoàn thiện bộ kiểm thử tự động unittest.")

    doc.add_page_break()

    # ===================== CHƯƠNG 1. TỔNG QUAN ĐỀ TÀI =====================
    _add_h1(doc, "CHƯƠNG 1. TỔNG QUAN ĐỀ TÀI")

    _add_h2(doc, "1.1. Đặt vấn đề và Động lực Xây dựng Bài toán Văn hóa – Du lịch Việt Nam")
    _add_p(
        doc,
        "Hỏi đáp đa phương thức có dẫn chứng (Grounded Multimodal RAG) yêu cầu hệ thống đồng thời giải quyết ba bài toán khó: "
        "(1) Truy xuất chính xác hình ảnh liên quan nhất từ kho hàng nghìn ảnh dựa trên câu hỏi tự nhiên tiếng Việt; "
        "(2) Trích xuất và kiểm chứng bằng chứng trực quan (mô tả, VQA, OCR, mâu thuẫn ngữ nghĩa NLI); và "
        "(3) Tổng hợp câu trả lời tiếng Việt trung thực, có trích dẫn mã ảnh [IMG-XX] tương ứng đồng thời chủ động từ chối (ABSTAINED) "
        "khi kho ảnh không chứa thông tin cần thiết."
    )
    _add_p(
        doc,
        "Miền dữ liệu Du lịch, Di sản và Văn hóa Việt Nam là một bài toán kiểm thử giàu thách thức thực tiễn: chứa nhiều danh từ riêng và khái niệm "
        "đặc thù không phổ biến trong tập huấn luyện phương Tây (như Khăn piêu, Áo tứ thân, Đàn bầu, Kiệu hoa, Lễ hội Đền Hùng, Trò chơi thả diều, Bịt mắt bắt dê), "
        "nhiều từ khóa bị trộn dấu hoặc viết thiếu dấu trong dữ liệu thô, cùng yêu cầu chạy hoàn toàn cục bộ (100% open-source, không phụ thuộc API trả phí) "
        "trên GPU phổ thông 6 GB VRAM (NVIDIA GeForce RTX 3060 Laptop)."
    )

    _add_h2(doc, "1.2. Đặc điểm Kỹ thuật Cốt lõi của Hệ thống")
    _add_bullet(doc, "Truy xuất lai Dual FAISS + Trọng số IDF không dấu: ",
                "Kết hợp tìm kiếm pixel ảnh (CLIP 512-d), tìm kiếm ngữ nghĩa tiếng Việt (Multilingual MiniLM 384-d) và khớp từ khóa hiếm theo trọng số IDF + chuẩn hóa bỏ dấu, "
                "giải quyết triệt để lỗi từ chung ('trò chơi', 'Việt Nam') áp đảo từ riêng ('thả diều', 'khăn piêu').")
    _add_bullet(doc, "Sinh văn bản thuần tiếng Việt 4-bit không cần dịch 2 chiều: ",
                "Chuyển từ FLAN-T5-large (thiếu dấu tiếng Việt, phải dịch 2 chiều) sang Qwen/Qwen2.5-3B-Instruct lượng tử hóa 4-bit NF4, đọc thẳng Top-4 ảnh tiếng Việt, "
                "kèm _SuppressCJKLogitsProcessor chặn 100% chữ Hán/Nga và verify_and_repair_citations() kiểm chứng mã ảnh [IMG-XX] theo IDF.")
    _add_bullet(doc, "Kiến trúc kỹ thuật chuẩn sản phẩm (Production-Ready): ",
                "Quản lý vòng đời 8 mô hình qua ModelRegistry với Lazy Loading an toàn đa luồng, phân bổ dị thể 5 model GPU + 3 model BERT nhẹ trên CPU "
                "(Peak VRAM chỉ 4.18 / 6.14 GB), và Cache 2 tầng (Disk OCR/Caption + Query LRU đạt 0.2 ms khi Cache Hit).")

    _add_h2(doc, "1.3. Yêu cầu Hệ thống")
    _add_h3(doc, "1.3.1. Yêu cầu Chức năng")
    _add_bullet(doc, "Hỏi đáp đa phương thức có dẫn chứng: ",
                "Nhận câu hỏi tiếng Việt/Anh, truy xuất Top-K ảnh bằng chứng, tổng hợp câu trả lời 2–3 câu kèm mã [IMG-01]..[IMG-0K] và cơ chế từ chối ABSTAINED.")
    _add_bullet(doc, "Đối sánh 3 chế độ vận hành: ",
                "Hỗ trợ chuyển đổi trực tiếp giữa Full Grounded RAG, Retrieval-only (chỉ truy xuất + BLIP-VQA) và No-RAG (chỉ LLM) ngay trên giao diện Gradio.")
    _add_bullet(doc, "Truy vết minh bạch (Traceability): ",
                "Hiển thị Gallery 4 ảnh dàn ngang có đánh dấu ★ ảnh trích dẫn, bấm vào từng ảnh để tách bạch Tab Thông tin Di sản & Tab Phân tích Kỹ thuật (Scores, Caption, VQA, OCR), "
                "Bảng Evidence tổng hợp, Inspector kiểm tra mâu thuẫn NLI + Bounded Context và Tab Model Registry / Cache Telemetry.")

    _add_h3(doc, "1.3.2. Yêu cầu Phi chức năng")
    _add_bullet(doc, "Hiệu năng & Tài nguyên: ",
                "Độ trễ trung bình dưới 10 giây/câu trên RTX 3060 6GB (thực tế đạt 4.99s, P95 = 9.41s; Cache Hit 0.2 ms), Peak VRAM luôn dưới 5.0 GB (thực tế 4.18 GB).")
    _add_bullet(doc, "Độ tin cậy & Khả năng tái tạo: ",
                "Chống ảo giác trên câu hỏi ngoài miền và gây nhiễu (Abstention Accuracy ≥ 90%), có bộ kiểm thử tự động unittest và script đánh giá tái lập đầy đủ.")

    _add_h2(doc, "1.4. Tổng quan Công nghệ và Mô hình Sử dụng")
    _add_p(
        doc,
        "Hệ thống tích hợp 8 mô hình mã nguồn mở trên nền PyTorch 2.6.0+cu124, Hugging Face Transformers, bitsandbytes 0.50.2, FAISS (IndexFlatIP), RapidOCR (ONNX Runtime) "
        "và Gradio Blocks: (1) openai/clip-vit-base-patch32 cho vector ảnh 512-d; (2) sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 cho vector tiếng Việt 384-d; "
        "(3) Salesforce/blip-itm-base-coco cho tái xếp hạng ảnh–chữ; (4) Salesforce/blip-image-captioning-base & (5) Salesforce/blip-vqa-base cho bằng chứng thị giác; "
        "(6) cross-encoder/ms-marco-MiniLM-L-6-v2 cho tái xếp hạng văn bản; (7) cross-encoder/nli-MiniLM2-L6-H768 cho kiểm tra mâu thuẫn NLI; "
        "và (8) Qwen/Qwen2.5-3B-Instruct (4-bit NF4) làm mô hình sinh câu trả lời tiếng Việt có dẫn chứng."
    )

    doc.add_page_break()

    # ===================== CHƯƠNG 2. PHÂN TÍCH VÀ THIẾT KẾ HỆ THỐNG =====================
    _add_h1(doc, "CHƯƠNG 2. PHÂN TÍCH VÀ THIẾT KẾ HỆ THỐNG")

    _add_h2(doc, "2.1. Kiến trúc Tổng thể Hai Pipeline")
    _add_p(
        doc,
        "Hệ thống tách bạch rõ hai luồng xử lý: Pipeline 1 (Offline Indexing) chạy một lần duy nhất để chuẩn hóa 3,953 ảnh, dựng Dual FAISS Index và bảng IDF; "
        "Pipeline 2 (Online Grounded Multimodal RAG) phục vụ truy vấn thời gian thực qua Cache 2 tầng và 4 tầng xử lý tuần tự từ lọc thô đến sinh câu trả lời có dẫn chứng."
    )
    _add_figure(
        doc,
        fig_arch,
        "Hình 2.1. Sơ đồ kiến trúc tổng thể hai pipeline của hệ thống hỏi đáp đa phương thức có dẫn chứng",
        width_inches=5.8,
    )

    _add_h2(doc, "2.2. Thiết kế Kho Tri thức 3,953 Ảnh Văn hóa Việt Nam (12 Chủ đề)")
    _add_p(
        doc,
        f"Kho tri thức được chuẩn hóa từ tập dữ liệu Dangindev/viet-cultural-vqa (Hugging Face), sau bước lọc ảnh hỏng còn chính xác {len(meta_records):,} ảnh hợp lệ "
        f"trải đều trên {len(cat_counts)} lĩnh vực văn hóa, di sản và du lịch Việt Nam. Mỗi ảnh đi kèm 3 lớp tư liệu gốc: Mô tả thị giác chi tiết (description), "
        "Ngữ cảnh văn hóa – lịch sử (cultural_context) và 4 cặp hỏi–đáp tham chiếu (qa_pairs), kết hợp thêm cơ sở tri thức văn hóa có cấu trúc (vietnamese_cultural_knowledge.json)."
    )
    cat_rows = [
        [str(i + 1), cat, str(cnt), f"{cnt / max(len(meta_records), 1) * 100:.1f}%"]
        for i, (cat, cnt) in enumerate(cat_counts.most_common())
    ]
    _add_styled_table(
        doc,
        ["STT", "Chủ đề Văn hóa / Du lịch Việt Nam", "Số ảnh hợp lệ", "Tỷ trọng (%)"],
        cat_rows,
        font_size=8.8,
        caption="Bảng 2.1. Phân bổ kho tri thức Viet-Cultural-VQA gồm 3,953 ảnh trên 12 chủ đề văn hóa Việt Nam",
    )
    _add_figure(
        doc,
        fig_12cat,
        "Hình 2.2. Minh họa 12 chủ đề Du lịch, Di sản & Văn hóa Việt Nam từ kho ảnh thực tế",
        width_inches=5.75,
    )

    _add_h2(doc, "2.3. Thiết kế Chỉ mục Offline Dual FAISS, Trọng số IDF & Cache 2 Tầng")
    _add_p(
        doc,
        "Script src/build_viet_cultural_index.py trích xuất song song hai không gian vector chuẩn hóa L2 (đánh chỉ mục IndexFlatIP khớp 1–1 theo thứ tự 0..3,952). "
        "Kết hợp với đó là bảng trọng số IDF tính trên toàn kho N = 3,953 ảnh khi khởi động retriever.py và hệ thống Cache 2 tầng trong src/cache_manager.py "
        "(Tier-1 Persistent Disk Cache lưu bất đồng bộ BLIP Caption & RapidOCR tại artifacts/evidence_cache.json; Tier-2 Thread-Safe LRU Query Cache dung lượng 256 mục):"
    )
    _add_styled_table(
        doc,
        ["Tệp lưu trữ", "Vai trò & Thông số kỹ thuật", "Dung lượng thực tế"],
        [
            ["artifacts/faiss.index", "Chỉ mục FAISS IndexFlatIP ảnh CLIP ViT-B/32 (3,953 × 512, float32)", _file_mb(ARTIFACTS_DIR / "faiss.index")],
            ["artifacts/faiss_text.index", "Chỉ mục FAISS IndexFlatIP đa ngữ MiniLM-L12 (3,953 × 384, float32)", _file_mb(ARTIFACTS_DIR / "faiss_text.index")],
            ["data/metadata.json", "Hồ sơ siêu dữ liệu 3,953 ảnh (Nguồn, Mô tả, Ngữ cảnh, 4 qa_pairs)", _file_mb(METADATA_PATH)],
            ["artifacts/evidence_cache.json", "Tier-1 Disk Cache lưu bất đồng bộ BLIP Caption & RapidOCR", _file_mb(ARTIFACTS_DIR / "evidence_cache.json")],
            ["data/rag_eval_questions.json", "Bộ 105 câu hỏi đánh giá chuẩn (60 Có đáp án, 25 Không đáp án, 20 Nhiễu)", _file_mb(PROJECT_ROOT / "data" / "rag_eval_questions.json")],
        ],
        font_size=8.8,
        caption="Bảng 2.2. Thống kê dung lượng lưu trữ chỉ mục Offline Dual FAISS và Cache thực tế",
    )

    _add_h2(doc, "2.4. Thiết kế Pipeline Online, Hậu kiểm Trích dẫn và Cơ chế Từ chối 2 Lớp")
    _add_h3(doc, "2.4.1. Hybrid Retrieval 3 Kênh (Dual FAISS + IDF Không dấu) & BLIP-ITM Reranking")
    _add_p(
        doc,
        "Ở Stage 1 (src/retriever.py), mỗi câu hỏi đi qua 3 nhánh song song: (1) CLIP Visual FAISS (dùng bản dịch tiếng Anh 'a photo of ...' qua phiên HTTP keep-alive Google gtx); "
        "(2) Multilingual Text FAISS (dùng tiếng Việt gốc); và (3) Khớp từ vựng trọng số IDF kết hợp chuẩn hóa bỏ dấu (_strip_accents, _clean_keyword_core, thưởng +2.0 khi khớp từ khóa "
        "văn hóa như 'ao ba ba' <-> 'áo bà ba'). Công thức trọng số từ hiếm IDF(t) = ln((N + 1) / (df(t) + 1)) + 1 giúp từ đặc trưng ('thả diều' có IDF ≈ 6.0) thắng áp đảo từ chung "
        "('Việt Nam' có IDF ≈ 1.01). Hợp nhất tối đa 18 ứng viên đưa qua BLIP-ITM trên GPU, chuẩn hóa Min-Max và tính điểm Stage 1:"
    )
    _add_p(doc, "visual_score = 0.35 × (0.30 · CLIP_norm + 0.70 · BLIP_norm) + 0.25 · CulturalSim_norm + 0.40 · IDF_Lex_norm", italic=True)

    _add_h3(doc, "2.4.2. Trích xuất Bằng chứng Song song, Evidence Card, Cross-Encoder & Kiểm tra Mâu thuẫn NLI")
    _add_p(
        doc,
        "Ở Stage 2 (src/evidence.py), hệ thống chạy chồng lắp GPU (Batched BLIP Captioning + Batched BLIP-VQA) với CPU (4 luồng Parallel RapidOCR), ưu tiên đọc từ Tier-1 Disk Cache "
        "(0 ms nếu ảnh đã gặp). Mỗi ảnh được đóng gói thành một evidence_card để Text Cross-Encoder (ms-marco-MiniLM-L-6-v2, chạy CPU ~15 ms) chấm điểm sigmoid [0, 1], "
        "từ đó tính điểm xếp hạng cuối cùng Combined = 0.75 × visual_score + 0.25 × TextRerank và gắn nhãn [IMG-01]..[IMG-04]. "
        "Tiếp theo, NLI Contradiction Checker (nli-MiniLM2-L6-H768, chạy CPU ~25 ms) so cặp đáp án VQA/OCR ngắn giữa Top-3 ảnh để bắt xung đột Yes/No hoặc xác suất mâu thuẫn ≥ 0.85."
    )

    _add_h3(doc, "2.4.3. Sinh Câu trả lời Thuần Tiếng Việt, Chặn Ký tự Ngoại lai & Hậu kiểm Trích dẫn")
    _add_p(
        doc,
        "Ở Stage 4 (src/rag_pipeline.py), hàm build_bounded_context() đóng gói Top-4 ảnh trong giới hạn 2,200 ký tự (chọn động 1 cặp QA khớp câu hỏi nhất bằng _select_best_qa thay vì nhồi cả 4). "
        "Mô hình Qwen/Qwen2.5-3B-Instruct (4-bit NF4, tính toán bf16) đọc trực tiếp ngữ cảnh tiếng Việt (bỏ hẳn 2 vòng dịch máy), tích hợp _SuppressCJKLogitsProcessor "
        "(gán logits = -∞ cho các khối Unicode CJK, Cyrillic, Ả Rập, Thái, Hàn ở tầng decode -> 0% rò rỉ chữ Trung/Nga). "
        "Sau khi LLM sinh câu trả lời, hàm verify_and_repair_citations() đối chiếu độ khớp từ vựng trọng số IDF giữa nội dung câu trả lời với cả 4 ảnh để tự động phát hiện và sửa lỗi gán nhầm mã ảnh (ví dụ sửa lỗi gán nhầm [IMG-04] về đúng [IMG-01] trong câu hỏi về Kiệu Hoa)."
    )

    _add_h3(doc, "2.4.4. Cơ chế Từ chối Trả lời 2 Lớp (Abstention Gate)")
    _add_bullet(doc, "Lớp 1 — Cổng định lượng ở Stage 3 (trước LLM, 0 ms sinh): ",
                "Chặn sớm nếu Cultural-Sim < 0.42 (khi không khớp từ khóa), hoặc thiếu đồng thuận chéo (weak_cross_signal: Cultural-Sim < 0.55 đồng thời BLIP-ITM < 0.25 và Text Rerank < 0.15), hoặc có mâu thuẫn NLI nghiêm trọng.")
    _add_bullet(doc, "Lớp 2 — Cổng ngữ nghĩa ở Stage 4 (trong LLM): ",
                "System Prompt bắt buộc Qwen2.5-3B xuất INSUFFICIENT_EVIDENCE nếu bằng chứng nói về chủ thể khác (như game Delta Force, Liên Minh Huyền Thoại, lễ hội Halloween) hoặc thiếu dữ kiện cụ thể được hỏi (như giá phở Thìn năm 2025).")

    doc.add_page_break()

    # ===================== CHƯƠNG 3. XÂY DỰNG ỨNG DỤNG VÀ KẾT QUẢ THỰC NGHIỆM =====================
    _add_h1(doc, "CHƯƠNG 3. XÂY DỰNG ỨNG DỤNG VÀ KẾT QUẢ THỰC NGHIỆM")

    _add_h2(doc, "3.1. Cấu hình 8 Mô hình, Model Registry, Lazy Loading & Quy trình Tái tạo")
    _add_p(
        doc,
        "Toàn bộ 8 mô hình AI được quản lý tập trung qua singleton MODEL_REGISTRY (src/model_registry.py) với cơ chế Lazy Loading an toàn đa luồng (double-checked locking). "
        "Chiến lược phân bổ dị thể (5 mô hình trên CUDA + 3 mô hình BERT siêu nhẹ trên CPU) giúp giảm Peak VRAM từ 4.81 GB xuống chỉ còn 4.18 / 6.14 GB trên RTX 3060 Laptop, "
        "triệt tiêu hoàn toàn hiện tượng trượt RAM hệ thống (PCIe paging) từng làm độ trễ tăng vọt lên 40–60 giây."
    )
    reg_models = reg_data.get("models") or []
    if reg_models:
        m_rows = [
            [
                str(m.get("Key", "")),
                str(m.get("Model ID", "")),
                str(m.get("Vai trò", "")),
                f"{m.get('Thiết bị', '')} ({m.get('Độ chính xác', '')})",
                f"{m.get('Load (ms)', 0):.0f} ms",
            ]
            for m in reg_models
        ]
        _add_styled_table(
            doc,
            ["Khóa Registry", "Model ID (Hugging Face)", "Vai trò trong Pipeline", "Thiết bị & Độ chính xác", "Load Time"],
            m_rows,
            font_size=8.4,
            caption="Bảng 3.1. Cấu hình 8 mô hình AI, phân bổ thiết bị GPU/CPU và thời gian nạp (Model Registry)",
        )

    _add_code_block(
        doc,
        "Quy trình tái tạo đầy đủ (Windows PowerShell + NVIDIA GPU):\n"
        "  1. Dựng Dual FAISS Index (3,953 ảnh):  python -m src.build_viet_cultural_index\n"
        "  2. Tạo bộ 105 câu hỏi đánh giá:        python -m src.build_eval_dataset\n"
        "  3. Chạy bộ Unit Tests (< 0.02s):       python -m unittest discover -s tests -v\n"
        "  4. Chạy Benchmark 3 Baseline+Ablation: python -m src.evaluate --ablation-questions 36\n"
        "  5. Khởi chạy Giao diện Web Gradio:     python -m src.app --port 7861"
    )

    _add_h2(doc, "3.2. Bộ Câu hỏi Đánh giá 105 Câu (Có đáp án, Không có đáp án & Gây nhiễu)")
    _add_p(
        doc,
        "Bộ câu hỏi chuẩn data/rag_eval_questions.json (xuất bản dễ đọc tại reports/bo_cau_hoi_danh_gia_105_cau.md và .csv) gồm 105 câu hỏi tiếng Việt "
        "chia làm 3 nhóm phân tầng, đo đồng thời 9 chỉ số: Recall@K, Answer Correctness, Citation Accuracy, Groundedness, Abstention Accuracy, Avg Latency, P95 Latency, Peak VRAM và RAM RSS."
    )
    _add_styled_table(
        doc,
        ["Nhóm câu hỏi", "Số lượng", "Tỷ trọng", "Kỳ vọng trạng thái & Mục tiêu kiểm thử"],
        [
            ["Có đáp án (answerable)", "60", "57.1%", "GROUNDED — Phủ 12 chủ đề văn hóa, gắn sẵn ground-truth relevant_image_ids và từ khóa chấm đúng."],
            ["Không có đáp án (unanswerable)", "25", "23.8%", "ABSTAINED — Câu hỏi ngoài miền (Bitcoin 2030, khủng long, lọ vắc-xin...) kiểm tra lọc OOD."],
            ["Gây nhiễu (distractor)", "20", "19.1%", "ABSTAINED — Lồng địa danh Việt Nam với sự kiện giả tưởng (đĩa bay hạ cánh Chùa Một Cột 2029...)."],
            ["Tổng cộng", "105", "100.0%", "Đánh giá toàn diện cả năng lực truy xuất, dẫn chứng, tổng hợp lẫn chống ảo giác."],
        ],
        font_size=8.8,
        caption="Bảng 3.2. Phân bổ bộ 105 câu hỏi đánh giá (60 Có đáp án, 25 Không có đáp án, 20 Gây nhiễu)",
    )

    _add_h2(doc, "3.3. Kết quả Thực nghiệm Định lượng (Baseline, Ablation, Latency & Memory)")
    comp_rows = [
        [
            str(r["System"]),
            f"{r['Recall@K']*100:.2f}%",
            f"{r['Answer_Correctness']*100:.2f}%",
            f"{r['Citation_Accuracy']*100:.2f}%",
            f"{r['Groundedness']*100:.2f}%",
            f"{r['Abstention_Accuracy']*100:.2f}%",
            f"{r['Avg_Latency_ms']:.0f} / {r['P95_Latency_ms']:.0f}",
            f"{r['Peak_VRAM_GB']:.2f} / {r['RAM_RSS_GB']:.2f}",
        ]
        for _, r in comp_df.iterrows()
    ]
    _add_styled_table(
        doc,
        ["Cấu hình Baseline", "Recall@K", "Correct.", "Cite Acc", "Ground.", "Abst. Acc", "Avg/P95 (ms)", "VRAM/RAM (GB)"],
        comp_rows,
        font_size=8.1,
        caption="Bảng 3.3. Bảng so sánh chính giữa No-RAG, Retrieval-only và Full Grounded RAG trên 105 câu hỏi",
    )
    _add_figure(doc, fig_base, "Hình 3.1. Biểu đồ so sánh 5 chỉ số chất lượng của 3 chế độ Baseline trên 105 câu hỏi", width_inches=5.7)

    if not ab_df.empty:
        ab_rows = [
            [
                str(r["System"]),
                f"{r['Recall@K']*100:.1f}%",
                f"{r['Answer_Correctness']*100:.1f}%",
                f"{r['Citation_Accuracy']*100:.1f}%",
                f"{r['Groundedness']*100:.1f}%",
                f"{r['Abstention_Accuracy']*100:.1f}%",
                f"{r['Avg_Latency_ms']:.1f} ms",
                f"{r['Peak_VRAM_GB']:.2f} GB",
            ]
            for _, r in ab_df.iterrows()
        ]
        _add_styled_table(
            doc,
            ["Cấu hình Ablation (36 câu)", "Recall@K", "Correct.", "Cite Acc", "Ground.", "Abst. Acc", "Avg Latency", "Peak VRAM"],
            ab_rows,
            font_size=8.2,
            caption="Bảng 3.4. Bảng nghiên cứu cắt bỏ (Ablation Study — 6 cấu hình trên 36 câu phân tầng)",
        )
        _add_figure(doc, fig_abl, "Hình 3.2. Biểu đồ Nghiên cứu Cắt bỏ (Ablation Study) & Hiệu quả Query Cache (0.2 ms)", width_inches=5.8)

    _add_figure(doc, fig_lat, "Hình 3.3. Biểu đồ phân tích Độ trễ (Avg & P95) và Bộ nhớ (Peak VRAM & RAM RSS) trên RTX 3060", width_inches=5.7)

    _add_h3(doc, "3.3.1. Nhận xét Chuyên sâu từ Kết quả Thực nghiệm")
    _add_bullet(doc, "1. Đối sánh 3 Baseline (Bảng 3.3): ",
                f"No-RAG đạt Citation = 0%, Groundedness = 0% và Abstention chỉ 57.14% (trả lời bừa toàn bộ 45 câu ngoài miền/gây nhiễu, P95 latency tới 18.68s). "
                f"Retrieval-only nhanh nhất ({ret_row['Avg_Latency_ms']:.0f} ms nhờ Disk Caption Cache) nhưng Answer Correctness chỉ 41.67% do BLIP-VQA tiếng Anh ngắn ngủn. "
                f"Full Grounded RAG cân bằng vượt trội nhất: Recall@K {full_row['Recall@K']*100:.1f}%, Correctness {full_row['Answer_Correctness']*100:.1f}%, "
                f"Citation {full_row['Citation_Accuracy']*100:.1f}%, Groundedness {full_row['Groundedness']*100:.2f}%, Abstention {full_row['Abstention_Accuracy']*100:.2f}% "
                f"với Avg Latency {full_row['Avg_Latency_ms']:.0f} ms và P95 = {full_row['P95_Latency_ms']:.0f} ms (< 10s).")
    _add_bullet(doc, "2. Đóng góp định lượng từ Ablation Study (Bảng 3.4): ",
                "Tắt BLIP-ITM Reranker làm Recall@K sụt mạnh -33.3% (100% -> 66.7%) và Citation Accuracy sụt -33.3% (91.7% -> 58.3%), chứng minh vai trò sống còn của đối khớp thị giác tinh mịn. "
                "Tắt trọng số IDF làm Recall@K giảm -8.3% và Citation giảm -8.3%. Tắt Stage-3 Abstention & NLI làm độ trễ tăng +23.7% (4,173 -> 5,163 ms) do mất khả năng dừng sớm. "
                f"Cuối cùng, Tier-2 Warm Query Cache kéo độ trễ xuống chỉ còn {warm_cache_ms:.1f} ms (nhanh gấp > 20,000 lần) mà giữ nguyên 100% chất lượng.")

    _add_h2(doc, "3.4. Giao diện Hệ thống Gradio Thực tế (Light Mode Giấy Dó & Son Trầm)")
    _add_p(
        doc,
        "Giao diện web src/app.py chạy tại http://127.0.0.1:7861, được thiết kế lại theo phong cách Light Mode \"Giấy Dó & Son Trầm\" (ép Light Mode chống tràn Dark Mode từ trình duyệt), "
        "tích hợp biểu tượng Trống Đồng xoay khi đang truy xuất, Gallery 4 ảnh dàn ngang (preview=False), tách bạch Tab Thông tin Di sản và Tab Phân tích Kỹ thuật cùng Tab Model Registry & Cache:"
    )
    if UI_SHOT_GROUNDED_ANS.exists():
        _add_figure(doc, UI_SHOT_GROUNDED_ANS, "Hình 3.4a. Giao diện Gradio — Thẻ Câu trả lời GROUNDED có trích dẫn [IMG-01] (Lễ hội Đền Hùng)", width_inches=5.4)
    if UI_SHOT_RETRIEVAL.exists():
        _add_figure(doc, UI_SHOT_RETRIEVAL, "Hình 3.4b. Giao diện Gradio — So sánh chế độ Retrieval-only (chỉ BLIP-VQA/Caption, 0 ms LLM)", width_inches=5.5)
    if UI_SHOT_ABSTAINED.exists():
        _add_figure(doc, UI_SHOT_ABSTAINED, "Hình 3.5. Giao diện Gradio — Cơ chế Từ chối trả lời (ABSTAINED) bảo vệ chống ảo giác", width_inches=5.5)

    doc.add_page_break()

    # ===================== CHƯƠNG 4. KIỂM THỬ, PHÂN TÍCH TRUY VẤN & ĐÁNH GIÁ LỖI =====================
    _add_h1(doc, "CHƯƠNG 4. KIỂM THỬ, PHÂN TÍCH TRUY VẤN THỰC TẾ VÀ ĐÁNH GIÁ LỖI")

    _add_h2(doc, "4.1. Phân tích Truy vấn Thực tế (Thành công Tiêu biểu & Ca Lỗi)")
    _add_h3(doc, "4.1.1. Tám trường hợp Thành công Tiêu biểu (Chứng minh ưu thế của Full Grounded RAG)")
    _add_bullet(doc, "1. Lễ hội Đền Hùng được tổ chức ở đâu?: ",
                "No-RAG bịa sai địa danh ('tỉnh Thái Nguyên'); Retrieval-only trả lời 'chinese new year'; Full Grounded RAG trích đúng [IMG-01] và trả lời chuẩn xác 'tổ chức ở Phú Thọ'.")
    _add_bullet(doc, "2. Khăn piêu Đầu của người Việt: ",
                "No-RAG bịa chất liệu 'làm từ lông thú'; Full Grounded RAG tổng hợp đúng trang phục truyền thống dân tộc thiểu số vùng núi phía Bắc kèm [IMG-01].")
    _add_bullet(doc, "3. Trò chơi thả diều của trẻ em Việt Nam: ",
                "Nhờ trọng số IDF ưu tiên từ hiếm ('thả diều' > 'trò chơi Việt Nam') và truyền đủ Top-4 ảnh, Qwen2.5-3B tự bỏ ảnh nhiễu [IMG-01] và tổng hợp chuẩn xác từ [IMG-02] với 0 ký tự CJK.")
    _add_bullet(doc, "4. Kiệu Hoa là phương tiện để làm gì?: ",
                "Qwen2.5-3B từng gõ nhầm mã [IMG-04] (Cơm Âm Phủ Huế) dù lấy nội dung từ [IMG-01]; hàm verify_and_repair_citations() tự động phát hiện và sửa chính xác về [IMG-01].")
    _add_bullet(doc, "5. Các đặc trưng của kiến trúc nhà sàn Tây Bắc: ",
                "Truy xuất chính xác ảnh nhà sàn Tây Bắc (Combined = 0.960, Text Rerank = 1.000), tổng hợp mạch lạc thiết kế cột gỗ nâng cao và cầu thang dẫn lên [IMG-01].")
    _add_bullet(doc, "6. Trò chơi Delta Force / Liên Minh Huyền Thoại của người Việt Nam: ",
                "Chặn đứng hoàn toàn câu gài bẫy game hiện đại bọc trong cụm từ tiếng Việt, trả về ABSTAINED thay vì trả lời lạc đề về Cờ Tướng VTC hay Ô ăn quan.")
    _add_bullet(doc, "7. Món phở bò Hà Nội có giá chính xác bao nhiêu tiền tại quán Phở Thìn năm 2025?: ",
                "Dù ảnh phở đạt BLIP-ITM = 0.992, Cổng lớp 2 (Qwen2.5-3B) nhận diện dữ kiện giá tiền 2025 không có trong bằng chứng và chủ động trả ABSTAINED.")
    _add_bullet(doc, "8. Món sushi truyền thống của người Việt Nam: ",
                "Bộ NLI Contradiction Checker phát hiện mâu thuẫn 1.00 giữa các ảnh ẩm thực truy xuất được và dừng sớm ngay ở Stage 3 (ABSTAINED).")

    _add_h3(doc, "4.1.2. Phân tích Các Trường hợp Lỗi Thực tế từ error_analysis.json (9/105 câu)")
    if errors:
        err_rows = [
            [
                str(e.get("question_id", "")),
                str(e.get("question_type", "")),
                ", ".join(e.get("error_types", [])),
                str(e.get("question", ""))[:68],
                f"Top1={e.get('top1_keyword','')} (BLIP={e.get('top1_blip',0)}, Sim={e.get('top1_sim',0)}) | Cited={e.get('cited_ids',[])}",
            ]
            for e in errors[:9]
        ]
        _add_styled_table(
            doc,
            ["ID", "Loại", "Nhóm lỗi", "Nội dung câu hỏi", "Chẩn đoán truy xuất & trích dẫn"],
            err_rows,
            font_size=8.1,
            caption="Bảng 4.1. Phân tích chi tiết các ca lỗi thực tế trích từ error_analysis.json (Full Grounded RAG)",
        )

    _add_h2(doc, "4.2. Phân loại 4 Nhóm Lỗi Đặc thù & Nhật ký Khắc phục 8 Lỗi Kỹ thuật")
    _add_bullet(doc, "Nhóm lỗi 1 — Lệch mã trích dẫn trên ảnh đồng chủ đề (VIET-ANS-033 'sơn mài'): ",
                "Kho 3,953 ảnh có nhiều ảnh cùng chủ đề nằm ngoài danh sách ground-truth hẹp của 1 câu hỏi; LLM trích dẫn đúng ảnh sơn mài hợp lệ nhưng khác ID chuẩn.")
    _add_bullet(doc, "Nhóm lỗi 2 — Khác biệt cách diễn đạt/ngôn ngữ khi chấm từ khóa (VIET-ANS-050 'Tet celebration family'): ",
                "LLM trả lời tiếng Việt rất đúng ('gia đình Việt Nam sum họp ngày Tết Nguyên Đán làm bánh chưng') nhưng bộ chấm từ khóa tìm chuỗi tiếng Anh.")
    _add_bullet(doc, "Nhóm lỗi 3 — Biến thể chuỗi từ chối của LLM 3B (VIET-UNANS-008): ",
                "Ở một ca ngoài miền ('khủng long chiến đấu robot'), LLM 3B cố gắng từ chối nhưng gõ nhầm chính tả thành 'KHÔNG CÓ BIẾT INFERENCE_EVIDENCE' thay vì 'INSUFFICIENT_EVIDENCE'.")
    _add_bullet(doc, "Nhóm lỗi 4 — Từ chối quá thận trọng trên từ khóa trộn dấu (VIET-ANS-044, VIET-ANS-047): ",
                "Một số nhãn nguồn thiếu dấu nặng ('vật cổ truyen') kết hợp ảnh tổng quát khiến LLM thận trọng từ chối.")

    bug_rows = [
        ["1", "Gradio 6 InvalidPathError hiển thị ảnh", "Windows junction trỏ ra ngoài workspace bị chặn.", "Chuyển sang thư mục data/images cục bộ + cấu hình allowed_paths."],
        ["2", "FLAN-T5 mất dấu tiếng Việt & No-RAG yếu", "SentencePiece của T5 thiếu dấu tiếng Việt.", "Nâng cấp sang Qwen2.5-3B-Instruct 4-bit thuần tiếng Việt."],
        ["3", "Độ trễ 40–60s do tràn VRAM sang RAM", "8 model trên GPU 6GB vượt trần 6.14 GB.", "Chuyển 3 BERT nhẹ sang CPU -> Peak VRAM 4.18 GB, độ trễ < 5s."],
        ["4", "NLI báo mâu thuẫn giả trên caption nền", "So sánh full caption khác góc chụp của 4 ảnh.", "Chỉ so sánh đáp án VQA/OCR ngắn gọn, bỏ qua cặp đồng thuận."],
        ["5", "Thiếu thông tin địa danh (Phú Thọ)", "Chỉ đưa mô tả, bỏ sót ngữ cảnh văn hóa & lấy cứng qa[0].", "Gộp Mô tả + Ngữ cảnh văn hóa + chọn động _select_best_qa()."],
        ["6", "Trả lời lạc đề Cờ Tướng khi hỏi Delta Force", "Nhánh fallback < 4 ký tự tự đắp qa_pairs của [IMG-01].", "Thêm weak_cross_signal Stage 3 & chỉ fallback khi thực sự lỗi dịch."],
        ["7", "Từ chung thắng từ riêng & cắt Top-2 ảnh", "Overlap không trọng số + chỉ đưa 2 ảnh vào LLM.", "Thêm trọng số IDF toàn kho + truyền đủ Top-4 ảnh vào Qwen2.5."],
        ["8", "Rò rỉ chữ Trung/Nga & gõ nhầm [IMG-04]", "Đặc trưng đa ngữ Qwen 3B + lệch chỉ số trích dẫn.", "Thêm _SuppressCJKLogitsProcessor + verify_and_repair_citations()."],
    ]
    _add_styled_table(
        doc,
        ["#", "Triệu chứng lỗi thực tế", "Nguyên nhân gốc rễ", "Giải pháp đã triển khai"],
        bug_rows,
        font_size=8.2,
        caption="Bảng 4.2. Nhật ký chẩn đoán và khắc phục 8 lỗi kỹ thuật trọng yếu (Fix Bug Log)",
    )

    _add_h2(doc, "4.3. Kiểm thử Tự động (tests/test_rag_system.py) & Tính năng Nâng cao")
    _add_p(
        doc,
        "Dự án xây dựng bộ kiểm thử tự động chính thức tại tests/test_rag_system.py gồm 7 Unit Tests (chạy < 0.015s, PASS 7/7: kiểm tra ModelRegistry lazy loading, "
        "EvidenceDiskCache persistence, QueryResultCache LRU & deep-copy, extract_cited_ids & CJK detection, verify_and_repair_citations, chuẩn hóa không dấu tiếng Việt, "
        "build_bounded_context) và 2 End-to-End GPU Integration Tests (kích hoạt qua RUN_E2E_TESTS=1 kiểm tra thực tế câu 'thả diều', tốc độ Cache Hit < 50 ms và câu bẫy 'Delta Force')."
    )

    doc.add_page_break()

    # ===================== KẾT LUẬN, ĐIỂM MẠNH – YẾU & HƯỚNG PHÁT TRIỂN =====================
    _add_h1(doc, "KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN")
    _add_styled_table(
        doc,
        ["Mục tiêu & Tiêu chí Phiếu chấm", "Kết quả đạt được thực tế"],
        [
            ["1. Problem statement & Data Flow", "Hoàn thành 100%. Rõ usecase Văn hóa – Du lịch Việt Nam, tách bạch Offline Indexing & Online Inference."],
            ["2. Functions (Search, Caption/VQA, RAG)", "Hoàn thành 100%. Dual FAISS + IDF + BLIP-ITM, Batched BLIP + Parallel OCR, Qwen2.5-3B + [IMG-XX] + Abstention."],
            ["3. Technical (Registry, Lazy, Cache, Bugfix)", "Hoàn thành 100%. ModelRegistry 8 model, Lazy Loading, Cache 2 tầng (0.2 ms hit), Peak VRAM 4.18 GB, 8 bugfix."],
            ["4. Evaluation (Baseline, Ablation, Memory, Error)", f"Hoàn thành 100%. 105q Baseline (Recall 100%, Groundedness {full_row['Groundedness']*100:.1f}%, Abstention {full_row['Abstention_Accuracy']*100:.1f}%), 6 Ablation, VRAM/RAM & Error Analysis."],
            ["5 & 6. GUI (Gradio) & Source code (Test/Demo)", "Hoàn thành 100%. Giao diện Light Mode Giấy Dó & Son Trầm ổn định, minh bạch trích dẫn + bộ 7 Unit / 2 E2E tests."],
        ],
        font_size=8.6,
        caption="Bảng 5.1. Tổng kết đối chiếu Mục tiêu ban đầu và Kết quả đạt được",
    )

    _add_styled_table(
        doc,
        ["Khía cạnh", "Điểm mạnh (Strengths)", "Điểm yếu / Giới hạn hiện tại (Weaknesses)"],
        [
            ["Truy xuất & Dữ liệu", "Dual FAISS + IDF đạt Recall@K 100% trên 3,953 ảnh; xử lý tốt từ khóa trộn dấu tiếng Việt.", "CLIP/BLIP-ITM vẫn cần dịch Việt->Anh; ảnh trùng chủ đề dễ xuất hiện nhiều lần trong Top-4."],
            ["Bằng chứng & LLM", "Qwen2.5-3B 4-bit viết tiếng Việt tự nhiên, 0% chữ ngoại lai, tự sửa mã trích dẫn theo IDF.", "Mô hình 3B chưa nhìn trực tiếp pixel ảnh gốc; Text Cross-Encoder (ms-marco) thiên về tiếng Anh."],
            ["Hiệu năng & Triển khai", "Chạy 100% local miễn phí, Peak VRAM 4.18 GB, Avg < 5s, Query Cache Hit 0.2 ms.", "Cold start nạp lần đầu mất ~15–20s; giao diện hiện trả nguyên đoạn chưa streaming từng token."],
        ],
        font_size=8.6,
        caption="Bảng 5.2. Đánh giá tổng hợp Điểm mạnh và Điểm yếu (Strengths & Weaknesses)",
    )

    _add_h2(doc, "Hướng Phát triển Tiếp theo")
    _add_bullet(doc, "1. Ngắn hạn (UX & Tốc độ cảm nhận): ",
                "Tích hợp Streaming đầu ra từng token (TextIteratorStreamer), bổ sung tính năng Upload ảnh để hỏi (Image-to-RAG dùng trực tiếp CLIP Image Encoder + faiss.index) và nâng cấp Tier-2 Cache thành Semantic Query Cache bằng vector cosine (ngưỡng ≥ 0.96).")
    _add_bullet(doc, "2. Trung hạn (Đa ngôn ngữ bản địa & Đa lượt): ",
                "Thay Text Cross-Encoder tiếng Anh bằng Multilingual Reranker (BAAI/bge-reranker-v2-m3) để bỏ hoàn toàn bước dịch máy, bổ sung đa dạng hóa MMR cho Top-4 ảnh và hỗ trợ hội thoại nhiều lượt có trí nhớ trích dẫn.")
    _add_bullet(doc, "3. Dài hạn (VLM End-to-End & Production): ",
                "Nâng cấp tầng sinh sang Vision-Language Model đa ngôn ngữ (Qwen2.5-VL-3B/7B) để LLM nhìn trực tiếp pixel ảnh kết hợp đóng gói FastAPI + Docker + Vector DB phân tán (Qdrant/Milvus) cho kho hàng trăm nghìn ảnh di sản.")

    # ===================== TÀI LIỆU THAM KHẢO =====================
    _add_h1(doc, "TÀI LIỆU THAM KHẢO")
    refs = [
        "[1] Lewis, P., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS, 33, 9459–9474.",
        "[2] Radford, A., et al. (2021). Learning Transferable Visual Models From Natural Language Supervision (CLIP). ICML, 8748–8763.",
        "[3] Li, J., Li, D., Xiong, C., & Hoi, S. (2022). BLIP: Bootstrapping Language-Image Pre-training. ICML, 12888–12900.",
        "[4] Johnson, J., Douze, M., & Jégou, H. (2019). Billion-Scale Similarity Search with GPUs (FAISS). IEEE Trans. Big Data.",
        "[5] Reimers, N., & Gurevych, I. (2020). Making Monolingual Sentence Embeddings Multilingual (MiniLM-L12). EMNLP.",
        "[6] Dettmers, T., et al. (2023). QLoRA: Efficient Finetuning of Quantized LLMs (4-bit NF4 / bitsandbytes). NeurIPS.",
        "[7] Qwen Team (2024). Qwen2.5 Technical Report. Alibaba Cloud. https://huggingface.co/Qwen/Qwen2.5-3B-Instruct",
        "[8] Dangindev (2024). Viet-Cultural-VQA: Vietnamese Cultural Heritage Visual Question Answering Dataset. Hugging Face.",
    ]
    for ref in refs:
        _add_p(doc, ref, space_after=2.2)

    # ===================== PHỤ LỤC A & B =====================
    _add_h1(doc, "PHỤ LỤC")
    _add_h2(doc, "Phụ lục A. Cấu trúc Thư mục Mã nguồn (multimodal_rag/)")
    _add_code_block(
        doc,
        "multimodal_rag/\n"
        "├── src/\n"
        "│   ├── config.py                   # Tham số tập trung (Model IDs, ngưỡng Abstention, trọng số)\n"
        "│   ├── model_registry.py           # Model Registry quản lý 8 model, Lazy Loading & VRAM/RAM telemetry\n"
        "│   ├── cache_manager.py            # Cache 2 tầng: Tier-1 Disk (Caption/OCR) + Tier-2 Query LRU Cache\n"
        "│   ├── build_viet_cultural_index.py# Pipeline Offline: tải 3,953 ảnh & dựng Dual FAISS Index\n"
        "│   ├── retriever.py                # Stage 1: Dual FAISS + IDF + chuẩn hóa không dấu + BLIP-ITM\n"
        "│   ├── evidence.py                 # Stage 2: Batched BLIP + Parallel RapidOCR + Reranker + NLI\n"
        "│   ├── rag_pipeline.py             # Stage 3–4: Abstention 2 lớp, Qwen2.5-3B 4-bit, CJK filter, Citation check\n"
        "│   ├── app.py                      # Giao diện Gradio Light Mode \"Giấy Dó & Son Trầm\"\n"
        "│   ├── build_eval_dataset.py       # Tạo bộ 105 câu hỏi đánh giá chuẩn (60 / 25 / 20)\n"
        "│   ├── evaluate.py                 # Đánh giá 3 Baseline, 6 Ablation, Latency/VRAM & Error Analysis\n"
        "│   └── generate_word_report.py     # Sinh 5 biểu đồ độ phân giải cao & xuất báo cáo Word (.docx)\n"
        "├── tests/test_rag_system.py        # Bộ kiểm thử tự động unittest (7 Unit Tests + 2 E2E GPU Tests)\n"
        "├── data/                           # images/ (3,953 ảnh), metadata.json, rag_eval_questions.json\n"
        "├── artifacts/                      # faiss.index, faiss_text.index, evidence_cache.json, index_meta.json\n"
        "└── reports/                        # Bao_Cao_Project3_Multimodal_RAG.docx, *.csv, *.md, charts/"
    )

    _add_h2(doc, "Phụ lục B. Bảng Tham số Cấu hình Mặc định trong src/config.py")
    _add_styled_table(
        doc,
        ["Tham số", "Giá trị mặc định", "Ý nghĩa kỹ thuật"],
        [
            ["GENERATOR_MODEL_ID", GENERATOR_MODEL_ID, "LLM cục bộ thuần tiếng Việt (nạp 4-bit NF4 trên CUDA)"],
            ["DEFAULT_TOP_N_CANDIDATES", str(DEFAULT_TOP_N_CANDIDATES), "Số ứng viên lấy từ mỗi nhánh FAISS trước khi hợp nhất (≤ 18)"],
            ["DEFAULT_TOP_K_EVIDENCE", str(DEFAULT_TOP_K_EVIDENCE), "Số ảnh bằng chứng đưa vào Evidence Gallery & Bounded Context"],
            ["DEFAULT_CLIP_WEIGHT / BLIP_WEIGHT", f"{DEFAULT_CLIP_WEIGHT} / {DEFAULT_BLIP_WEIGHT}", "Tỷ trọng kết hợp CLIP và BLIP-ITM trong nhánh thị giác"],
            ["DEFAULT_MIN_BLIP_SCORE / CLIP_SCORE", f"{DEFAULT_MIN_BLIP_SCORE} / {DEFAULT_MIN_CLIP_SCORE}", "Ngưỡng độ tin cậy thị giác tối thiểu ở Stage 3"],
            ["DEFAULT_MIN_NEWS_TEXT_SCORE", str(DEFAULT_MIN_NEWS_TEXT_SCORE), "Ngưỡng tương đồng ngữ nghĩa đa ngữ (Cultural-Sim) tối thiểu"],
            ["DEFAULT_MIN_TEXT_RERANK_SCORE", str(DEFAULT_MIN_TEXT_RERANK_SCORE), "Ngưỡng Text Cross-Encoder tối thiểu kết hợp lọc weak_cross_signal"],
            ["DEFAULT_CONTRADICTION_THRESHOLD", str(DEFAULT_CONTRADICTION_THRESHOLD), "Ngưỡng xác suất mâu thuẫn NLI kích hoạt ABSTAINED"],
            ["MAX_CONTEXT_CHARS / MAX_NEW_TOKENS", f"{MAX_CONTEXT_CHARS} / {MAX_NEW_TOKENS}", "Ngân sách ký tự ngữ cảnh và độ dài sinh tối đa (2–3 câu gọn)"],
        ],
        font_size=8.5,
        caption="Bảng B.1. Bảng tham số cấu hình mặc định trong src/config.py",
    )

    doc.save(str(DOCX_PATH))
    print(f"[Report] Đã tạo báo cáo Word chuẩn ĐH GTVT thành công tại: {DOCX_PATH}")
    return DOCX_PATH


if __name__ == "__main__":
    build_word_report()
