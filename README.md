# Project 3: Multimodal RAG Có Dẫn Chứng — Du lịch, Di sản & Văn hóa Việt Nam

Hệ thống hỏi–đáp đa phương thức có dẫn chứng (`[IMG-01]`..`[IMG-04]`) cho miền **Du lịch, Di sản & Văn hóa Việt Nam**, sử dụng tập dữ liệu **[Viet-Cultural-VQA (`Dangindev/viet-cultural-vqa`)](https://huggingface.co/datasets/Dangindev/viet-cultural-vqa)** và chạy **100% cục bộ** trên GPU 6 GB VRAM (RTX 3060 Laptop).

## Kiến trúc & Điểm nổi bật

- **Kho tri thức (Offline Indexing):** **3,953 ảnh** phủ đều trên **12 chủ đề văn hóa Việt Nam** (*Kiến trúc & Di tích, Phong cảnh & Du lịch, Ẩm thực, Lễ hội, Trang phục, Nhạc cụ dân tộc, Thủ công mỹ nghệ, Văn hóa dân gian, Trò chơi dân gian, Thể thao truyền thống, Đời sống, Giao thông*), lập chỉ mục **Dual FAISS** (`faiss.index` CLIP 512-d `7.72 MB` + `faiss_text.index` Multilingual MiniLM 384-d `5.79 MB`) kèm bảng trọng số từ hiếm **IDF**.
- **Hybrid Retrieval & Reranking (`src/retriever.py`):** Kết hợp CLIP Visual FAISS + Multilingual Vi/En FAISS + trọng số **IDF** (ưu tiên từ đặc trưng như *"thả diều"*, *"khăn piêu"*) + chuẩn hóa không dấu + `BLIP-ITM` Reranking.
- **Evidence Extraction & Verification (`src/evidence.py`):** Batched `BLIP Captioning` + Batched `BLIP-VQA` + Parallel `RapidOCR` (CPU) + `Text Cross-Encoder Reranker` (`ms-marco-MiniLM-L-6-v2`) + `NLI Contradiction Checker` (`nli-MiniLM2-L6-H768`).
- **Grounded Generation & Abstention (`src/rag_pipeline.py`):** **`Qwen/Qwen2.5-3B-Instruct` (4-bit NF4)** đọc trực tiếp Top-4 ảnh bằng tiếng Việt (không cần dịch 2 chiều), tích hợp `_SuppressCJKLogitsProcessor` chặn 100% ký tự chữ Hán/Trung Quốc, sinh 2–3 câu hoàn chỉnh kèm mã trích dẫn `[IMG-XX]` và cổng từ chối 2 lớp (`ABSTAINED`).
- **Kỹ thuật hệ thống:**
  - **Model Registry & Lazy Loading (`src/model_registry.py`):** Quản lý tập trung 8 mô hình AI (5 GPU + 3 BERT nhẹ trên CPU -> Peak VRAM chỉ **4.18 GB / 6.14 GB**).
  - **Cache 2 tầng (`src/cache_manager.py`):** Tier-1 Persistent Disk Cache cho `BLIP Caption` & `RapidOCR` (`artifacts/evidence_cache.json`) + Tier-2 Thread-Safe LRU Query Result Cache (`~0.2 ms` khi Cache Hit).

---

## Kết quả Đánh giá Thực nghiệm (105 câu hỏi — Viet-Cultural-VQA)

| Chế độ (Baseline) | Recall@K | Answer Correctness | Citation Accuracy | Groundedness | Abstention Accuracy | Avg / P95 Latency | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `no-RAG (Qwen2.5-3B-Instruct only)` | `0.00%` | `98.33%` | `0.00%` | `0.00%` | `57.14%` | `4,724 / 18,683 ms` | `2.69 GB` |
| `retrieval-only (CLIP+BLIP+VQA)` | `100.00%` | `41.67%` | `91.67%` | `100.00%` | `57.14%` | `1,172 / 1,347 ms` | `4.18 GB` |
| **`full grounded RAG (Qwen2.5-3B + All Bonuses)`** | **`100.00%`** | **`95.00%`** | **`93.33%`** | **`96.93%`** | **`94.29%`** | **`4,996 / 9,411 ms`** *(Cache: `0.2 ms`)* | **`4.18 GB`** |

Báo cáo đầy đủ (20 trang kèm 4 biểu đồ, Ablation Study 6 cấu hình & Error Analysis) được xuất tại:
- `reports/Bao_Cao_Project3_Multimodal_RAG.docx`
- `reports/rag_evaluation_report.md`, `reports/rag_comparison.csv`, `reports/rag_ablation.csv`

---

## Hướng dẫn Chạy, Kiểm thử & Xuất Báo cáo (Windows + NVIDIA GPU)

```powershell
# 1. Chạy bộ kiểm thử tự động (Unit Tests - <0.02s)
..\nl_image_search\.venv\Scripts\python -m unittest discover -s tests -v

# 2. Chạy kiểm thử tích hợp GPU (E2E Integration Tests)
$env:RUN_E2E_TESTS="1"; ..\nl_image_search\.venv\Scripts\python -m unittest discover -s tests -v

# 3. Khởi chạy Giao diện Web Gradio (http://127.0.0.1:7861)
..\nl_image_search\.venv\Scripts\python -m src.app

# 4. Chạy Đánh giá 3 Baseline (105 câu) + Ablation Study (36 câu) + Memory + Error Analysis
..\nl_image_search\.venv\Scripts\python -m src.evaluate --ablation-questions 36

# 5. Xuất lại biểu đồ & Báo cáo Word (.docx)
..\nl_image_search\.venv\Scripts\python -m src.generate_word_report
```
