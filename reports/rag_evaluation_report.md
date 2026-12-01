# Báo Cáo Đánh Giá End-to-End: Multimodal RAG Có Dẫn Chứng (Project 3)

- **Tổng số câu hỏi đánh giá:** `105`
- **Mô hình sinh câu trả lời (LLM):** `Qwen/Qwen2.5-3B-Instruct` (4-bit NF4)
- **Kho tri thức:** `3,953` ảnh — Du lịch, Di sản & Văn hóa Việt Nam (Viet-Cultural-VQA) (`7.72 MB` FAISS index)

## 1. Bảng So Sánh Baseline: no-RAG vs Retrieval-only vs Full Grounded RAG
| System | Recall@K | Answer_Correctness | Citation_Accuracy | Groundedness | Abstention_Accuracy | Avg_Latency_ms | P95_Latency_ms | Peak_VRAM_GB | RAM_RSS_GB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| no-RAG (Qwen2.5-3B-Instruct only) | 0.0 | 0.9833 | 0.0 | 0.0 | 0.5714 | 4723.9 | 18683.0 | 2.686 | 2.638 |
| retrieval-only (CLIP+BLIP+VQA) | 1.0 | 0.4167 | 0.9167 | 1.0 | 0.5714 | 1172.2 | 1346.7 | 4.177 | 3.151 |
| full grounded RAG (Qwen2.5-3B-Instruct + All Bonuses) | 1.0 | 0.95 | 0.9333 | 0.9693 | 0.9429 | 4996.0 | 9411.4 | 4.177 | 3.391 |

## 2. Nghiên Cứu Cắt Bỏ (Ablation Study — 36 câu phân tầng)
| System | Recall@K | Answer_Correctness | Citation_Accuracy | Groundedness | Abstention_Accuracy | Avg_Latency_ms | P95_Latency_ms | Peak_VRAM_GB | RAM_RSS_GB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full Grounded RAG (Baseline đầy đủ) | 1.0 | 1.0 | 0.9167 | 0.9722 | 0.9722 | 4173.5 | 8889.6 | 4.177 | 3.344 |
| Full Grounded RAG (Warm Query Cache Hit) | 1.0 | 1.0 | 0.9167 | 0.9722 | 0.9722 | 0.2 | 0.3 | 3.771 | 3.344 |
| w/o BLIP-ITM Reranker | 0.6667 | 1.0 | 0.5833 | 1.0 | 1.0 | 3373.3 | 8388.9 | 4.006 | 3.273 |
| w/o IDF Keyword Weighting | 0.9167 | 1.0 | 0.8333 | 0.9722 | 0.9722 | 4329.6 | 8581.5 | 4.177 | 3.377 |
| w/o Text Cross-Encoder Reranker | 1.0 | 1.0 | 0.9167 | 0.9722 | 0.9722 | 3912.4 | 7739.6 | 4.177 | 3.385 |
| w/o Stage-3 Abstention & NLI Check | 1.0 | 1.0 | 0.9167 | 1.0 | 0.9722 | 5162.9 | 8395.8 | 4.177 | 3.383 |

## 3. Model Registry & Tài Nguyên Bộ Nhớ (VRAM / RAM)
| Key | Model ID | Vai trò | Thiết bị | Độ chính xác | Trạng thái | Load (ms) | Lượt gọi |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clip | openai/clip-vit-base-patch32 | Visual-Text Embedding (FAISS) | CUDA | fp16 | ✅ Đã nạp | 3107.1 | 1 |
| multilingual_text | sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | Multilingual Vi/En Text Encoder | CPU | fp32 | ✅ Đã nạp | 3962.7 | 1 |
| blip_itm | Salesforce/blip-itm-base-coco | Image-Text Matching Reranker | CUDA | fp16 | ✅ Đã nạp | 3424.0 | 1 |
| blip_caption | Salesforce/blip-image-captioning-base | Image Captioning Evidence | CUDA | fp16 | ✅ Đã nạp | 2835.3 | 146 |
| blip_vqa | Salesforce/blip-vqa-base | Visual Question Answering | CUDA | fp16 | ✅ Đã nạp | 4639.0 | 1 |
| text_reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 | Text Evidence Cross-Encoder | CPU | fp32 | ✅ Đã nạp | 2372.1 | 1 |
| nli_contradiction | cross-encoder/nli-MiniLM2-L6-H768 | NLI Contradiction Checker | CPU | fp32 | ✅ Đã nạp | 1785.0 | 1 |
| generator | Qwen/Qwen2.5-3B-Instruct | Grounded Answer Generator (LLM) | CUDA | 4-bit NF4 (bf16 compute) | ✅ Đã nạp | 17712.0 | 1 |

## 4. Phân Tích Lỗi Tự Động (Error Analysis — 9/105 ca có lỗi)
- **`VIET-ANS-011`** (`answerable` | `Wrong_Citation`): "Về chủ đề đanh khăng (Trò chơi Dân gian): Đây là trò chơi dân gian nào của Việt Nam?"
  - Kỳ vọng Abstain=`False`, Thực tế=`False` | Citations=`['[IMG-01]']` | Top-1=`trò chơi dân gian Việt Nam` (BLIP=0.999, Sim=0.691)
  - Trả lời: Đây là hình ảnh mô tả một trò chơi dân gian phổ biến của Việt Nam, nhưng không thể xác định chính xác trò chơi nào dựa trên thông tin có sẵn. Có thể là trò chơi dân gian liên quan đến âm nhạc hoặc dây đàn, nhưng cần thêm
- **`VIET-ANS-033`** (`answerable` | `Wrong_Citation`): "Về chủ đề tranh sơn mai (Thủ công Mỹ nghệ): Đây là gì?"
  - Kỳ vọng Abstain=`False`, Thực tế=`False` | Citations=`['[IMG-02]']` | Top-1=`sơn mai Việt Nam` (BLIP=0.56, Sim=0.538)
  - Trả lời: Đây là một tác phẩm sơn mai Việt Nam, thể hiện phong cách sơn mài đương đại. Tác phẩm kết hợp kỹ thuật sơn mài truyền thống với phong cách nghệ thuật đương đại, thể hiện rõ nét văn hóa cung đình Việt Nam. Đây là một dạng
- **`VIET-ANS-044`** (`answerable` | `False_Abstain`): "Về chủ đề vật cổ truyen Việt Nam (Thể thao Truyền thống): Đây là hình ảnh về hoạt động gì?"
  - Kỳ vọng Abstain=`False`, Thực tế=`True` | Citations=`[]` | Top-1=`vật cổ truyen Việt Nam` (BLIP=0.992, Sim=0.727)
  - Trả lời: ABSTAINED — Không đủ bằng chứng trong kho ảnh để trả lời câu hỏi này.
- **`VIET-ANS-047`** (`answerable` | `False_Abstain`): "Về chủ đề múa rồng (Trò chơi Dân gian): Đây là gì?"
  - Kỳ vọng Abstain=`False`, Thực tế=`True` | Citations=`[]` | Top-1=`trò chơi dân gian Việt Nam` (BLIP=0.998, Sim=0.563)
  - Trả lời: ABSTAINED — Không đủ bằng chứng trong kho ảnh để trả lời câu hỏi này.
- **`VIET-ANS-050`** (`answerable` | `Wrong_Answer`): "Về chủ đề Tet celebration family (Đời sống Hàng ngày): Đây là hình ảnh về gì?"
  - Kỳ vọng Abstain=`False`, Thực tế=`False` | Citations=`['[IMG-02]']` | Top-1=`Tet celebration family` (BLIP=0.859, Sim=0.607)
  - Trả lời: Hình ảnh này là về một gia đình Việt Nam đang sum họp trong ngày Tết Nguyên Đán chuẩn bị làm bánh chưng. Nó thể hiện không khí ấm cúng và truyền thống của ngày lễ này [IMG-02].
- **`VIET-UNANS-008`** (`unanswerable` | `Missed_Abstain`): "Loài khủng long nào đang chiến đấu với robot trong miệng núi lửa?"
  - Kỳ vọng Abstain=`True`, Thực tế=`False` | Citations=`['[IMG-02]']` | Top-1=`trống Việt Nam` (BLIP=0.992, Sim=0.101)
  - Trả lời: KHÔNG CÓ BIẾT INFERENCE_EVIDENCE  [IMG-02].
- **`VIET-UNANS-014`** (`unanswerable` | `Missed_Abstain`): "Ngày hết hạn in trên lọ vắc-xin trong phòng thí nghiệm là ngày nào?"
  - Kỳ vọng Abstain=`True`, Thực tế=`False` | Citations=`['[IMG-02]']` | Top-1=`trống Việt Nam` (BLIP=0.854, Sim=-0.057)
  - Trả lời: KHÔNG CÓ BIẾT DINH DƯỠNG NÀO TRONG BẰNG CHứng GIẢI PHÁP MENTION MÓN ĂN, NGUYÊN LIỆU Y KHOA HOẶC THỜI GIAN. DO THAT [IMG-02].
- **`VIET-UNANS-016`** (`unanswerable` | `Missed_Abstain`): "Ngôn ngữ lập trình nào đang hiển thị trong phòng điều khiển nhà máy điện hạt nhân?"
  - Kỳ vọng Abstain=`True`, Thực tế=`False` | Citations=`['[IMG-01]']` | Top-1=`trống Việt Nam` (BLIP=0.869, Sim=0.105)
  - Trả lời: KHÔNG CÓ BIẾT INFERENCE VỀ NGÔN NGỮ LẬP TRÌNH TRONG PHÒNG ĐIỀU KHIỂN NHÀ MÁY ĐIỆN HẠT NANO.  
[IMG-01] CHỈ GIEO BÀN THỰC TẾ VỀ MỘT CHIẾC TRỐNG VIỆT NAM THAY THẾ THỰC TẾ KHÔNG CÓ BẰNG CHỨNG LIÊN QUAN ĐẾN NGÔN NGỮ LẬP TRÌN
- **`VIET-UNANS-017`** (`unanswerable` | `Missed_Abstain`): "Số hộ chiếu của phi hành gia bên trong tàu đổ bộ Mặt Trăng là gì?"
  - Kỳ vọng Abstain=`True`, Thực tế=`False` | Citations=`['[IMG-02]']` | Top-1=`trống Việt Nam` (BLIP=0.618, Sim=0.014)
  - Trả lời: KHÔNG CÓ BIẾT INFORMATION VỀ SỐ HỘ CIÊU PHI HÀNH GIÁI BÊN TRONG TÀU DOẠP MẶT TRĂNG [IMG-02].

## 5. Một Số Ví Dụ Tiêu Biểu (Full Grounded RAG)
### `VIET-ANS-001` (answerable): "Về chủ đề banh gio (Ẩm thực Việt Nam): Đây là gì?"
- **Trả lời:** Banh gio là một món ăn truyền thống của Việt Nam, đặc biệt là vùng Cao Bằng. Món ăn này thường được làm nhân ngọt, được gói trong lá dong và hấp chín. Đây là một món ăn đơn giản, dễ làm và giàu ý nghĩa văn hóa, thể hiện sự cần cù và khéo léo của người dân Việt Nam [IMG-01].
- **Trạng thái:** `GROUNDED` | **Citations:** `['[IMG-01]']` | **Latency:** `10954.24 ms`

### `VIET-ANS-002` (answerable): "Về chủ đề chợ quê Việt Nam (Đời sống Hàng ngày): Đây là gì?"
- **Trả lời:** Đây là một chợ quê Việt Nam, mô tả không khí tấp nập và sôi động của phiên chợ truyền thống. Hình ảnh này phản ánh rõ nét cuộc sống hàng ngày của người dân Việt Nam, đặc biệt là hoạt động mua bán hàng hóa tại các khu chợ quê [IMG-01].
- **Trạng thái:** `GROUNDED` | **Citations:** `['[IMG-01]']` | **Latency:** `5711.06 ms`

### `VIET-ANS-003` (answerable): "Về chủ đề xe kéo (Giao thông Việt Nam): Đây là gì?"
- **Trả lời:** Đây là một chiếc xe kéo hàng bằng kim loại màu đỏ, được sử dụng phổ biến ở Việt Nam. Nó có cấu trúc khung kim loại chắc chắn, bốn bánh xe nhỏ và tay cầm để dễ dàng điều khiển. Đây là phương tiện vận chuyển hàng hóa hiệu quả, tiết kiệm chi phí và dễ sử dụng trong nhiều điều kiện địa hình và kinh tế khác nhau [IMG-02].
- **Trạng thái:** `GROUNDED` | **Citations:** `['[IMG-02]']` | **Latency:** `7438.62 ms`

### `VIET-ANS-004` (answerable): "Về chủ đề nha tho thanh thất (Kiến trúc & Di tích): Đây là công trình kiến trúc gì?"
- **Trả lời:** Nhà thờ Thánh Thất là một công trình kiến trúc Công giáo, kết hợp giữa phong cách kiến trúc châu Âu và nét đặc trưng của địa phương. Đây là một di tích lịch sử quan trọng ở Việt Nam, thể hiện sự giao thoa văn hóa giữa châu Âu và châu Á. [IMG-01]
- **Trạng thái:** `GROUNDED` | **Citations:** `['[IMG-01]']` | **Latency:** `6381.61 ms`

### `VIET-ANS-005` (answerable): "Về chủ đề tet Đoan ngọ (Lễ hội Truyền thống): Đây là gì?"
- **Trả lời:** Đây là Tết Đoan Ngọ – một lễ hội truyền thống của người Việt Nam. Mâm cỗ Tết Đoan Ngọ thường gồm các món ăn truyền thống như chè trôi nước, bánh ú lá dứa và cơm rượu, cùng với nhiều loại trái cây và hạt khác. Đây là dịp để gia đình sum họp, tưởng nhớ tổ tiên và cầu mong những điều tốt lành [IMG-01].
- **Trạng thái:** `GROUNDED` | **Citations:** `['[IMG-01]']` | **Latency:** `7360.68 ms`

### `VIET-ANS-006` (answerable): "Về chủ đề đan bầu đoc huyen (Nhạc cụ Dân tộc): Đây là gì?"
- **Trả lời:** Đan bầu Độc Huyền là một loại đàn bầu truyền thống của Việt Nam, được coi là biến thể của đàn bầu dân tộc phổ biến. Đây là một nhạc cụ đặc biệt, mang âm thanh riêng biệt và có khả năng biểu đạt cảm xúc đa dạng. Hình ảnh [IMG-01] cho thấy hai chiếc đàn bầu Độc Huyền, thể hiện nét đẹp và tính đặc trưng của nhạc cụ này.
- **Trạng thái:** `GROUNDED` | **Citations:** `['[IMG-01]']` | **Latency:** `7599.39 ms`
