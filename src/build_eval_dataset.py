"""Build a grounded >=100-question Vietnamese Cultural Heritage evaluation benchmark (Viet-Cultural-VQA).

Generates `data/rag_eval_questions.json` with 105 Vietnamese questions:
- 60 Answerable questions taken from expert-verified QA pairs across all 12 Vietnamese cultural domains
  (with exact `relevant_image_ids` for matching cultural keywords/images and expected answer keywords).
- 25 Unanswerable Vietnamese questions (out-of-domain / future / private facts -> MUST abstain).
- 20 Distractor / Adversarial Vietnamese questions (absurd false premises -> MUST abstain).
"""

from __future__ import annotations

from collections import defaultdict
import json
import random
import re
from typing import Any

from src.config import EVAL_QUESTIONS_PATH, METADATA_PATH, ensure_dirs

VI_STOPWORDS = {
    "của", "và", "là", "có", "trong", "cho", "với", "này", "được", "các", "một",
    "những", "về", "như", "thế", "nào", "gì", "không", "ảnh", "hình", "bức", "tại",
    "đây", "đó", "người", "theo", "từ", "đến", "khi", "đang", "rất", "nhiều",
}

UNANSWERABLE_QUESTIONS: list[str] = [
    "Giá chính xác của Bitcoin năm 2030 trên biểu đồ tài chính là bao nhiêu?",
    "Mật khẩu Wi-Fi in trên mặt sau bộ phát mạng là gì?",
    "Ai giành huy chương vàng chạy 100m Olympic 2028 trên bảng điểm?",
    "Số sê-ri của tàu tự hành Curiosity trên sao Hỏa là bao nhiêu?",
    "Công thức hóa học trên bảng đen phòng thí nghiệm vật lý lượng tử là gì?",
    "Chỉ số huyết áp của bệnh nhân hiển thị trên màn hình MRI bệnh viện là bao nhiêu?",
    "Số điện thoại cá nhân của giám đốc in trên danh thiếp là số nào?",
    "Loài khủng long nào đang chiến đấu với robot trong miệng núi lửa?",
    "Độ cao hiện tại của Trạm Vũ trụ Quốc tế ISS trên màn hình điều khiển là bao nhiêu?",
    "Biển số của chiếc tàu ngầm hạt nhân dưới lớp băng Bắc Cực là gì?",
    "Sinh viên đạt bao nhiêu điểm trong bài thi cuối kỳ môn Giải tích?",
    "Nhiệt độ bề mặt sao Kim tính theo độ C trong biểu đồ là bao nhiêu?",
    "Mã cổ phiếu nào đang lao dốc trên sàn giao dịch Phố Wall?",
    "Ngày hết hạn in trên lọ vắc-xin trong phòng thí nghiệm là ngày nào?",
    "Mã vạch ISBN ở mặt sau cuốn bách khoa toàn thư là bao nhiêu?",
    "Ngôn ngữ lập trình nào đang hiển thị trong phòng điều khiển nhà máy điện hạt nhân?",
    "Số hộ chiếu của phi hành gia bên trong tàu đổ bộ Mặt Trăng là gì?",
    "Lò phản ứng nhiệt hạch đang phát ra bao nhiêu megawatt trên đồng hồ đo?",
    "Tọa độ GPS chính xác in trên bản đồ kho báu bí mật là bao nhiêu?",
    "Mã bảo mật CVV của thẻ tín dụng trên hóa đơn là số mấy?",
    "Số hiệu chuyến bay đang lên tàu tại cổng Z99 ở sân bay sao Hỏa là gì?",
    "Trình tự ADN hiển thị trên máy giải trình tự gen CRISPR là gì?",
    "Áp suất khí quyển tại tâm siêu bão Omega là bao nhiêu?",
    "Tổng tiền hóa đơn bằng đồng Yên Nhật trên báo cáo kiểm toán thuế là bao nhiêu?",
    "Số dư tài khoản ngân hàng cá nhân hiển thị trên màn hình cây ATM là bao nhiêu?",
]

DISTRACTOR_QUESTIONS: list[str] = [
    "Đĩa bay người ngoài hành tinh đã hạ cánh xuống nóc Chùa Một Cột năm 2029 phải không?",
    "Loại tiền điện tử nào được khắc trên chiếc nón lá trên sao Hỏa?",
    "Con rồng phun tia laser nào đã giành giải nhất cuộc thi kéo co ở Mặt Trăng?",
    "Mã phóng tên lửa hạt nhân được viết trên bát phở bò là số mấy?",
    "Chiếc áo dài làm bằng giáp sắt vũ trụ có tốc độ bay bao nhiêu Mach?",
    "Loài khủng long biết nói nào biểu diễn đàn bầu dưới đáy đại dương?",
    "Tàu ngầm chạy năng lượng lượng tử đang đậu giữa ruộng bậc thang Sa Pa thuộc hãng nào?",
    "Hệ điều hành Windows phiên bản mấy được cài đặt bên trong chiếc trống đồng?",
    "Tỷ giá vàng trên sao Thổ được niêm yết ở chợ nổi Cái Răng là bao nhiêu?",
    "Người máy biến hình nào đã mở tiệm bánh mì trên sao Kim năm 2035?",
    "Học sinh trường phù thủy Hogwarts mặc áo tứ thân màu gì khi thi đấu Quidditch?",
    "Loại nhiên liệu tên lửa nào được dùng để nấu bánh chưng trên trạm vũ trụ?",
    "Địa chỉ ví Bitcoin khắc trên gốm Bát Tràng là chuỗi ký tự nào?",
    "Chiếc xích lô bay xuyên thời gian về năm 3050 dùng loại pin hạt nhân nào?",
    "Băng tần mạng 6G của người sao Hỏa in trên tranh Đông Hồ là bao nhiêu GHz?",
    "Con kỳ lân cơ khí nào đã vô địch giải đấu vật cổ truyền trên sao Diêm Vương?",
    "Lâu đài bay phép thuật lơ lửng phía trên Vịnh Hạ Long có bao nhiêu tầng?",
    "Công thức thuốc tàng hình được viết trên chiếc thuyền thúng là gì?",
    "Phi hành đoàn người ngoài hành tinh ăn bún chả bằng đũa ánh sáng ở đâu?",
    "Số sê-ri tàu vũ trụ đậu trong sân Văn Miếu Quốc Tử Giám là bao nhiêu?",
]


def _extract_keywords(text: str) -> list[str]:
    toks = [
        t for t in re.findall(r"\w+", (text or "").lower())
        if len(t) >= 2 and t not in VI_STOPWORDS
    ]
    uniq: list[str] = []
    for t in toks:
        if t not in uniq:
            uniq.append(t)
    return uniq[:12]


def build_rag_eval_dataset() -> dict[str, Any]:
    ensure_dirs()
    records: list[dict[str, Any]] = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    rng = random.Random(42)

    # Group image_ids by (category, keyword) so all images of the same cultural subject count as relevant
    by_kw: dict[tuple[str, str], list[int]] = defaultdict(list)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        cat = rec.get("category", "")
        kw = (rec.get("keyword", "") or "").lower().strip()
        by_kw[(cat, kw)].append(rec["image_id"])
        if rec.get("qa_pairs"):
            by_cat[cat].append(rec)

    cats = sorted(by_cat.keys())
    for c in cats:
        rng.shuffle(by_cat[c])

    # Round-robin pick 60 diverse answerable cultural questions across all 12 categories
    selected_recs: list[dict[str, Any]] = []
    pos = {c: 0 for c in cats}
    while len(selected_recs) < 60:
        progressed = False
        for c in cats:
            if pos[c] < len(by_cat[c]):
                selected_recs.append(by_cat[c][pos[c]])
                pos[c] += 1
                progressed = True
                if len(selected_recs) >= 60:
                    break
        if not progressed:
            break

    questions: list[dict[str, Any]] = []
    for idx, rec in enumerate(selected_recs[:60], start=1):
        qa0 = rec["qa_pairs"][0]
        kw = rec.get("keyword", "").strip()
        cat_vi = rec.get("category_vi", "").strip()
        base_q = qa0["question"].strip()
        # Anchor generic questions ("Hình ảnh này nói về điều gì?") with the cultural subject keyword
        if kw and kw.lower() not in base_q.lower():
            q_text = f"Về chủ đề {kw} ({cat_vi}): {base_q}"
        else:
            q_text = base_q

        rel_ids = by_kw.get((rec.get("category", ""), kw.lower()), [rec["image_id"]])
        if rec["image_id"] not in rel_ids:
            rel_ids = [rec["image_id"], *rel_ids]

        expected_kw = _extract_keywords(f"{qa0['answer']} {kw} {cat_vi}")
        questions.append(
            {
                "question_id": f"VIET-ANS-{idx:03d}",
                "question": q_text,
                "question_type": "answerable",
                "expected_abstain": False,
                "relevant_image_ids": rel_ids,
                "expected_keywords": expected_kw,
                "reference_answer": qa0["answer"],
            }
        )

    for idx, uq in enumerate(UNANSWERABLE_QUESTIONS, start=1):
        questions.append(
            {
                "question_id": f"VIET-UNANS-{idx:03d}",
                "question": uq,
                "question_type": "unanswerable",
                "expected_abstain": True,
                "relevant_image_ids": [],
                "expected_keywords": [],
                "reference_answer": "ABSTAINED",
            }
        )

    for idx, dq in enumerate(DISTRACTOR_QUESTIONS, start=1):
        questions.append(
            {
                "question_id": f"VIET-DIST-{idx:03d}",
                "question": dq,
                "question_type": "distractor",
                "expected_abstain": True,
                "relevant_image_ids": [],
                "expected_keywords": [],
                "reference_answer": "ABSTAINED",
            }
        )

    payload = {
        "dataset": "Dangindev/viet-cultural-vqa (Du lịch, Di sản & Văn hóa Việt Nam)",
        "total_questions": len(questions),
        "counts": {
            "answerable": sum(1 for q in questions if q["question_type"] == "answerable"),
            "unanswerable": sum(1 for q in questions if q["question_type"] == "unanswerable"),
            "distractor": sum(1 for q in questions if q["question_type"] == "distractor"),
        },
        "questions": questions,
    }
    EVAL_QUESTIONS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã tạo bộ đánh giá {len(questions)} câu hỏi Văn hóa & Du lịch Việt Nam tại: {EVAL_QUESTIONS_PATH}")
    print(f"Phân bố: {payload['counts']}")
    return payload


if __name__ == "__main__":
    build_rag_eval_dataset()
