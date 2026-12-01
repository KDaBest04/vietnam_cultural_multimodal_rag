"""Download Vietnamese Cultural VQA dataset (Dangindev/viet-cultural-vqa) & build Dual FAISS indexes.

Replaces the knowledge base with 1,200 balanced Vietnamese Tourism, Heritage & Culture images
across all 12 cultural domains (Kiến trúc, Phong cảnh, Ẩm thực, Lễ hội, Trang phục, Nhạc cụ,
Thủ công mỹ nghệ, Văn hóa dân gian, Trò chơi dân gian, Thể thao truyền thống, Đời sống, Giao thông).

Builds:
  - `data/metadata.json`
  - `artifacts/clip_embeddings.npy` + `artifacts/faiss.index` (CLIP Visual 512-d)
  - `artifacts/clip_text_embeddings.npy` + `artifacts/faiss_text.index` (Multilingual Vi/En 384-d)
  - `artifacts/index_meta.json`
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import random
import re
import shutil
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from PIL import Image
import torch
from huggingface_hub import hf_hub_download
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, CLIPModel, CLIPProcessor

from src.config import (
    CLIP_MODEL_ID,
    DATA_DIR,
    DEVICE,
    DTYPE,
    EMBEDDINGS_PATH,
    FAISS_INDEX_PATH,
    FAISS_TEXT_INDEX_PATH,
    IMAGES_DIR,
    INDEX_META_PATH,
    METADATA_PATH,
    MULTILINGUAL_TEXT_MODEL_ID,
    PROJECT_ROOT,
    TEXT_EMBEDDINGS_PATH,
    ensure_dirs,
)

REPO_ID = "Dangindev/viet-cultural-vqa"

CATEGORY_VI_MAP: dict[str, str] = {
    "kien_truc": "Kiến trúc & Di tích",
    "phong_canh": "Phong cảnh & Du lịch",
    "am_thuc": "Ẩm thực Việt Nam",
    "le_hoi": "Lễ hội Truyền thống",
    "trang_phuc": "Trang phục Truyền thống",
    "nhac_cu": "Nhạc cụ Dân tộc",
    "thu_cong_my_nghe": "Thủ công Mỹ nghệ",
    "van_hoa_dan_gian": "Văn hóa Dân gian",
    "tro_choi_dan_gian": "Trò chơi Dân gian",
    "the_thao_truyen_thong": "Thể thao Truyền thống",
    "doi_song_hang_ngay": "Đời sống Hàng ngày",
    "giao_thong": "Giao thông Việt Nam",
}


def _extract_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    for attr in ("image_embeds", "text_embeds", "pooler_output", "last_hidden_state"):
        val = getattr(output, attr, None)
        if isinstance(val, torch.Tensor):
            return val
    raise TypeError(f"Unexpected CLIP output type: {type(output)}")


def _clean_text(text: str, max_chars: int = 360) -> str:
    s = re.sub(r"\s+", " ", (text or "")).strip()
    if len(s) > max_chars:
        s = s[:max_chars].rsplit(" ", 1)[0] + "..."
    return s


def download_and_build_viet_cultural(
    max_images: int = 1200,
    batch_size: int = 64,
    clean_old_images: bool = True,
) -> dict[str, Any]:
    ensure_dirs()

    if clean_old_images and IMAGES_DIR.exists() and not IMAGES_DIR.is_symlink():
        # Remove old MOCHEG shard folders (000..015) while keeping any already-downloaded Viet-Cultural categories
        for child in IMAGES_DIR.iterdir():
            if child.is_dir() and child.name.isdigit():
                shutil.rmtree(child, ignore_errors=True)

    raw_dir = DATA_DIR / "viet_cultural_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for fn in ("images_index.json", "splits/val_data.json"):
        target = raw_dir / fn
        if not target.exists():
            print(f"[VietCultural] Đang tải {fn} từ {REPO_ID}...")
            hf_hub_download(repo_id=REPO_ID, filename=fn, repo_type="dataset", local_dir=str(raw_dir))

    idx_data = json.loads((raw_dir / "images_index.json").read_text(encoding="utf-8"))
    val_data = json.loads((raw_dir / "splits/val_data.json").read_text(encoding="utf-8"))

    valid_repo_paths: set[str] = set()
    for cat, cdata in idx_data.get("categories", {}).items():
        for sub, sdata in cdata.get("subcategories", {}).items():
            for fn in sdata.get("files", []):
                valid_repo_paths.add(f"images/{cat}/{sub}/{fn}")

    # Group matched samples by category for balanced sampling across all 12 cultural domains
    by_cat: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    seen_paths: set[str] = set()
    for item in val_data:
        ip = str(item.get("image_path", "") or "")
        rel = ip[5:] if ip.startswith("data/") else ip
        if rel not in valid_repo_paths or rel in seen_paths:
            continue
        ia = item.get("image_analysis") or {}
        desc = _clean_text(str(ia.get("overall_description", "")), 400)
        if not desc:
            continue
        seen_paths.add(rel)
        cat = str(item.get("category", "") or "van_hoa_dan_gian")
        by_cat[cat].append((rel, item))

    rng = random.Random(42)
    cats = sorted(by_cat.keys())
    for c in cats:
        rng.shuffle(by_cat[c])

    # Round-robin balanced selection across all 12 categories
    target_fetch = int(max_images * 1.05)
    selected: list[tuple[str, dict[str, Any]]] = []
    pos = {c: 0 for c in cats}
    while len(selected) < target_fetch:
        progressed = False
        for c in cats:
            if pos[c] < len(by_cat[c]):
                selected.append(by_cat[c][pos[c]])
                pos[c] += 1
                progressed = True
                if len(selected) >= target_fetch:
                    break
        if not progressed:
            break

    print(f"[VietCultural] Đã chọn {len(selected)} mẫu cân bằng trên {len(cats)} chủ đề văn hóa Việt Nam. Bắt đầu tải ảnh (16 luồng)...")

    def _download_one(pair: tuple[str, dict[str, Any]]) -> tuple[Path, dict[str, Any]] | None:
        repo_rel, item = pair
        local_target = DATA_DIR / repo_rel
        if local_target.exists() and local_target.stat().st_size > 0:
            return local_target, item
        try:
            out = hf_hub_download(
                repo_id=REPO_ID,
                filename=repo_rel,
                repo_type="dataset",
                local_dir=str(DATA_DIR),
            )
            return Path(out), item
        except Exception:
            return None

    downloaded: list[tuple[Path, dict[str, Any]]] = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = [pool.submit(_download_one, pair) for pair in selected]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading Viet-Cultural images"):
            res = fut.result()
            if res is not None:
                downloaded.append(res)

    records: list[dict[str, Any]] = []
    valid_paths: list[Path] = []
    skipped = 0

    for p, item in tqdm(downloaded, desc="Validating Viet-Cultural images"):
        try:
            with Image.open(p) as im:
                im.convert("RGB")
        except Exception:
            skipped += 1
            continue

        img_id = len(records) + 1
        rel_path = p.relative_to(PROJECT_ROOT).as_posix()
        cat = str(item.get("category", "") or "van_hoa_dan_gian")
        cat_vi = CATEGORY_VI_MAP.get(cat, cat)
        keyword = _clean_text(str(item.get("keyword", "") or ""), 100)
        ia = item.get("image_analysis") or {}
        cc = item.get("cultural_context") or {}

        desc_vi = _clean_text(str(ia.get("overall_description", "")), 700)
        cult_id = _clean_text(str(ia.get("cultural_identification", "")), 400)
        region_vi = _clean_text(str(cc.get("regional_significance", "")), 320)
        hist_vi = _clean_text(str(cc.get("historical_context", "")), 320)
        main_objs = [str(o).strip() for o in (ia.get("main_objects") or [])[:6] if str(o).strip()]

        qa_raw = item.get("questions") or []
        qa_pairs: list[dict[str, str]] = []
        for q in qa_raw[:4]:
            qt = _clean_text(str(q.get("question", "")), 250)
            qa = _clean_text(str(q.get("answer", "")), 250)
            qe = _clean_text(str(q.get("detailed_explanation", "")), 650)
            if qt and qa:
                qa_pairs.append({"question": qt, "answer": qa, "explanation": qe})

        # Compact Vietnamese cultural summary (stored in `claim` & `text_evidence` for seamless pipeline compatibility)
        summary_title = f"[{cat_vi}] {keyword}" if keyword else f"[{cat_vi}]"
        cultural_notes = " ".join(x for x in (cult_id, region_vi, hist_vi) if x)
        text_ev_list = [desc_vi]
        if cultural_notes:
            text_ev_list.append(_clean_text(cultural_notes, 320))

        records.append(
            {
                "image_id": img_id,
                "claim_id": f"{cat}-{item.get('image_id', img_id)}",
                "file_name": p.name,
                "file_path": rel_path,
                "source": f"VietCulturalVQA#{cat}#{item.get('image_id', img_id)}",
                "category": cat,
                "category_vi": cat_vi,
                "keyword": keyword,
                "claim": summary_title,
                "label": cat_vi,
                "ruling_outline": _clean_text(cultural_notes, 320),
                "text_evidence": text_ev_list,
                "qa_pairs": qa_pairs,
                "captions": [desc_vi],
                "categories": [cat, cat_vi, *main_objs[:3]],
                "topics": [cat_vi, keyword] if keyword else [cat_vi],
            }
        )
        valid_paths.append(p)
        if len(records) >= max_images:
            break

    print(f"[VietCultural] Hợp lệ: {len(records)} ảnh văn hóa Việt Nam (bỏ qua {skipped} ảnh lỗi).")
    METADATA_PATH.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    # 1. Encode CLIP Visual Embeddings (512-d)
    print(f"[Index] Đang nạp CLIP ({CLIP_MODEL_ID}) trên {DEVICE.upper()} để tạo vector ảnh...")
    clip_proc = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
    clip_model = CLIPModel.from_pretrained(CLIP_MODEL_ID, torch_dtype=DTYPE).to(DEVICE)
    clip_model.eval()

    t0 = time.perf_counter()
    img_embs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(records), batch_size), desc="Encoding CLIP Visual"):
            batch_paths = valid_paths[start : start + batch_size]
            pil_batch: list[Image.Image] = []
            for p in batch_paths:
                with Image.open(p) as im:
                    rgb = im.convert("RGB")
                    rgb.thumbnail((384, 384), Image.Resampling.BICUBIC)
                    pil_batch.append(rgb.copy())
            img_inputs = clip_proc(images=pil_batch, return_tensors="pt")
            img_inputs = {
                k: (v.to(device=DEVICE, dtype=DTYPE) if v.is_floating_point() else v.to(DEVICE))
                for k, v in img_inputs.items()
            }
            im_f = _extract_tensor(clip_model.get_image_features(**img_inputs)).float()
            im_f = im_f / torch.linalg.norm(im_f, dim=-1, keepdim=True).clamp(min=1e-12)
            img_embs.append(im_f.cpu().numpy().astype(np.float32))

    del clip_model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    img_matrix = np.ascontiguousarray(np.vstack(img_embs), dtype=np.float32)
    vis_dim = img_matrix.shape[1]
    np.save(EMBEDDINGS_PATH, img_matrix)
    vis_index = faiss.IndexFlatIP(vis_dim)
    vis_index.add(img_matrix)
    faiss.write_index(vis_index, str(FAISS_INDEX_PATH))

    # 2. Encode Multilingual Vi/En Cultural Text Embeddings (384-d) using pure transformers
    print(f"[Index] Đang nạp Multilingual Text Encoder ({MULTILINGUAL_TEXT_MODEL_ID}) trên {DEVICE.upper()}...")
    mt_tok = AutoTokenizer.from_pretrained(MULTILINGUAL_TEXT_MODEL_ID)
    mt_model = AutoModel.from_pretrained(MULTILINGUAL_TEXT_MODEL_ID, torch_dtype=DTYPE).to(DEVICE)
    mt_model.eval()
    docs: list[str] = []
    for rec in records:
        qa_str = " ".join(f"{q['question']} {q['answer']}" for q in rec.get("qa_pairs", []))
        doc = f"{rec['category_vi']} - {rec['keyword']}. {rec['captions'][0]} {rec['ruling_outline']} {qa_str}"
        docs.append(_clean_text(doc, 900))

    txt_embs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(docs), batch_size), desc="Encoding Multilingual Cultural Text"):
            sub_docs = docs[start : start + batch_size]
            enc = mt_tok(
                sub_docs,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(DEVICE)
            out = mt_model(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            pooled = pooled / torch.linalg.norm(pooled, dim=-1, keepdim=True).clamp(min=1e-12)
            txt_embs.append(pooled.cpu().numpy().astype(np.float32))

    txt_matrix = np.ascontiguousarray(np.vstack(txt_embs), dtype=np.float32)
    txt_dim = txt_matrix.shape[1]
    np.save(TEXT_EMBEDDINGS_PATH, txt_matrix)
    txt_index = faiss.IndexFlatIP(txt_dim)
    txt_index.add(txt_matrix)
    faiss.write_index(txt_index, str(FAISS_TEXT_INDEX_PATH))

    elapsed = round(time.perf_counter() - t0, 2)
    meta_out = {
        "dataset": REPO_ID,
        "domain": "Du lịch, Di sản & Văn hóa Việt Nam (Viet-Cultural-VQA)",
        "num_indexed": len(records),
        "categories": len(cats),
        "embedding_dim": vis_dim,
        "text_embedding_dim": txt_dim,
        "clip_model": CLIP_MODEL_ID,
        "text_model": MULTILINGUAL_TEXT_MODEL_ID,
        "faiss_disk_mb": round(os.path.getsize(FAISS_INDEX_PATH) / (1024 * 1024), 2),
        "faiss_text_disk_mb": round(os.path.getsize(FAISS_TEXT_INDEX_PATH) / (1024 * 1024), 2),
        "build_seconds": elapsed,
    }
    INDEX_META_PATH.write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Index] Hoàn tất! Đã index {len(records)} ảnh Văn hóa Việt Nam ({len(cats)} chủ đề) trong {elapsed}s.")
    return meta_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Viet-Cultural-VQA & build Dual CLIP + Multilingual FAISS indexes.")
    parser.add_argument("--max-images", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    download_and_build_viet_cultural(max_images=args.max_images, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
