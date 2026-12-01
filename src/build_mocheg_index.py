"""Download MOCHEG Visual News dataset (vcmt794/mocheg-train) and build CLIP + FAISS indexes.

Replaces the old COCO knowledge base with ~2,000 real Visual News & Fact-Checking
images from Hugging Face (`vcmt794/mocheg-train`), preserving rich news metadata
(claim, verdict label, ruling outline, text evidence, Snopes source URL) and building:
  - `data/metadata.json`
  - `artifacts/clip_embeddings.npy` + `artifacts/faiss.index` (visual CLIP embeddings)
  - `artifacts/clip_text_embeddings.npy` + `artifacts/faiss_text.index` (news metadata CLIP text embeddings)
  - `artifacts/index_meta.json`
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from PIL import Image
import requests
import torch
from huggingface_hub import hf_hub_download
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

from src.config import (
    ARTIFACTS_DIR,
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
    PROJECT_ROOT,
    TEXT_EMBEDDINGS_PATH,
    ensure_dirs,
)

REPO_ID = "vcmt794/mocheg-train"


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


def _normalize_label(label: str) -> str:
    low = (label or "").strip().lower()
    if "support" in low:
        return "supported"
    if "refut" in low:
        return "refuted"
    if "nei" in low or "not enough" in low:
        return "NEI"
    return low or "unknown"


def _build_filename_to_claim_map(train_json_path: Path) -> dict[str, dict[str, Any]]:
    raw = json.loads(train_json_path.read_text(encoding="utf-8"))
    mapping: dict[str, dict[str, Any]] = {}
    for row in raw:
        imgs = row.get("image") or []
        if isinstance(imgs, str):
            imgs = [imgs]
        claim_text = _clean_text(str(row.get("claim", "")), max_chars=280)
        label = _normalize_label(str(row.get("label", "")))
        ruling = _clean_text(str(row.get("ruling_outline", "")), max_chars=320)
        text_ev_raw = row.get("text_evidence") or []
        if isinstance(text_ev_raw, str):
            text_ev_list = [_clean_text(text_ev_raw, max_chars=320)] if text_ev_raw.strip() else []
        else:
            text_ev_list = [_clean_text(str(t), max_chars=300) for t in text_ev_raw[:2] if str(t).strip()]
        snopes_url = str(row.get("snopes_url", "") or "").strip()
        claim_id = str(row.get("claim_id", "") or "").strip()

        for im in imgs:
            if not im:
                continue
            fname = Path(str(im)).name
            if fname not in mapping:
                mapping[fname] = {
                    "claim_id": claim_id,
                    "claim": claim_text,
                    "label": label,
                    "ruling_outline": ruling,
                    "text_evidence": text_ev_list,
                    "snopes_url": snopes_url,
                }
    return mapping


def _list_matched_repo_files(shards: list[str], claim_map: dict[str, Any], limit: int) -> list[str]:
    """List up to `limit` image paths that have matching claim metadata in train.json."""
    from huggingface_hub import HfApi

    api = HfApi()
    selected: list[str] = []
    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    for shard in shards:
        prefix = f"images/{shard}/"
        for entry in api.list_repo_tree(repo_id=REPO_ID, path_in_repo=f"images/{shard}", repo_type="dataset"):
            p = getattr(entry, "path", "")
            if p.startswith(prefix) and Path(p).suffix.lower() in valid_exts:
                if Path(p).name in claim_map:
                    selected.append(p)
                    if len(selected) >= limit:
                        return selected
    return selected


def download_and_build_mocheg(
    shards: list[str] | None = None,
    batch_size: int = 64,
    max_images: int = 1200,
) -> dict[str, Any]:
    shards = shards or ["000", "001", "002", "003", "004", "005"]
    ensure_dirs()

    raw_dir = DATA_DIR / "mocheg_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    train_json_path = raw_dir / "train.json"
    if not train_json_path.exists():
        print(f"[MOCHEG] Đang tải train.json từ {REPO_ID}...")
        hf_hub_download(
            repo_id=REPO_ID,
            filename="train.json",
            repo_type="dataset",
            local_dir=str(raw_dir),
        )

    print("[MOCHEG] Đang đọc metadata tin tức từ train.json...")
    claim_map = _build_filename_to_claim_map(train_json_path)

    target_fetch = int(max_images * 1.05) if max_images else 1200
    print(f"[MOCHEG] Đang tìm tối đa {target_fetch} ảnh khớp claim trong shard {shards} từ {REPO_ID}...")
    matched_repo_paths = _list_matched_repo_files(shards=shards, claim_map=claim_map, limit=target_fetch)
    print(f"[MOCHEG] Tìm thấy {len(matched_repo_paths)} ảnh khớp claim. Bắt đầu tải song song (16 luồng)...")

    def _download_one(repo_rel_path: str) -> Path | None:
        local_target = DATA_DIR / repo_rel_path
        if local_target.exists() and local_target.stat().st_size > 0:
            return local_target
        try:
            out = hf_hub_download(
                repo_id=REPO_ID,
                filename=repo_rel_path,
                repo_type="dataset",
                local_dir=str(DATA_DIR),
            )
            return Path(out)
        except Exception:
            return None

    image_paths: list[Path] = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = [pool.submit(_download_one, rp) for rp in matched_repo_paths]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading MOCHEG images"):
            res = fut.result()
            if res is not None:
                image_paths.append(res)
    image_paths.sort()

    records: list[dict[str, Any]] = []
    valid_pil_paths: list[Path] = []
    skipped = 0

    for p in tqdm(image_paths, desc="Validating MOCHEG images"):
        meta = claim_map.get(p.name)
        if not meta or not meta.get("claim"):
            skipped += 1
            continue
        try:
            with Image.open(p) as im:
                im.convert("RGB")
        except Exception:
            skipped += 1
            continue

        img_id = len(records) + 1
        rel_path = p.relative_to(PROJECT_ROOT).as_posix()
        claim = meta["claim"]
        label = meta["label"]
        ruling = meta["ruling_outline"]
        ev_snippet = meta["text_evidence"][0] if meta["text_evidence"] else ruling
        summary_caption = f"News Claim: {claim}"
        if ev_snippet:
            summary_caption += f" | Evidence: {_clean_text(ev_snippet, 180)}"

        records.append(
            {
                "image_id": img_id,
                "claim_id": meta["claim_id"],
                "file_name": p.name,
                "file_path": rel_path,
                "source": f"MOCHEG-Snopes#claim-{meta['claim_id']}",
                "snopes_url": meta["snopes_url"],
                "claim": claim,
                "label": label,
                "ruling_outline": ruling,
                "text_evidence": meta["text_evidence"],
                "captions": [summary_caption],
                "categories": ["visual-news", label],
                "topics": ["visual-news", "fact-checking", label],
            }
        )
        valid_pil_paths.append(p)
        if max_images and len(records) >= max_images:
            break

    print(f"[MOCHEG] Hợp lệ: {len(records)} ảnh có metadata tin tức (bỏ qua {skipped} ảnh lỗi/không có claim).")
    METADATA_PATH.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    # Encode CLIP Image + News-Metadata Text Embeddings
    print(f"[Index] Đang nạp CLIP ({CLIP_MODEL_ID}) trên {DEVICE.upper()} để tạo vector embedding...")
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
    model = CLIPModel.from_pretrained(CLIP_MODEL_ID, torch_dtype=DTYPE).to(DEVICE)
    model.eval()

    img_embs: list[np.ndarray] = []
    txt_embs: list[np.ndarray] = []

    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in tqdm(range(0, len(records), batch_size), desc="Encoding CLIP Visual + News Text"):
            batch_recs = records[start : start + batch_size]
            batch_paths = valid_pil_paths[start : start + batch_size]

            pil_batch: list[Image.Image] = []
            text_batch: list[str] = []
            for rec, p in zip(batch_recs, batch_paths):
                with Image.open(p) as im:
                    rgb = im.convert("RGB")
                    rgb.thumbnail((384, 384), Image.Resampling.BICUBIC)
                    pil_batch.append(rgb.copy())
                text_batch.append(f"{rec['claim']} {rec['ruling_outline'][:120]}".strip())

            img_inputs = processor(images=pil_batch, return_tensors="pt")
            img_inputs = {
                k: (v.to(device=DEVICE, dtype=DTYPE) if v.is_floating_point() else v.to(DEVICE))
                for k, v in img_inputs.items()
            }
            im_f = _extract_tensor(model.get_image_features(**img_inputs)).float()
            im_f = im_f / torch.linalg.norm(im_f, dim=-1, keepdim=True).clamp(min=1e-12)
            img_embs.append(im_f.cpu().numpy().astype(np.float32))

            txt_inputs = processor(
                text=text_batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            )
            txt_inputs = {k: v.to(DEVICE) for k, v in txt_inputs.items()}
            tx_f = _extract_tensor(model.get_text_features(**txt_inputs)).float()
            tx_f = tx_f / torch.linalg.norm(tx_f, dim=-1, keepdim=True).clamp(min=1e-12)
            txt_embs.append(tx_f.cpu().numpy().astype(np.float32))

    img_matrix = np.ascontiguousarray(np.vstack(img_embs), dtype=np.float32)
    txt_matrix = np.ascontiguousarray(np.vstack(txt_embs), dtype=np.float32)
    dim = img_matrix.shape[1]

    np.save(EMBEDDINGS_PATH, img_matrix)
    np.save(TEXT_EMBEDDINGS_PATH, txt_matrix)

    vis_index = faiss.IndexFlatIP(dim)
    vis_index.add(img_matrix)
    faiss.write_index(vis_index, str(FAISS_INDEX_PATH))

    txt_index = faiss.IndexFlatIP(dim)
    txt_index.add(txt_matrix)
    faiss.write_index(txt_index, str(FAISS_TEXT_INDEX_PATH))

    elapsed = round(time.perf_counter() - t0, 2)
    meta_out = {
        "dataset": REPO_ID,
        "domain": "Visual News & Multimodal Fact-Checking (MOCHEG)",
        "shards": shards,
        "num_indexed": len(records),
        "embedding_dim": dim,
        "clip_model": CLIP_MODEL_ID,
        "faiss_disk_mb": round(os.path.getsize(FAISS_INDEX_PATH) / (1024 * 1024), 2),
        "faiss_text_disk_mb": round(os.path.getsize(FAISS_TEXT_INDEX_PATH) / (1024 * 1024), 2),
        "build_seconds": elapsed,
    }
    INDEX_META_PATH.write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Index] Hoàn tất! Đã index {len(records)} ảnh MOCHEG trong {elapsed}s -> {FAISS_INDEX_PATH}")
    return meta_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MOCHEG Visual News & build CLIP+FAISS indexes.")
    parser.add_argument("--shards", nargs="+", default=["000", "001", "002", "003", "004", "005"], help="Image shards to sample from (000..015).")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-images", type=int, default=1200, help="Max valid Visual News images to index (>=1000).")
    args = parser.parse_args()
    download_and_build_mocheg(shards=args.shards, batch_size=args.batch_size, max_images=args.max_images)


if __name__ == "__main__":
    main()
