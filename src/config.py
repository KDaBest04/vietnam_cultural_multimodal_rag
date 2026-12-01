"""Central configuration for Project 3: Grounded Multimodal RAG with Citations."""

from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Directories
DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Knowledge Base & Index Files
METADATA_PATH = DATA_DIR / "metadata.json"
EVAL_QUESTIONS_PATH = DATA_DIR / "rag_eval_questions.json"
EMBEDDINGS_PATH = ARTIFACTS_DIR / "clip_embeddings.npy"
TEXT_EMBEDDINGS_PATH = ARTIFACTS_DIR / "clip_text_embeddings.npy"
FAISS_INDEX_PATH = ARTIFACTS_DIR / "faiss.index"
FAISS_TEXT_INDEX_PATH = ARTIFACTS_DIR / "faiss_text.index"
INDEX_META_PATH = ARTIFACTS_DIR / "index_meta.json"

# Pretrained Models (tuned for 6GB+ NVIDIA GPUs like RTX 3060 Laptop)
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
MULTILINGUAL_TEXT_MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
BLIP_ITM_MODEL_ID = "Salesforce/blip-itm-base-coco"
BLIP_CAPTION_MODEL_ID = "Salesforce/blip-image-captioning-base"
BLIP_VQA_MODEL_ID = "Salesforce/blip-vqa-base"
GENERATOR_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
GENERATOR_LOAD_IN_4BIT = True

# Bonus Models (lightweight, high-accuracy)
TEXT_RERANKER_MODEL_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"
NLI_CONTRADICTION_MODEL_ID = "cross-encoder/nli-MiniLM2-L6-H768"

# Hardware Acceleration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
# T5 models can overflow in fp16; use bfloat16 on Ampere+ GPUs (RTX 30xx/40xx), else float32
T5_DTYPE = (
    torch.bfloat16
    if (DEVICE == "cuda" and torch.cuda.is_bf16_supported())
    else torch.float32
)

# Retrieval & Reranking Hyperparameters
BLIP_BATCH_SIZE = 24 if DEVICE == "cuda" else 8
DEFAULT_TOP_N_CANDIDATES = 15
DEFAULT_TOP_K_EVIDENCE = 4
DEFAULT_CLIP_WEIGHT = 0.30
DEFAULT_BLIP_WEIGHT = 0.70

# Evidence Context & Grounded Generation Hyperparameters
MAX_CONTEXT_CHARS = 3200
MAX_NEW_TOKENS = 110

# Abstention & Contradiction Thresholds (tuned for Viet-Cultural-VQA Multilingual RAG)
DEFAULT_MIN_BLIP_SCORE = 0.25
DEFAULT_MIN_CLIP_SCORE = 0.21
DEFAULT_MIN_NEWS_TEXT_SCORE = 0.42
DEFAULT_MIN_TEXT_RERANK_SCORE = 0.15
DEFAULT_CONTRADICTION_THRESHOLD = 0.85


def ensure_dirs() -> None:
    """Create all project directories if they do not exist."""
    for folder in (DATA_DIR, IMAGES_DIR, ARTIFACTS_DIR, REPORTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
