"""
MCP Tool: Hadith Search
Uses HF Inference API for embeddings (no local model download).
"""
import sys
from pathlib import Path
import pickle
import logging
from typing import Dict, Optional

sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent / "data"
RAG_AVAILABLE = False
rag_initialized = False

df = None
hadith_embeddings = None
bm25 = None
anchor_index = None
anchor_dict = None
unique_anchor_texts = None


def safe_get(row, col: str) -> str:
    """Robust getter for row (Series or dict)."""
    try:
        v = row.get(col, "") if hasattr(row, "get") else (row[col] if col in row else "")
        if v is None:
            return ""
        if isinstance(v, float):
            import math
            if math.isnan(v):
                return ""
        return str(v).strip()
    except Exception:
        return ""


def first_nonempty(row, cols: list) -> str:
    """Return first non-empty value from cols."""
    for c in cols:
        val = safe_get(row, c)
        if val:
            return val
    return ""


def short_preview(text: str, length: int = 300) -> str:
    """Short preview of text."""
    text = (text or "").strip()
    if len(text) <= length:
        return text
    return text[:length].rsplit(" ", 1)[0] + "..."


def initialize_rag():
    """Load hadith data and indices."""
    global df, hadith_embeddings, bm25, anchor_index, anchor_dict, unique_anchor_texts, rag_initialized
    if rag_initialized:
        return True
    try:
        import pandas as pd
        import numpy as np
        import faiss

        if not DATA_DIR.exists():
            logger.error(f"Data directory not found: {DATA_DIR}")
            return False

        df = pd.read_csv(DATA_DIR / "hadith.csv")
        try:
            hadith_embeddings = np.load(DATA_DIR / "hadith_embeddings.npy")
        except ValueError:
            hadith_embeddings = np.load(DATA_DIR / "hadith_embeddings.npy", allow_pickle=True)
        with open(DATA_DIR / "bm25.pkl", "rb") as f:
            bm25 = pickle.load(f)
        anchor_index = faiss.read_index(str(DATA_DIR / "faiss_anchor.index"))
        with open(DATA_DIR / "anchor_dict.pkl", "rb") as f:
            anchor_dict = pickle.load(f)
        with open(DATA_DIR / "unique_anchor_texts.pkl", "rb") as f:
            unique_anchor_texts = pickle.load(f)

        logger.info(f"Loaded hadith: {len(df)} rows, embeddings {hadith_embeddings.shape}")
        rag_initialized = True
        return True
    except Exception as e:
        logger.error(f"Failed to initialize hadith RAG: {e}", exc_info=True)
        return False


try:
    initialize_rag()
except Exception as e:
    logger.error(f"Hadith init error: {e}", exc_info=True)


async def search_hadith(query: str, top_k: int = 5) -> Dict:
    """MCP Tool: Search hadith by semantic + BM25 hybrid."""
    if not query or not str(query).strip():
        return {
            "hadiths": [],
            "error": "عَفْواً، السُّؤَالُ فَارِغٌ.",
        }
    if not rag_initialized:
        return {
            "hadiths": [],
            "error": "عَفْواً، خِدْمَةُ الْحَدِيثِ غَيْرُ مُتَاحَةٍ حَالِيَّاً.",
        }
    try:
        from retrieval import hybrid_search_fixed
        from utils import preprocess_query
        from hf_model import HFEmbeddingModel

        model = HFEmbeddingModel()
        results_df, debug = hybrid_search_fixed(
            query=query.strip(),
            df=df,
            bm25=bm25,
            preprocess_query=preprocess_query,
            model=model,
            hadith_embeddings=hadith_embeddings,
            anchor_index=anchor_index,
            anchor_dict=anchor_dict,
            unique_anchor_texts=unique_anchor_texts,
            top_k=int(top_k),
        )

        hadiths = []
        for rank, (_, row) in enumerate(results_df.iterrows(), start=1):
            title_candidates = ["isnad_text", "hadith_title", "title", "main_subj"]
            title_val = first_nonempty(row, title_candidates)
            if not title_val:
                title_val = short_preview(safe_get(row, "clean_text"), 60) or f"Hadith #{row.name if hasattr(row, 'name') else rank}"
            clean_text = safe_get(row, "clean_text")
            topic = safe_get(row, "main_subj")
            source_url = safe_get(row, "url")
            hadiths.append({
                "rank": rank,
                "title": title_val,
                "text": clean_text,
                "topic": topic,
                "source_url": source_url or "",
            })
        return {"hadiths": hadiths, "error": None}
    except Exception as e:
        logger.error(f"Hadith search error: {e}", exc_info=True)
        return {
            "hadiths": [],
            "error": f"عَفْواً، حَدَثَ خَطَأٌ: {str(e)[:100]}",
        }
