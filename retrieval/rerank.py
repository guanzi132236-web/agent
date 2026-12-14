import os
from functools import cache
from pathlib import Path

from dotenv import load_dotenv
from sentence_transformers import CrossEncoder


@cache
def load_reranker():
    load_dotenv()
    default = Path(__file__).resolve().parent.parent / "models/bge-reranker-base"
    return CrossEncoder(os.getenv("RERANK_MODEL_PATH") or str(default),
                        device="cpu", local_files_only=True)


def rerank(query, documents, top_k=3):
    if not documents:
        return []
    pairs = [[query, doc["text"]] for doc in documents]
    scores = load_reranker().predict(pairs)
    # predict 按输入顺序打分。用 zip 逐条配对，保留原文、来源和块 ID。
    ranked = [{**doc, "rerank_score": float(score)}
              for doc, score in zip(documents, scores, strict=True)]
    ranked.sort(key=lambda doc: doc["rerank_score"], reverse=True)
    return ranked[:top_k]
