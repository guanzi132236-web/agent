from pathlib import Path

import jieba
from rank_bm25 import BM25Okapi

from setting import COLLECTION_NAME
from .rerank import rerank


def hybrid_search(query, client, embedding_model):
    # 小型演示库全量读取，兼容原来没有 chunk_index 的记录。
    rows = []
    while True:
        page = client.query(collection_name=COLLECTION_NAME, filter="",
                            output_fields=["id", "text", "source"],
                            limit=1000, offset=len(rows), consistency_level="Strong")
        rows.extend(page)
        if len(page) < 1000:
            break
    if not rows:
        return []

    tokens = [jieba.lcut(row["text"].lower()) for row in rows]
    bm25 = BM25Okapi(tokens)
    hits = bm25.get_top_n(jieba.lcut(query.lower()), rows, n=5)
    vector_hits = client.search(collection_name=COLLECTION_NAME,
                                data=[embedding_model.embed_query(query)],
                                limit=5, consistency_level="Strong")[0]

    # RRF 按块 ID 累加两路排名分数，排名从 1 开始。
    scores = {}
    by_id = {row["id"]: row for row in rows}
    for ranking in (hits, vector_hits):
        for rank, hit in enumerate(ranking, start=1):
            key = hit["id"]
            if key in by_id:
                scores[key] = scores.get(key, 0) + 1 / (60 + rank)

    candidates = sorted(scores, key=scores.get, reverse=True)[:5]
    # 先用 RRF 选出候选，再让交叉编码器逐对比较问题与正文。
    ranked = rerank(query, [by_id[key] for key in candidates], top_k=3)
    print("RRF", candidates, "→ 精排", [row["id"] for row in ranked])
    return ranked


def expand_context(ranked, client):
    """只为首条命中补前后相邻块。入库按文件连续编号。"""
    if not ranked or not ranked[0].get("source"):
        return ranked
    first = ranked[0]
    seen = {row["id"] for row in ranked}
    ids = [key for key in (first["id"] - 1, first["id"] + 1)
           if key >= 0 and key not in seen]
    if not ids:
        return ranked
    neighbors = client.get(collection_name=COLLECTION_NAME, ids=ids,
                           output_fields=["id", "text", "source"])
    return ranked + [row for row in neighbors if row.get("source") == first["source"]]


def format_blocks(rows):
    blocks = []
    for row in rows:
        source = Path(row.get("source") or "知识库").name
        blocks.append(f"[{source} #{row['id']}]\n{row['text']}")
    return "\n\n".join(blocks)
