from retrieval.rerank import rerank as rank_documents


def rerank(query, document, top_k=3):
    return rank_documents(query, document, top_k)
