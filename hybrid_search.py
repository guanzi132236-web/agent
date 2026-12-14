from retrieval.hybrid_search import hybrid_search
from setting import MILVUS_URI
from pymilvus import MilvusClient
from retrieval.embeddings import create_embedding_model

if __name__ == "__main__":
    client = MilvusClient(MILVUS_URI)
    embedding_model = create_embedding_model()

    results = hybrid_search("基础版 OCR 有多少额度？",client,embedding_model)

    for row in results:
        print(row["id"], row["rerank_score"])
        print(row["text"])
