from functools import cache

from pymilvus import MilvusClient
from requests import RequestException

from knowledge_graph.plans import search_plans
from setting import MILVUS_URI
from retrieval.embeddings import create_embedding_model
from retrieval.hybrid_search import expand_context, format_blocks, hybrid_search


# 第一次需要文本检索时才加载模型和客户端，后续查询复用这两个对象。
@cache
def text_resources():
    return MilvusClient(uri=MILVUS_URI, timeout=5), create_embedding_model()


def retrieve(query, strategy):
    evidence = []
    if strategy in ("graph", "combined"):
        try:
            facts = search_plans(query)
            if facts:
                evidence.append("[套餐图谱 · knowledge.txt]\n" + facts)
        except (RuntimeError, RequestException) as error:
            print("图谱不可用，回退文本检索", type(error).__name__)

    # hybrid 和 combined 都查文本。graph 仅在图谱没有返回资料时补查文本。
    if strategy != "graph" or not evidence:
        client, embedding = text_resources()
        ranked = hybrid_search(query, client, embedding)
        blocks = format_blocks(expand_context(ranked, client))
        if blocks:
            evidence.append(blocks)
    return "\n\n".join(evidence) or "未检索到资料，请说明无法确认。"

if __name__ == "__main__":
    query = "标准版和专业版有什么区别？？？"
    strategy = "combined"

    result = retrieve(query, strategy)

    print(result)
