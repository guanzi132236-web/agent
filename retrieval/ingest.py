from pathlib import Path
from setting import MILVUS_URI, COLLECTION_NAME
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pymilvus import MilvusClient
from retrieval.embeddings import create_embedding_model

def main():
    #文档下载
    data_dir = Path(__file__).resolve().parents[1] / "data"
    docs = []

    for path in sorted(data_dir.glob("*.txt")):
        file_docs = TextLoader(file_path=str(path),encoding="utf-8").load()
        docs.extend(file_docs)



    #建立分割器,进行分词
    spiltter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=50,
        separators=["\n\n","\n","。","!","?",";"," ",""]
    )

    chunks = spiltter.split_documents(docs)

    # for i,chunk in enumerate(chunks,start=1):
    #     print(f"第{i}块\n",chunk)


    if not chunks:
        raise ValueError("没有生成文本块,已经停止同步")

    print("切分后的块数",len(chunks))

    #嵌入模块
    embedding_model = create_embedding_model()

    texts = [chunk.page_content for chunk in chunks]
    vector = embedding_model.embed_documents(texts)

    print("文本块数",len(texts))
    print("向量条数",len(vector))
    print("第一条向量的维度",len(vector[0]))

    #给每个块准备一个milvus记录
    data = []
    for i ,chunk in enumerate(chunks):
        data.append(
            {
                "id": i,
                "vector": vector[i],
                "text": chunk.page_content,
                "source":chunk.metadata["source"],
            }
        )
    # data 已经准备好，先检查有没有待写入的记录
    if not data:
        raise  ValueError("没有生成任何数据,已停止同步")

    row = data[0]


    #连接到milvus
    client = MilvusClient(uri = MILVUS_URI)
    collection_name = COLLECTION_NAME

    if not client.has_collection(collection_name):
        client.create_collection(
            collection_name=collection_name,
            dimension = len(vector[0]),
            metric_type = "COSINE",
            enable_dynamic_field = True,
        )


    # 先写入本次生成的记录
    result = client.upsert(
        collection_name=collection_name,
        data = data)

    print("本次写入条数",result["upsert_count"])


    #删除超出本次编号范围的旧记录
    deleted = client.delete(
        collection_name=collection_name,
        filter= f"id>={len(data)}",
    )
    print("清理结果",deleted)


    #验证入库清理的结果
    get_results = client.query(
        collection_name = collection_name,
        filter= f"id>={len(data)}",
        output_fields=["id"],
        consistency_level="Strong"
    )
    print("残留记录",get_results)


if __name__ == "__main__":
    main()
