"""套餐图谱。使用 Neo4j 5 的 HTTP 事务接口，连接本地客服知识库。"""
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
URL = "http://127.0.0.1:7474/db/neo4j/tx/commit"


def execute(statement, **params):
    # **params 将关键字参数收进字典，供 Cypher 中的 $plans、$query 等占位符使用。
    password = os.getenv("NEO4J_PASSWORD")
    if not password:
        raise RuntimeError("未配置 NEO4J_PASSWORD")
    response = requests.post(URL, auth=(os.getenv("NEO4J_USER", "neo4j"), password),
                             json={"statements": [{"statement": statement, "parameters": params}]},
                             timeout=(2, 5))
    response.raise_for_status()
    # HTTP 请求成功后，还要检查 Neo4j 返回的语句执行错误。
    payload = response.json()
    if payload["errors"]:
        raise RuntimeError(payload["errors"][0]["code"])
    return [item["row"] for item in payload["results"][0]["data"]]


def seed():
    # 依据 data/knowledge.txt 的演示套餐。MERGE 允许重复执行。
    plans = [
        ["免费版", "0 元/月", "不支持", "不支持", "10 MB"],
        ["标准版", "39 元/月", "200 页/月", "不支持", "30 MB"],
        ["专业版", "89 元/月", "2000 页/月", "20 次/月", "100 MB"],
        ["企业版", "按席位或合同报价", "以合同为准", "以合同为准", "以合同为准"],
    ]
    return execute("""
    UNWIND $plans AS row
    MERGE (p:XZPlan {name:row[0]})
    SET p.price = row[1]
    // row 的前两列是套餐名和价格，后面三列依次对应 features 的下标 0、1、2。
    FOREACH (i IN [2,3,4] |
        MERGE (f:XZFeature {name:$features[i-2]})
        MERGE (p)-[r:XZ_LIMIT]->(f)
        SET r.value = row[i])
    WITH p WHERE p.name = '标准版'
    MERGE (a:XZAlias {name:'基础版'})
    MERGE (a)-[:XZ_ALIAS_OF]->(p)
    RETURN p.name
    """, plans=plans, features=["OCR", "深度研究", "单文件上限"])


def search_plans(query):
    rows = execute("""
    MATCH (p:XZPlan)-[r:XZ_LIMIT]->(f:XZFeature)
    // 没有旧称的套餐也要保留。先按套餐和别名聚合功能，再汇总所有套餐。
    OPTIONAL MATCH (a:XZAlias)-[:XZ_ALIAS_OF]->(p)
    WITH p, a, collect(f.name + ' ' + r.value) AS limits
    WITH collect({name:p.name, alias:a.name, price:p.price, limits:limits}) AS plans
    WITH plans, [x IN plans WHERE $query CONTAINS x.name OR
         (x.alias IS NOT NULL AND $query CONTAINS x.alias)] AS matched
    // 未命中具体名称时返回全部套餐，便于回答“哪些套餐支持 OCR”。
    UNWIND CASE WHEN size(matched)=0 THEN plans ELSE matched END AS item
    RETURN item.name, item.alias, item.price, item.limits ORDER BY item.name
    """, query=query)
    lines = []
    for name, alias, price, limits in rows:
        title = f"{name}（旧称{alias}）" if alias else name
        lines.append("，".join([title, price, *limits]))
    return "\n".join(lines)


if __name__ == "__main__":
    seed()
    print(search_plans("基础版 OCR"))
