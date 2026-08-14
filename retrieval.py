from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

CHROMA_DB_DIR = "./chroma_jd_db"

embedding = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device":"cpu"}
)

db = Chroma(
    persist_directory=CHROMA_DB_DIR,
    embedding_function=embedding
)

# ----------------------1.向量语义召回：语义相似度检索----------------------
def recall_vector(query_text: str, top_k=3):
    docs = db.similarity_search(query_text, k=top_k)
    return docs

# ----------------------2.关键词召回：岗位名称关键词文本匹配【修复$or单条件报错】----------------------
def recall_keyword(query_text: str, top_k=3):
    # 只有单个匹配条件，不使用$or，直接写过滤条件
    condition = {"岗位名称": {"$contains": query_text}}
    raw = db.get(where=condition, limit=top_k)
    res = []
    for idx, page in enumerate(raw["documents"]):
        meta = raw["metadatas"][idx]
        res.append(Document(page_content=page, metadata=meta))
    return res

# ----------------------3.结构化召回：元数据双条件【岗位名称 + 城市】过滤----------------------
def recall_structured(target_city: str, target_job_name: str, top_k=3):
    """
    结构化召回：$and有2个条件，这里语法合法
    """
    where_filter = {
        "$and": [
            {"城市": target_city},
            {"岗位名称": {"$contains": target_job_name}}
        ]
    }
    raw = db.get(
        where=where_filter,
        limit=top_k
    )
    res = []
    for idx, page in enumerate(raw["documents"]):
        meta = raw["metadatas"][idx]
        res.append(Document(page_content=page, metadata=meta))
    return res

# ----------------------三路召回总入口函数----------------------
def recall_all(query_text: str, target_city="重庆", target_job_name="运营", top_k=3):
    r1 = recall_vector(query_text, top_k)
    r2 = recall_keyword(query_text, top_k)
    r3 = recall_structured(target_city, target_job_name, top_k)

    all_docs = r1 + r2 + r3
    seen = set()
    final = []
    for doc in all_docs:
        job_name = doc.metadata.get("岗位名称")
        if job_name not in seen:
            seen.add(job_name)
            final.append(doc)
    return final

if __name__ == "__main__":
    result_docs = recall_all("运营岗需要具备哪些工作技能", target_city="重庆", target_job_name="运营", top_k=3)
    print(f"\n====三路召回合并，一共拿到 {len(result_docs)} 条JD资料====")
    for idx, doc in enumerate(result_docs):
        print(f"\n【合并结果{idx+1}】")
        print("元数据：", doc.metadata)
        print("JD片段：", doc.page_content[:500])