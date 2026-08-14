import pandas as pd
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# ----------------配置----------------
EXCEL_PATH = "job.xlsx"
CHROMA_DB_DIR = "./chroma_jd_db"
TEST_EXCEL = "test_jd.xlsx"
KNOWLEDGE_NUM = 80   # 前80条进向量知识库
TEST_NUM = 10        # 后10条作为测试集

# 加载本地embedding模型
embedding = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device":"cpu"}
)

# 读取岗位Excel
df = pd.read_excel(EXCEL_PATH)
print(f"总JD条数：{len(df)}")

# 拆分知识库、测试集
df_knowledge = df.iloc[:KNOWLEDGE_NUM].copy()
df_test = df.iloc[KNOWLEDGE_NUM:KNOWLEDGE_NUM+TEST_NUM].copy()
print(f"存入向量库：{len(df_knowledge)} 条JD")
print(f"预留测试集：{len(df_test)} 条JD")

# 保存测试集Excel
df_test.to_excel(TEST_EXCEL, index=False)

# 组装文本：岗位职责 + 岗位要求
text_list = []
meta_list = []
for _,row in df_knowledge.iterrows():
    doc_text = f"岗位名称：{row['岗位名称']}\n城市：{row['城市']}\n岗位职责：{row['岗位职责']}\n岗位要求：{row['岗位要求']}"
    meta = {"岗位名称":row["岗位名称"], "城市":row["城市"]}
    text_list.append(doc_text)
    meta_list.append(meta)

# 写入Chroma向量数据库
db = Chroma.from_texts(
    texts=text_list,
    metadatas=meta_list,
    embedding=embedding,
    persist_directory=CHROMA_DB_DIR
)
print("✅向量库构建完成，文件夹：",CHROMA_DB_DIR)