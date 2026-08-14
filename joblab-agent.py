import os
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, List
from openai import OpenAI
# 导入我们已经写好的三路召回函数
from retrieval import recall_all

# 加载密钥
load_dotenv()
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

# ========== 1.定义全局状态（流水线各个节点互相传递的数据容器） ==========
class AgentState(TypedDict):
    user_input: str                     # 用户输入：粘贴的JD或者问题
    intent_type: str                    # 节点1输出：意图类型：拆解岗位技能 / 求职规划
    jd_parsed: str                      # 节点2输出：从JD提取原始技能、学历、经验
    reference_docs: List                # 节点3输出：三路召回拿到的参考岗位文档
    checked_skill_result: str           # 节点4输出：经过5层校验之后的技能结果
    final_output: str                   # 节点5输出：最终整理好给用户看的回答


# ========== 节点1：工人1【意图判断】 ==========
def node_intent_detect(state: AgentState):
    prompt = f"""
任务：判断用户输入的意图，只二选一输出：
选项1：skill_parse（拆解岗位技能）
选项2：career_plan（求职规划）
只输出单词，不要多余文字
用户输入：{state['user_input']}
"""
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role":"user","content":prompt}],
        temperature=0
    )
    intent = resp.choices[0].message.content.strip()
    return {"intent_type": intent}


# ========== 节点2：工人2【解读JD，提取岗位原始要求】 ==========
def node_parse_jd(state: AgentState):
    prompt = f"""
阅读下面招聘JD，提取：岗位需要技能、学历要求、经验要求，简明输出。
用户输入内容：{state['user_input']}
"""
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role":"user","content":prompt}],
        temperature=0.1
    )
    parsed = resp.choices[0].message.content.strip()
    return {"jd_parsed": parsed}


# ========== 节点3：工人3【查资料，调用我们写好的三路召回】 ==========
def node_retrieve_docs(state: AgentState):
    # 直接复用retrieval.py写好的recall_all三路召回
    docs = recall_all(query_text=state["user_input"], target_city="重庆", target_job_name="运营")
    return {"reference_docs": docs}


# ========== 节点4：工人4【5层校验，防止AI幻觉胡说】 ==========
def node_five_layer_check(state: AgentState):
    # 把召回回来的参考JD拼接文本
    ref_text = ""
    for i, doc in enumerate(state["reference_docs"]):
        ref_text += f"\n【参考岗位{i+1}】\n{doc.page_content}"

    prompt = f"""
执行下面5条校验规则，严格执行，不能编造不存在信息：
①删除重复岗位信息
②输出的所有技能，必须来自参考资料库，资料库没有就直接删掉
③自我复核：每一条技能，必须在招聘原文/参考JD里面找到依据，无依据直接删除
④清理乱码、特殊符号
⑤输出每一项技能，标记来自哪一段原文片段

原始JD解析结果：
{state['jd_parsed']}

参考岗位资料库：
{ref_text}

输出经过校验后的技能清单。
"""
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role":"user","content":prompt}],
        temperature=0
    )
    checked_res = resp.choices[0].message.content.strip()
    return {"checked_skill_result": checked_res}


# ========== 节点5：工人5【整理输出，格式化最终回答】 ==========
def node_format_output(state: AgentState):
    prompt = f"""
把下面校验完成的技能结果整理为清晰格式，输出三块内容：
1.岗位核心技能
2.加分能力
3.求职准备学习建议

校验后的原始内容：
{state['checked_skill_result']}
"""
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role":"user","content":prompt}],
        temperature=0.1
    )
    final = resp.choices[0].message.content.strip()
    return {"final_output": final}


# ========== 搭建LangGraph流水线图，串起5个工人节点 ==========
builder = StateGraph(AgentState)

# 添加全部5个节点
builder.add_node("intent_detect", node_intent_detect)
builder.add_node("parse_jd", node_parse_jd)
builder.add_node("retrieve_docs", node_retrieve_docs)
builder.add_node("five_layer_check", node_five_layer_check)
builder.add_node("format_output", node_format_output)

# 设置流水线流转顺序：开始→1→2→3→4→5→结束
builder.add_edge(START, "intent_detect")
builder.add_edge("intent_detect", "parse_jd")
builder.add_edge("parse_jd", "retrieve_docs")
builder.add_edge("retrieve_docs", "five_layer_check")
builder.add_edge("five_layer_check", "format_output")
builder.add_edge("format_output", END)

# 编译图
graph = builder.compile()


# ========== 测试入口 ==========
if __name__ == "__main__":
    user_input_text = """
招聘：重庆运营岗，负责店铺内容运营，需要熟练Excel，会数据分析，有内容策划能力。
"""
    init_state = {"user_input": user_input_text}
    result = graph.invoke(init_state)
    print("===========最终输出结果===========")
    print(result["final_output"])