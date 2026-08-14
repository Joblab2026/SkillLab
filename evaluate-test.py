import os
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

# 读取.env密钥配置
load_dotenv()
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)


def your_agent_get_skill(jd_text):
    """输入JD文本，调用Deepseek，返回提取到的技能列表"""
    prompt = f"""
你是岗位技能提取助手。阅读下面的岗位JD，只提取岗位需要的工具、业务能力、软技能。
要求：
1.只输出纯技能，不要学历、毕业时间、专业这些门槛条件
2.输出为逗号隔开的中文技能词组，不要解释、不要标题、不要换行
JD：
{jd_text}
"""
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1
    )
    content = resp.choices[0].message.content.strip()
    skill_list = [s.strip() for s in content.split(",") if s.strip()]
    return skill_list


def calc_score(ai_output_skill_list, standard_skill_list):
    """计算单条样本得分 0~1"""
    hit = 0
    wrong = 0
    for skill in ai_output_skill_list:
        if skill in standard_skill_list:
            hit += 1
        else:
            wrong += 1

    total_std = len(standard_skill_list)
    if total_std == 0:
        return 0.0
    score = hit / total_std
    # 幻觉扣分
    score = max(0, score - wrong * 0.5)
    return round(score, 2)


if __name__ == "__main__":
    test_df = pd.read_excel("test_jd.xlsx")
    avg_score_list = []

    for idx, row in test_df.iterrows():
        # 拼接岗位职责+岗位要求作为完整JD
        jd_text = str(row["岗位职责"]) + str(row["岗位要求"])
        # 读取人工标注标准答案
        std_text = str(row["人工标注技能"])
        standard_skills = [s.strip() for s in std_text.split(",") if s.strip()]

        # 调用大模型提取技能
        ai_skills = your_agent_get_skill(jd_text)

        score = calc_score(ai_skills, standard_skills)
        avg_score_list.append(score)

        print(f"====样本{idx+1}====")
        print(f"JD片段：{jd_text[:80]}...")
        print(f"标准答案：{standard_skills}")
        print(f"AI识别技能：{ai_skills}")
        print(f"本条得分：{score}\n")

    if len(avg_score_list) > 0:
        avg = round(sum(avg_score_list)/len(avg_score_list), 2)
        print(f"====整体评测完成，全部样本平均得分：{avg} ====")