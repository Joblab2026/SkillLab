import os
from dotenv import load_dotenv
from openai import OpenAI
from fastapi import FastAPI
from pydantic import BaseModel

load_dotenv()
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

app = FastAPI(title="SkillLab 岗位技能提取Agent")

class JdRequest(BaseModel):
    jd_text: str


def your_agent_get_skill(jd_text):
    prompt = f"""
阅读下面招聘JD，理解业务，输出岗位需要的技能名词。
规则：
1.不要直接摘抄原文短句，要总结成能力名词。
2.禁止动词短语，例如不要“门店对接”，输出“供应商管理”。
3.多个技能用英文逗号隔开，只输出结果，不要任何别的文字。

JD：{jd_text}
"""
    resp = client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1
    )
    content = resp.choices[0].message.content.strip()
    if not content:
        return []
    skill_list = [s.strip() for s in content.split(",") if s.strip()]
    return skill_list


@app.post("/extract_skill")
def extract_skill(req: JdRequest):
    skill_result = your_agent_get_skill(req.jd_text)
    return {"skills": skill_result}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)