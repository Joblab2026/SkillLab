# SkillLab AI求职技能分析助手
> 输入招聘JD，AI自动提炼岗位核心技能名词，用于秋招岗位解析。

## 项目功能
1. 解析招聘岗位描述，理解业务语义，输出标准化岗位技能
2. 批量评测脚本，对比人工标注，导出Excel，迭代Prompt
3. FastAPI封装HTTP接口，提供可视化调试页面

## 环境部署
```bash
# 创建虚拟环境
python -m venv venv
venv\Scripts\activate

# 安装全部依赖包
pip install -r requirements.txt