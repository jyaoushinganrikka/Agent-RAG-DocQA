import re
from openai import OpenAI
from rag_core import retrieve
from web_search import search_web

client = OpenAI(
    api_key="DEEPSEEK_API_KEY",
    base_url="https://api.deepseek.com"
)

# 升级版裁判 Prompt：增强对时效性和内容不相关片段的防御力
JUDGE_SYSTEM_PROMPT = """你是一个极其冷酷、严谨的文档内容审核员。你需要判断给定的【本地文档参考片段】中，是否真正包含了能够回答【用户问题】的**直接、确定性的事实答案**。

【铁律约束】：
1. 如果用户提问的是【实时时效性问题】（如今天/明天的热搜、天气、新闻、股票等），而本地文档明显是静态的历史/文学内容（如《三国演义》），无论文档里有没有出现相关的单个字（如“雨”），必须立刻判定为 [NO]。
2. 只有当参考片段里明确写出了能够回答用户提问的具体人名、事件、数字或结论时，才能返回 [YES]。
3. 只要存在任何一丝模棱两可、或者需要大模型自己脑补的情况，一律判定为 [NO]。

请仔细阅读参考片段后，只回复下面两个词之一：
- [YES] : 确认包含直接答案。
- [NO] : 片段不相关、无法回答、或属于时效性未知常识。

请不要输出任何其他解释或废话。"""

def run_agent(query: str, chunks: list[str], index, top_k: int = 4, status_callback=None) -> str:
    """
    符合工业界常理的弹性降级 Agent：本地优先 -> 自动联网 -> 兜底回答
    """
    
    # ==== 阶段 1: 优先进行本地 PDF 检索 ====
    if status_callback: 
        status_callback("🔍 [第一阶段·本地检索]: 遵循本地优先原则，正在检索上传的 PDF 文档...")
    
    local_chunks = retrieve(query, chunks, index, top_k)
    local_context = "\n\n".join(local_chunks)
    
    # ==== 阶段 2: 让大模型评估本地检索的内容够不够答 ====
    if status_callback: 
        status_callback("🧠 [大模型评估]: 正在分析本地文档匹配度...")
        
    try:
        judge_response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": f"【本地文档参考片段】:\n{local_context}\n\n【用户问题】: {query}"}
            ],
            temperature=0.0 # 极低随机性，保证判定准确
        )
        judge_result = judge_response.choices[0].message.content.strip()
    except Exception as e:
        judge_result = "[YES]" # 如果判定接口挂了，默认相信本地，防止崩掉
        
    final_context = local_context
    source_type = "本地知识库 RAG"

    # ==== 阶段 3: 本地查不到，启动自动化降级（出海联网搜索） ====
    if "[NO]" in judge_result:
        if status_callback: 
            status_callback("⚠️ [触发弹性降级]: 检测到本地 PDF 中无相关内容！自动激活第二阶段互联网全网搜索...")
            status_callback(f"🌐 [Agent 行动]: 正在通过搜索引擎检索: '{query}'...")
            
        web_chunks = search_web(query)
        final_context = "\n\n".join(web_chunks)
        source_type = "互联网实时搜索"
    else:
        if status_callback: 
            status_callback("✅ [评估通过]: 本地文档命中相关核心意图，放弃网络搜索，保护数据隐私并节省 Token 开销。")

    # ==== 阶段 4: 结合最终定位到的最准确上下文，生成回答 ====
    if status_callback: 
        status_callback(f"🏁 [Agent 观察]: 数据源已锁定为 [{source_type}]。正在整理最终标准回答...")

    final_prompt = f"""请根据以下通过 [{source_type}] 获取到的参考内容，详细、准确地回答用户的问题。如果内容中确实不包含相关信息，请如实说明。

[参考内容]:
{final_context}

[用户问题]: {query}

请直接输出你的最终回答："""

    try:
        final_response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "你是一个专业的问答助手，请基于给定的参考内容进行回答。"},
                {"role": "user", "content": final_prompt}
            ],
            temperature=0.6
        )
        return final_response.choices[0].message.content
    except Exception as e:
        return f"生成最终答案时发生异常: {str(e)}"
