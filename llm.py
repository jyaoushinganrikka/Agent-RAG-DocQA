from openai import OpenAI

client = OpenAI(
    api_key="DEEPSEEK_API_KEY",
    base_url="https://api.deepseek.com"
)

def ask(query: str, context_chunks: list[str]) -> str:
    """
    把检索到的上下文 + 用户问题一起发给 DeepSeek
    """
    context = "\n\n".join(context_chunks)
    
    prompt = f"""请根据以下参考内容回答问题。如果参考内容中没有相关信息，请如实说明。

参考内容：
{context}

问题：{query}
"""
    
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": "你是一个专业的文档问答助手。"},
            {"role": "user", "content": prompt}
        ]
    )
    
    return response.choices[0].message.content
