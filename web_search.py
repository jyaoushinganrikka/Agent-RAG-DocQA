from tavily import TavilyClient

try:
    tavily_client = TavilyClient(api_key="TavilyClient_API_KEY")
except Exception:
    tavily_client = None

def search_web(query: str, max_results: int = 3) -> list[str]:
    if not tavily_client:
        return ["【系统提示】网络搜索 API 未正确配置 Key。"]
    try:
        # 使用高级搜索深度（针对大模型优化）
        response = tavily_client.search(
            query=query, 
            max_results=max_results,
            search_depth="advanced"
        )
        
        results = response.get("results", [])
        if not results:
            return ["未检索到最新的互联网相关实时信息。"]
            
        chunks = []
        for res in results:
            title = res.get("title", "未知标题")
            snippet = res.get("content", "无内容摘要")
            chunks.append(f"【参考源】: {title}\n【实时内容】: {snippet}")
            
        return chunks
    except Exception as e:
        return [f"网络检索遭遇异常: {str(e)}"]
