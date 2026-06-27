from rag_core import load_pdf, split_text, build_index, retrieve
from llm import ask

def main():
    # 1. 加载 PDF
    pdf_path = input("请输入 PDF 文件路径：").strip()
    print("正在解析 PDF...")
    text = load_pdf(pdf_path)
    
    # 2. 切分文本
    chunks = split_text(text, chunk_size=1000, overlap=100)
    print(f"文档切分完成，共 {len(chunks)} 个文本块")
    
    # 3. 构建向量索引
    print("正在构建向量索引...")
    index, _ = build_index(chunks)
    print("索引构建完成！开始问答：\n")
    
    # 4. 循环问答
    while True:
        query = input("你的问题（输入 q 退出）：").strip()
        if query.lower() == "q":
            break
        
        # 检索相关片段
        relevant_chunks = retrieve(query, chunks, index, top_k=5)
        
        # 调用大模型生成回答
        answer = ask(query, relevant_chunks)
        print(f"\n回答：{answer}\n")
        print("-" * 50)

if __name__ == "__main__":
    main()
