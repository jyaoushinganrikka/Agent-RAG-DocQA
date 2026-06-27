import fitz  # PyMuPDF
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# 加载 embedding 模型
model = SentenceTransformer("all-MiniLM-L6-v2")

def load_pdf(pdf_path: str) -> str:
    """提取 PDF 全文"""
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def split_text(text: str, chunk_size=1000, overlap=100) -> list[str]:
    """
    将长文本切分成小块
    overlap 是相邻块之间的重叠字符数，避免关键信息被切断
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def build_index(chunks: list[str]):
    """
    将文本块向量化，并构建 FAISS 索引
    FAISS 是 Meta 开源的高效向量检索库
    """
    embeddings = model.encode(chunks, show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")
    
    dim = embeddings.shape[1]  # 向量维度（MiniLM 是 384 维）
    index = faiss.IndexFlatL2(dim)  # L2 距离（欧氏距离）
    index.add(embeddings)
    
    return index, embeddings

def retrieve(query: str, chunks: list[str], index, top_k=3) -> list[str]:
    """
    检索与问题最相关的 top_k 个文本块
    """
    query_vec = model.encode([query]).astype("float32")
    distances, indices = index.search(query_vec, top_k)
    return [chunks[i] for i in indices[0]]
