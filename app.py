from agent_core import run_agent
import streamlit as st
import fitz
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from openai import OpenAI

st.set_page_config(
    page_title="PDF 智能问答系统",
    page_icon="🤖",
    layout="wide"
)

st.markdown("""
<style>
    /* 1. 强制解除 Streamlit 根容器和主区块的溢出隐藏，允许浏览器原生滚动条 */
    html, body, [data-testid="stAppViewContainer"], .main, .block-container {
        overflow-y: auto !important;
        height: auto !important;
    }
    
    /* 2. 调整主内容区域的内边距，防止底部输入框遮挡内容 */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 10rem !important; /* 留出足够底部空间 */
        max-width: 95%;
    }
    
    /* 3. 让聊天消息区域自适应高度，跟随整页一起滚动，不再限制内部高度 */
    [data-testid="stChatMessageContainer"] {
        overflow-y: visible !important;
        height: auto !important;
        max-height: none !important;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def load_client():
    return OpenAI(
        api_key="DEEPSEEK_API_KEY",
        base_url="https://api.deepseek.com"
    )

model = load_model()
client = load_client()

def load_pdf(uploaded_file):
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text, len(doc)

def split_text(text, chunk_size=1000, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def build_index(chunks):
    embeddings = model.encode(chunks, show_progress_bar=False)
    embeddings = np.array(embeddings).astype("float32")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return index

def retrieve(query, chunks, index, top_k=5):
    query_vec = model.encode([query]).astype("float32")
    distances, indices = index.search(query_vec, top_k)
    return [chunks[i] for i in indices[0]]

def ask_llm(query, context_chunks):
    context = "\n\n".join(context_chunks)
    prompt = f"""请根据以下参考内容回答问题。如果参考内容中没有相关信息，请如实说明。

参考内容：
{context}

问题：{query}"""
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": "你是一个专业的文档问答助手。"},
            {"role": "user", "content": prompt}
        ]
    )
    return response.choices[0].message.content

# ========== 界面 ==========

st.title("🤖 PDF 智能问答系统")
st.caption("基于 RAG（检索增强生成）技术 · FAISS · DeepSeek API")

col_left, col_right = st.columns([1, 2])

with col_left:
    st.subheader("📄 文档上传")
    uploaded_file = st.file_uploader("上传 PDF 文件", type="pdf")
    top_k = st.slider("检索文本块数量 top-k", min_value=1, max_value=8, value=5)

    if uploaded_file:
        with st.spinner("正在解析 PDF..."):
            text, page_count = load_pdf(uploaded_file)
            chunks = split_text(text)
        with st.spinner("正在构建向量索引..."):
            index = build_index(chunks)

        st.success("✅ 文档加载成功！")
        c1, c2 = st.columns(2)
        c1.metric("页数", page_count)
        c2.metric("文本块", len(chunks))

        st.session_state["chunks"] = chunks
        st.session_state["index"] = index

    # 清空对话按钮
    if st.button("🗑️ 清空对话"):
        st.session_state["messages"] = [
            {"role": "assistant", "content": "对话已清空，请继续提问！"}
        ]
        st.rerun()

with col_right:
    st.subheader("💬 问答对话")

    if "messages" not in st.session_state:
        st.session_state["messages"] = [
            {"role": "assistant", "content": "你好！请先上传 PDF 文档，然后输入问题，我会根据文档内容回答你。"}
        ]

# 输入框放在上方
    user_input = st.chat_input("输入你的问题...")

    if user_input:
        if "chunks" not in st.session_state:
            st.warning("⚠️ 请先上传 PDF 文件！")
        else:
            # 1. 先把用户发送的消息加到历史记录里
            st.session_state["messages"].append({"role": "user", "content": user_input})
            
            # 2. 启动 Agent 状态机
            with st.status("🔮 Agent 正在思考与调度工具...", expanded=True) as status_container:
                def update_status(text):
                    st.write(text)
                
                # 调用agent 核心
                answer = run_agent(
                    query=user_input,
                    chunks=st.session_state["chunks"],
                    index=st.session_state["index"],
                    top_k=top_k,
                    status_callback=update_status
                )
                status_container.update(label="✅ 思考与工具调度完成！", state="complete", expanded=False)
                
            # 3. 把 Agent 生成的最终回答加到历史记录里
            st.session_state["messages"].append({"role": "assistant", "content": answer})

    # 聊天记录展示（最新的在最上面）
    for msg in reversed(st.session_state["messages"]):
        with st.chat_message(msg["role"]):
            st.write(msg["content"])


