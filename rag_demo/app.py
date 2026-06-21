"""
app.py
------
Streamlit 介面：Multivictor 公司知識庫問答機器人（RAG Demo）

執行方式：
    export ANTHROPIC_API_KEY="你的 API key"
    streamlit run app.py
"""

import os
import streamlit as st
import anthropic

from rag_core import load_and_chunk, RAGRetriever, generate_answer, RetrievedChunk

# ---------- 頁面設定 ----------

st.set_page_config(
    page_title="Multivictor 知識問答機器人",
    page_icon="🔌",
    layout="wide",
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "multivictor_knowledge.txt")

# ---------- 初始化（只在第一次載入時執行，避免每次互動都重算）----------

@st.cache_resource
def init_retriever():
    chunks = load_and_chunk(DATA_PATH)
    retriever = RAGRetriever(chunks)
    return retriever, chunks


retriever, all_chunks = init_retriever()

# ---------- 側邊欄 ----------

with st.sidebar:
    st.header("⚙️ 設定")

    api_key = st.text_input(
        "Anthropic API Key",
        type="password",
        value=os.environ.get("ANTHROPIC_API_KEY", ""),
        help="可從 https://console.anthropic.com 取得",
    )

    top_k = st.slider("檢索段落數 (top_k)", min_value=1, max_value=6, value=3)

    st.divider()
    st.subheader("📚 知識庫概況")
    st.write(f"共 **{len(all_chunks)}** 個文件段落")
    with st.expander("查看原始知識庫內容"):
        for i, c in enumerate(all_chunks):
            st.markdown(f"**段落 {i+1}**")
            st.text(c[:200] + ("..." if len(c) > 200 else ""))

# ---------- 主畫面 ----------

st.title("🔌 Multivictor 公司知識問答機器人")
st.caption("Retrieval-Augmented Generation (RAG) Demo — 人工智慧概論課程作業")

st.markdown(
    """
這是一個示範用的 RAG（檢索增強生成）系統。背後邏輯：

1. **檢索（Retrieval）**：使用者輸入問題後，系統用 TF-IDF 比對知識庫中的所有段落，
   找出與問題最相關的前 k 段。
2. **生成（Generation）**：把檢索到的段落當作「參考資料」，連同問題一起交給
   Claude API，要求它**只根據參考資料**回答，避免憑空捏造（幻覺）。
"""
)

st.divider()

example_questions = [
    "Multivictor 的交期保證是怎麼計算的？",
    "What certifications does Multivictor hold?",
    "公司的模具所有權歸屬是怎麼規定的？",
    "Multivictor 是哪一年成立的？由第幾代經營？",
]

st.write("💡 範例問題（點擊可直接帶入）：")
cols = st.columns(len(example_questions))
for col, q in zip(cols, example_questions):
    if col.button(q, use_container_width=True):
        st.session_state["question_input"] = q

question = st.text_input(
    "請輸入你的問題：",
    key="question_input",
    placeholder="例如：Multivictor 的銅價計算方式是什麼？",
)

ask_clicked = st.button("🔍 送出問題", type="primary")

if ask_clicked:
    if not api_key:
        st.error("請先在左側輸入 Anthropic API Key。")
    elif not question.strip():
        st.warning("請輸入問題內容。")
    else:
        with st.spinner("檢索相關文件段落中..."):
            retrieved = retriever.retrieve(question, top_k=top_k)

        col_left, col_right = st.columns([1, 1])

        with col_left:
            st.subheader("📖 檢索結果（Retrieval）")
            if not retrieved:
                st.info("找不到相關段落。")
            for i, r in enumerate(retrieved):
                with st.container(border=True):
                    st.markdown(f"**相似度分數：{r.score:.3f}**")
                    st.write(r.text)

        with col_right:
            st.subheader("🤖 AI 生成答案（Generation）")
            try:
                client = anthropic.Anthropic(api_key=api_key)
                with st.spinner("Claude 正在根據檢索結果生成答案..."):
                    answer = generate_answer(client, question, retrieved)
                st.success(answer)
            except Exception as e:
                st.error(f"呼叫 API 時發生錯誤：{e}")

st.divider()
st.caption(
    "知識庫來源：Multivictor 公司 About 頁面內容、Four Non-Negotiable Commitments 政策文件。"
)
