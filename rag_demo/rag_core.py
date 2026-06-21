"""
rag_core.py
-----------
RAG (Retrieval-Augmented Generation) 核心邏輯模組

流程：
1. load_and_chunk()  讀取知識庫文字檔，依空行切成多個段落（chunks）
2. RAGRetriever       用 TF-IDF 將段落向量化，並依問題做相似度檢索
3. generate_answer()  把檢索到的段落 + 使用者問題組成 prompt，呼叫 Claude API 生成答案

選擇 TF-IDF 而非神經網路 embedding 的原因：
- 知識庫是結構化的公司文件，文字量不大，TF-IDF 對關鍵字（如專有名詞、條款編號）
  的檢索效果穩定，且不需下載任何額外模型，安裝與執行都更輕量、更適合課堂展示。
"""

import os
import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import anthropic


# ---------- 1. 文件讀取與切塊 ----------

def load_and_chunk(filepath: str) -> list[str]:
    """
    讀取知識庫 txt 檔，依「空行」切成多個段落 chunk。
    每個 chunk 是一個語意相對完整的小單位（例如一條承諾、一個段落）。
    """
    with open(filepath, "r", encoding="utf-8") as f:
        raw_text = f.read()

    # 用兩個以上換行符號切段落
    raw_chunks = re.split(r"\n\s*\n", raw_text)

    chunks = []
    for c in raw_chunks:
        c = c.strip()
        if len(c) > 20:  # 過濾太短、沒有資訊量的片段
            chunks.append(c)

    return chunks


# ---------- 2. 檢索器（Retriever）----------

@dataclass
class RetrievedChunk:
    text: str
    score: float


class RAGRetriever:
    """
    用 TF-IDF 將所有文件段落轉成向量，
    查詢時把問題也轉成向量，用 cosine similarity 找出最相關的前 k 個段落。
    """

    def __init__(self, chunks: list[str]):
        self.chunks = chunks
        # 中文沒有空白分詞，若用詞彙級 n-gram，一整句中文會被當成單一個詞，
        # 導致完全無法跟英文知識庫比對到任何重疊。
        # 改用「字元級 n-gram」(analyzer='char_wb', ngram_range=(2,4))：
        # 不論中英文，都會被拆成連續 2~4 個字元的片段來比對，
        # 因此中文問題也能比對到知識庫中重疊的字詞、數字、英文專有名詞。
        #
        # max_df=0.5：忽略在超過 50% 段落中都出現的字元片段（例如公司名稱
        # "Multivictor" 幾乎每段都有，這種詞沒有區分度，反而會蓋過真正的
        # 關鍵字，所以用 max_df 自動降權，而不需要手動列出停用詞清單）。
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 4), max_df=0.5
        )
        self.doc_matrix = self.vectorizer.fit_transform(self.chunks)

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        # 前處理：公司名稱在幾乎每個段落都會出現，對「找出最相關段落」這件事
        # 沒有任何區分度，反而會在字元級 n-gram 比對中蓋過真正的關鍵字
        # （例如「交期」「銅價」），所以在比對前先從查詢中移除常見的公司代稱。
        cleaned_query = re.sub(
            r"multivictor|嘉升陽科技|嘉升陽", "", query, flags=re.IGNORECASE
        ).strip()
        if not cleaned_query:
            cleaned_query = query  # 避免使用者只問了公司名稱導致查詢變空字串

        query_vec = self.vectorizer.transform([cleaned_query])
        sims = cosine_similarity(query_vec, self.doc_matrix)[0]

        ranked_idx = sims.argsort()[::-1][:top_k]
        results = [
            RetrievedChunk(text=self.chunks[i], score=float(sims[i]))
            for i in ranked_idx
            if sims[i] > 0  # 過濾完全不相關（相似度為 0）的段落
        ]
        return results


# ---------- 3. 生成（Generation）----------

SYSTEM_PROMPT = """你是 Multivictor Technology（嘉升陽科技）的客服 AI 助理，專門回答關於本公司的問題。

規則：
1. 只能根據下方提供的「參考資料」回答問題，不可使用你自己的知識編造答案。
2. 如果參考資料中找不到答案，請誠實說「目前資料庫中沒有這項資訊，建議直接聯絡業務窗口」，不要瞎猜。
3. 回答時請用清楚、專業、簡潔的語氣，適合對外部客戶或採購人員說明。
4. 如果使用者用中文提問，請用中文回答；如果用英文提問，請用英文回答。
"""


def build_prompt(question: str, retrieved_chunks: list[RetrievedChunk]) -> str:
    context = "\n\n---\n\n".join(c.text for c in retrieved_chunks)
    return f"""【參考資料】
{context}

【使用者問題】
{question}

請根據上方參考資料回答問題。"""


def generate_answer(
    client: anthropic.Anthropic,
    question: str,
    retrieved_chunks: list[RetrievedChunk],
    model: str = "claude-sonnet-4-6",
) -> str:
    if not retrieved_chunks:
        return "目前資料庫中沒有這項資訊，建議直接聯絡業務窗口。"

    prompt = build_prompt(question, retrieved_chunks)

    response = client.messages.create(
        model=model,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text
