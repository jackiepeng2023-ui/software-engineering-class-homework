# Multivictor 知識問答機器人 — RAG (Retrieval-Augmented Generation) Demo

人工智慧概論課程作業：GitHub AI 應用實作

## 專案簡介

這是一個檢索增強生成（RAG）系統的最小可行實作，用來示範 RAG 的核心概念：
**讓 LLM 根據指定的私有文件回答問題，而不是憑空生成（避免幻覺）**。

把這個概念包裝成情境：「為 Multivictor Technology（一家台灣的線束 OEM 製造商）
打造一個公司文件問答機器人」，讓採購人員可以直接問公司政策、認證、產品線等問題，
AI 會根據公司文件回答，而不是亂猜。

## 系統架構

```
使用者問題
    │
    ▼
[1. 檢索 Retrieval]
    - 知識庫文件（multivictor_knowledge.txt）先依段落切塊（chunking）
    - 用 TF-IDF（字元級 n-gram）將所有段落與問題轉成向量
    - 用 cosine similarity 找出最相關的前 k 個段落
    │
    ▼
[2. 生成 Generation]
    - 把檢索到的段落當作「參考資料」
    - 連同使用者問題一起組成 prompt
    - 呼叫 Claude API（claude-sonnet-4-6），要求「只根據參考資料回答」
    │
    ▼
回答結果（並附上檢索到的原始段落，方便驗證 AI 沒有亂講）
```

## 為什麼選 TF-IDF 而不是神經網路 Embedding？

知識庫是結構化的公司文件、文字量不大，TF-IDF 對關鍵字（專有名詞、條款編號）的
檢索效果已經足夠穩定，且不需下載任何額外的 embedding 模型，安裝與執行都更輕量，
適合課堂展示與快速重現。

### 開發過程中遇到的問題與解法（除錯紀錄）

1. **中文無法被正確檢索**：TF-IDF 預設依空白分詞，但中文沒有空白分隔詞彙，
   導致一整句中文被當成「一個詞」，完全無法跟知識庫比對。
   → 解法：改用 `analyzer='char_wb'` 字元級 n-gram，不論中英文都拆成連續
   2~4 字元的片段來比對。

2. **公司名稱蓋過真正的關鍵字**：「Multivictor」這個詞幾乎在每個段落都出現，
   在字元級 n-gram 下反而成為主導相似度分數的雜訊，導致使用者問「交期」「銅價」
   等具體問題時，命中的卻是任何提到公司名稱的段落。
   → 解法：在比對前，先用正規表示式從查詢中移除常見的公司代稱（Multivictor、
   嘉升陽科技），讓真正有區分度的關鍙字決定檢索結果。

3. **知識庫中英文不對稱**：原始知識庫內容多數是英文，只有少數段落補了中文，
   導致用中文提問時，相關的英文段落完全無法被檢索到（因為查詢與文件的語言
   不同、字元完全不重疊）。
   → 解法：系統性檢查每個段落，為所有實質內容段落補上中文對照翻譯。

## 安裝與執行

```bash
# 1. 安裝套件
pip install -r requirements.txt

# 2. 設定 Anthropic API Key（也可以直接在網頁介面輸入）
export ANTHROPIC_API_KEY="你的 API key"

# 3. 啟動 Streamlit 網頁
streamlit run app.py
```

瀏覽器會自動開啟 `http://localhost:8501`。

## 檔案結構

```
rag_demo/
├── app.py                          # Streamlit 網頁介面
├── rag_core.py                     # RAG 核心邏輯（切塊、檢索、生成）
├── requirements.txt                # 套件需求清單
├── README.md                       # 本說明文件
└── data/
    └── multivictor_knowledge.txt   # 知識庫文件（中英對照）
```

## 範例問答

| 問題 | 預期檢索段落 |
|---|---|
| Multivictor 的交期保證是怎麼計算的？ | 「品質與交期表現按固定週期、以書面檢討」條款 |
| What certifications does Multivictor hold? | 證書清單（IATF 16949 / ISO 9001 / ISO 14001）|
| 公司的模具所有權歸屬是怎麼規定的？ | 「模具所有權歸你」條款 |
| 銅價計算方式是什麼？ | 「銅價採開放式定價」條款 |

## 延伸方向

- 文件來源可擴充為實際的公司型錄 PDF（用 PDF 解析後再切塊）
- 檢索方式可升級為向量 embedding 或 Hybrid RAG（向量 + 關鍵字混合檢索）
- 可加上對話記憶（multi-turn），讓使用者能追問

## 使用的開源 / API 技術

- [Streamlit](https://github.com/streamlit/streamlit) — 網頁介面框架
- [scikit-learn](https://github.com/scikit-learn/scikit-learn) — TF-IDF 向量化與相似度計算
- [Anthropic Claude API](https://docs.claude.com) — 生成回答（claude-sonnet-4-6）
