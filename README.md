# 📊 GenAI Business Intelligence Assistant

An AI-driven business intelligence tool that lets non-technical stakeholders ask natural-language
questions about their business data and get back plain-English answers, auto-generated dashboards,
trend explanations, sales forecasts, and recommended actions.

> **Example**
> **Q:** "Why did revenue fall last quarter?"
> **A:** "Revenue decreased by 12% quarter-over-quarter, driven primarily by a 20% drop in the
> Electronics category in March, partially offset by growth in Home & Garden. This coincides with
> a reduction in marketing spend in that category. Recommended action: reallocate 15% of the Home &
> Garden ad budget back to Electronics for Q2."

---

## ✨ Features

- **Natural-language Q&A** over your business data using a Retrieval-Augmented Generation (RAG)
  pipeline — ask questions like "Why did revenue fall?" or "Which region underperformed?"
- **Auto-generated dashboards** — revenue, category, and regional breakdowns rendered live in Streamlit
- **Trend explanation** — automatic detection and plain-English narration of month-over-month /
  quarter-over-quarter swings
- **Sales forecasting** — Random Forest and Linear Regression models predict next-period revenue,
  with model comparison (MAE / RMSE / R²)
- **Action recommendations** — rule-based + LLM-assisted suggestions tied to detected trends
- **MySQL-backed** — reads directly from a relational sales database (falls back to bundled CSV
  sample data if no DB is configured)

---

## 🏗️ Architecture

```
User Question ──► Streamlit UI ──► Query Router
                                        │
                    ┌───────────────────┼────────────────────┐
                    ▼                   ▼                    ▼
             RAG Retriever      Forecasting Engine     Trend Analyzer
          (business context)   (RF + Linear Reg)     (pandas stats)
                    │                   │                    │
                    └───────────────────┴────────────────────┘
                                        ▼
                              LLM Response Synthesizer
                                        ▼
                            Answer + Chart + Recommendation
```

---

## 📁 Project Structure

```
genai-bi-assistant/
├── app.py                     # Streamlit entry point
├── config.py                  # App / DB / model configuration
├── requirements.txt
├── .env.example
├── database/
│   ├── db_connector.py        # MySQL connection + query helpers
│   └── schema.sql             # Sample schema (sales, products, regions)
├── data/
│   └── sample_sales_data.csv  # Fallback dataset if MySQL isn't configured
├── models/
│   ├── forecasting.py         # Random Forest + Linear Regression models
│   └── train_models.py        # Training / evaluation script
├── rag/
│   ├── knowledge_base.py      # Business context docs (glossary, KPIs, notes)
│   └── retriever.py           # TF-IDF retrieval + LLM answer synthesis
├── analytics/
│   ├── trend_analysis.py      # Trend detection & explanation
│   └── recommendations.py     # Rule-based action recommendations
├── utils/
│   └── helpers.py             # Shared formatting / metric helpers
└── tests/
    └── test_models.py
```

---

## 🚀 Getting Started

### 1. Clone & install

```bash
git clone https://github.com/<your-username>/genai-bi-assistant.git
cd genai-bi-assistant
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# then edit .env with your MySQL credentials and (optional) LLM API key
```

If you don't have a MySQL instance handy, leave `USE_MYSQL=false` in `.env` — the app will
automatically use the bundled `data/sample_sales_data.csv` instead.

### 3. (Optional) Set up MySQL

```bash
mysql -u root -p < database/schema.sql
```

### 4. Run the app

```bash
streamlit run app.py
```

Open the URL Streamlit prints (typically `http://localhost:8501`).

---

## 🧠 How the RAG Q&A works

1. The user's question is embedded and matched (TF-IDF cosine similarity) against a small
   knowledge base of business definitions, prior report notes, and computed KPI summaries
   (`rag/knowledge_base.py`).
2. Retrieved context + live-computed statistics (via `analytics/trend_analysis.py`) are assembled
   into a prompt.
3. If an LLM API key is configured (`ANTHROPIC_API_KEY` or `OPENAI_API_KEY`), the assistant calls
   the model to produce a natural-language answer grounded in that context.
4. If no key is configured, the assistant falls back to a deterministic template-based answer using
   the same computed statistics — so the app is fully functional with **zero API cost**.

---

## 🤖 Forecasting models

`models/forecasting.py` trains and compares:

- **Linear Regression** — fast, interpretable baseline
- **Random Forest Regressor** — captures non-linear seasonality / promotional effects

Both are evaluated with MAE, RMSE, and R² on a held-out time split (not a random split, since this
is time-series data), and the better performer is used for the forecast shown in the dashboard.

---

## 🛠️ Tech Stack

| Layer          | Technology                          |
|----------------|--------------------------------------|
| UI             | Streamlit                            |
| Data           | MySQL, pandas                        |
| ML             | scikit-learn (Random Forest, Linear Regression) |
| NLP / RAG      | TF-IDF retrieval + LLM synthesis     |
| Visualization  | Plotly / Streamlit native charts     |

---

## 🗺️ Roadmap

- [ ] Swap TF-IDF retriever for embedding-based vector search (e.g., FAISS)
- [ ] Add anomaly detection for automatic alerting
- [ ] Multi-turn conversational memory
- [ ] Deploy via Docker + Streamlit Community Cloud

---

## 📄 License

MIT — see `LICENSE`.
