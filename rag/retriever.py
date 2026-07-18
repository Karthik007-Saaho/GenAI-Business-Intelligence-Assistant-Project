"""
Lightweight RAG pipeline.

1. Retrieve the most relevant knowledge-base documents for a user question
   using TF-IDF cosine similarity (no external embedding API required).
2. Combine those documents with live-computed statistics (trend summaries,
   forecasts) into a single context block.
3. If an LLM API key is configured, call the model to synthesize a natural
   -language answer grounded in that context. Otherwise, fall back to a
   deterministic templated answer built from the same context.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import Config
from rag.knowledge_base import get_documents


class Retriever:
    def __init__(self):
        self.documents = get_documents()
        self.corpus = [d["text"] for d in self.documents]
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.doc_matrix = self.vectorizer.fit_transform(self.corpus)

    def retrieve(self, query: str, top_k: int = 3):
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.doc_matrix).flatten()
        ranked_idx = scores.argsort()[::-1][:top_k]
        return [
            {**self.documents[i], "score": float(scores[i])}
            for i in ranked_idx if scores[i] > 0
        ]


_retriever_singleton = None


def get_retriever() -> Retriever:
    global _retriever_singleton
    if _retriever_singleton is None:
        _retriever_singleton = Retriever()
    return _retriever_singleton


def _call_llm(prompt: str) -> str | None:
    """Attempts to call Anthropic's API if a key is configured; returns None on failure/absence."""
    if not Config.ANTHROPIC_API_KEY:
        return None
    try:
        import anthropic

        client = anthropic.Anthropic(api_key=Config.ANTHROPIC_API_KEY)
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
        )
        text_blocks = [b.text for b in response.content if getattr(b, "type", "") == "text"]
        return "\n".join(text_blocks).strip() or None
    except Exception as exc:  # noqa: BLE001
        print(f"[retriever] LLM call failed: {exc}")
        return None


def answer_question(question: str, computed_context: str, fallback_answer: str) -> dict:
    """
    Returns {"answer": str, "sources": [...], "used_llm": bool}

    `computed_context` should be a plain-text summary of any live statistics
    (trend deltas, forecast numbers) relevant to the question — produced by
    analytics/trend_analysis.py or models/forecasting.py.

    `fallback_answer` is the deterministic answer to use if no LLM is
    configured or the call fails.
    """
    retriever = get_retriever()
    retrieved = retriever.retrieve(question, top_k=3)
    retrieved_text = "\n".join(f"- {d['title']}: {d['text']}" for d in retrieved)

    prompt = f"""You are a business intelligence analyst assistant. Answer the user's
question concisely (2-4 sentences) using ONLY the information provided below.
Do not invent numbers that aren't given to you.

Relevant background:
{retrieved_text if retrieved_text else "(no directly relevant background notes found)"}

Computed statistics for this question:
{computed_context}

User question: {question}

Answer:"""

    llm_answer = _call_llm(prompt)

    return {
        "answer": llm_answer if llm_answer else fallback_answer,
        "sources": [d["title"] for d in retrieved],
        "used_llm": llm_answer is not None,
    }
