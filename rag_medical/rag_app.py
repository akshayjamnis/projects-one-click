"""
RAG System for Medical QA
Uses: sentence-transformers (free, local) + FAISS + TF-IDF fallback LLM
No API keys needed. Runs fully offline.
"""

import os
import re
import numpy as np
from pathlib import Path

# ── Ingestion ──────────────────────────────────────────────────────────────────

SAMPLE_DOCS = [
    """Complete Blood Count (CBC) is a blood test used to evaluate your overall health 
    and detect a wide range of disorders, including anemia, infection and leukemia. 
    A CBC measures several components: Red blood cells carry oxygen, White blood cells 
    fight infection, Hemoglobin is the oxygen-carrying protein in red blood cells, 
    Hematocrit is the proportion of red blood cells in blood, Platelets help with clotting.
    Normal RBC range: 4.5–5.5 million cells/mcL for men, 4.0–5.0 for women.
    Low RBC count may indicate anemia or bone marrow problems.""",

    """Blood Glucose Test measures the amount of glucose in your blood. 
    Fasting blood sugar normal range: 70–99 mg/dL. 
    Prediabetes: 100–125 mg/dL fasting glucose. 
    Diabetes diagnosis: 126 mg/dL or higher on two separate tests. 
    HbA1c test reflects average blood sugar over 3 months. 
    Normal HbA1c: below 5.7%. Prediabetes: 5.7–6.4%. Diabetes: 6.5% or higher.
    Symptoms of high blood sugar include frequent urination, fatigue, and blurred vision.""",

    """Lipid Panel tests measure cholesterol and triglycerides in your blood.
    Total cholesterol: desirable below 200 mg/dL, borderline 200–239, high 240+.
    LDL (bad cholesterol): optimal below 100 mg/dL.
    HDL (good cholesterol): men should have 40+ mg/dL, women 50+ mg/dL.
    Triglycerides: normal below 150 mg/dL, high above 200 mg/dL.
    High LDL and low HDL increase risk of heart disease and stroke.
    Diet, exercise, and medications like statins can help manage cholesterol.""",

    """Thyroid Function Tests measure how well your thyroid gland is working.
    TSH (Thyroid Stimulating Hormone) normal range: 0.4–4.0 mIU/L.
    High TSH suggests hypothyroidism (underactive thyroid).
    Low TSH suggests hyperthyroidism (overactive thyroid).
    T4 (thyroxine) normal range: 5.0–12.0 mcg/dL.
    T3 normal range: 100–200 ng/dL.
    Symptoms of hypothyroidism: fatigue, weight gain, cold sensitivity, depression.
    Symptoms of hyperthyroidism: weight loss, rapid heartbeat, anxiety, heat sensitivity.""",

    """Liver Function Tests (LFTs) assess the health of your liver.
    ALT (Alanine aminotransferase) normal: 7–56 units/L. Elevated ALT suggests liver damage.
    AST (Aspartate aminotransferase) normal: 10–40 units/L.
    Bilirubin normal: 0.1–1.2 mg/dL. High bilirubin causes jaundice.
    Albumin normal: 3.4–5.4 g/dL. Low albumin may indicate liver disease.
    ALP (Alkaline phosphatase) normal: 44–147 IU/L.
    Causes of abnormal LFTs include hepatitis, alcohol use, fatty liver disease, and medications.""",

    """Kidney Function Tests evaluate how well your kidneys are filtering waste.
    Creatinine normal: 0.7–1.3 mg/dL for men, 0.6–1.1 mg/dL for women.
    BUN (Blood Urea Nitrogen) normal: 7–20 mg/dL.
    eGFR (estimated Glomerular Filtration Rate): normal above 60 mL/min/1.73m².
    eGFR below 60 for 3+ months indicates chronic kidney disease.
    eGFR below 15 indicates kidney failure requiring dialysis.
    High creatinine and low eGFR indicate reduced kidney function.""",
]


# ── Chunking ───────────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 200, overlap: int = 40) -> list[str]:
    """Split text into overlapping chunks — generator pattern."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        chunk = " ".join(words[start:start + chunk_size])
        chunks.append(chunk.strip())
        start += chunk_size - overlap
    return chunks


def build_corpus(docs: list[str]) -> list[str]:
    all_chunks = []
    for doc in docs:
        chunks = chunk_text(doc)
        all_chunks.extend(chunks)
    print(f"[Ingestion] {len(docs)} documents → {len(all_chunks)} chunks")
    return all_chunks


# ── Embedding + Retrieval (sentence-transformers + FAISS) ─────────────────────

def build_index(chunks: list[str]):
    """Build FAISS index using sentence-transformers embeddings."""
    try:
        from sentence_transformers import SentenceTransformer
        import faiss

        print("[Embedding] Loading sentence-transformer model (first run downloads ~90MB)...")
        model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = model.encode(chunks, show_progress_bar=True, convert_to_numpy=True)
        embeddings = embeddings.astype(np.float32)

        dim = embeddings.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(embeddings)
        print(f"[FAISS] Index built — {index.ntotal} vectors, dim={dim}")
        return index, model, "faiss"

    except ImportError:
        print("[Fallback] sentence-transformers or faiss not installed — using TF-IDF retrieval")
        return None, None, "tfidf"


def tfidf_retrieve(query: str, chunks: list[str], top_k: int = 3) -> list[str]:
    """TF-IDF based retrieval — no dependencies needed."""
    from collections import Counter
    import math

    def tokenize(text):
        return re.findall(r'\b\w+\b', text.lower())

    query_tokens = set(tokenize(query))
    scores = []
    for i, chunk in enumerate(chunks):
        chunk_tokens = tokenize(chunk)
        chunk_set = set(chunk_tokens)
        overlap = len(query_tokens & chunk_set)
        # Simple TF-IDF-like score
        tf = overlap / max(len(chunk_tokens), 1)
        scores.append((i, tf))

    scores.sort(key=lambda x: x[1], reverse=True)
    return [chunks[i] for i, _ in scores[:top_k]]


def faiss_retrieve(query: str, chunks: list[str], index, model, top_k: int = 3) -> list[str]:
    """FAISS semantic retrieval."""
    import faiss
    query_vec = model.encode([query], convert_to_numpy=True).astype(np.float32)
    distances, indices = index.search(query_vec, top_k)
    return [chunks[i] for i in indices[0] if i < len(chunks)]


# ── Answer Generation ──────────────────────────────────────────────────────────

def generate_answer(query: str, context_chunks: list[str]) -> str:
    """
    Simple extractive answer generation — no LLM needed.
    Finds the most relevant sentences from retrieved context.
    In production: replace with an LLM call using context as system prompt.
    """
    context = " ".join(context_chunks)
    sentences = re.split(r'(?<=[.!?])\s+', context)

    query_words = set(re.findall(r'\b\w+\b', query.lower()))
    scored = []
    for sent in sentences:
        sent_words = set(re.findall(r'\b\w+\b', sent.lower()))
        score = len(query_words & sent_words)
        scored.append((score, sent))

    scored.sort(reverse=True)
    top_sentences = [s for _, s in scored[:3] if s.strip()]

    if not top_sentences:
        return "I couldn't find relevant information for that query."

    answer = " ".join(top_sentences)
    return answer


# ── Full RAG Pipeline ──────────────────────────────────────────────────────────

class MedicalRAG:
    def __init__(self):
        self.chunks = build_corpus(SAMPLE_DOCS)
        self.index, self.model, self.mode = build_index(self.chunks)
        print(f"[RAG] Ready — mode: {self.mode}\n")

    def query(self, question: str, top_k: int = 3) -> dict:
        print(f"\n{'='*60}")
        print(f"Query: {question}")
        print(f"{'='*60}")

        # Step 1: Retrieve
        if self.mode == "faiss":
            retrieved = faiss_retrieve(question, self.chunks, self.index, self.model, top_k)
        else:
            retrieved = tfidf_retrieve(question, self.chunks, top_k)

        print(f"\n[Retrieved {len(retrieved)} chunks]")
        for i, chunk in enumerate(retrieved, 1):
            print(f"  Chunk {i}: {chunk[:80]}...")

        # Step 2: Generate
        answer = generate_answer(question, retrieved)
        print(f"\n[Answer]\n{answer}\n")

        return {
            "question": question,
            "retrieved_chunks": retrieved,
            "answer": answer,
            "mode": self.mode
        }


# ── Demo ───────────────────────────────────────────────────────────────────────

def run_demo():
    rag = MedicalRAG()

    demo_questions = [
        "What is a normal blood sugar level?",
        "What does high TSH indicate?",
        "What are the symptoms of kidney disease?",
        "What is LDL cholesterol?",
    ]

    for q in demo_questions:
        result = rag.query(q)

    # Interactive mode
    print("\n" + "="*60)
    print("Interactive mode — type your question (or 'quit' to exit)")
    print("="*60)
    while True:
        user_q = input("\nYour question: ").strip()
        if user_q.lower() in ("quit", "exit", "q"):
            break
        if user_q:
            rag.query(user_q)


if __name__ == "__main__":
    run_demo()
