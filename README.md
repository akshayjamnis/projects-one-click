# Interview Projects — Akshay Jamnis
## Odin AI SDE-1 | 2026 Batch

Three fully runnable projects. No API keys. No internet needed after setup.

---

## Project 1 — Medical RAG System
**What it does:** Answers medical test questions using only verified source documents (no hallucination).
**Tech:** Python · sentence-transformers · FAISS · TF-IDF fallback

```bash
cd rag_medical
pip install -r requirements.txt
python rag_app.py
```

**What to say in interview:**
- "Query gets embedded → FAISS retrieves top-k similar chunks → LLM answers from context only"
- "I used chunk overlap of 40 words so sentences split across chunks aren't lost"
- "Falls back to TF-IDF if sentence-transformers isn't installed — built for reliability"

---

## Project 2 — LLM Fine-Tuning Workflow
**What it does:** Demonstrates full fine-tuning pipeline — data prep, LoRA adapter simulation, training loop with loss curves.
**Tech:** Python · numpy (no GPU needed for demo)

```bash
cd llm_finetune
pip install -r requirements.txt

python finetune_app.py lora      # LoRA strategy (default)
python finetune_app.py qlora     # QLoRA strategy
python finetune_app.py full_finetune  # Full fine-tune
```

**What to say in interview:**
- "LoRA freezes base model, adds low-rank adapter matrices A (d×r) and B (r×d)"
- "Training only ~1% of parameters — makes fine-tuning feasible on consumer GPUs"
- "QLoRA = LoRA + 4-bit quantized base model — fits on 6GB VRAM"

---

## Project 3 — Personalised Stock Recommender
**What it does:** Hybrid recommender combining content-based filtering (stock features) + collaborative filtering (user similarity).
**Tech:** Python · numpy · cosine similarity

```bash
cd stock_recommender
pip install -r requirements.txt
python stock_app.py
```

**What to say in interview:**
- "Content-based: encode stocks as feature vectors, cosine similarity with user profile"
- "Collaborative: find users with similar taste, surface what they liked"
- "Hybrid: weighted blend — alpha=0.6 means 60% content, 40% collaborative"

---

## Quick demo in interview (30 seconds each)

```bash
# Terminal 1 — RAG
cd rag_medical && python rag_app.py

# Terminal 2 — Fine-tuning
cd llm_finetune && python finetune_app.py lora

# Terminal 3 — Recommender
cd stock_recommender && python stock_app.py
```

---

## Common questions you'll get

| Question | Point to |
|---|---|
| "How does RAG prevent hallucination?" | rag_app.py → generate_answer() — answers only from retrieved chunks |
| "What is LoRA?" | finetune_app.py → LoRALayer class — shows A, B matrices and param reduction |
| "How is this personalised?" | stock_app.py → hybrid_recommend() — user profile from liked stocks |
| "What's your chunking strategy?" | rag_app.py → chunk_text() — overlap param explained |
| "How would you scale this?" | Add async, caching, FastAPI wrapper — mention these verbally |
