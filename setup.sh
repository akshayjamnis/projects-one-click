#!/bin/bash
# One-click setup for all three interview projects
# Run this once before the interview: bash setup.sh

echo ""
echo "================================================"
echo "  Interview Projects Setup — Akshay Jamnis"
echo "================================================"
echo ""

# Check Python
python3 --version || { echo "Python3 not found. Install from python.org"; exit 1; }

# RAG System
echo "[1/3] Setting up RAG Medical System..."
cd rag_medical
pip install -r requirements.txt -q
echo "  RAG: OK"
cd ..

# Fine-tuning
echo "[2/3] Setting up Fine-Tuning Workflow..."
cd llm_finetune
pip install -r requirements.txt -q
echo "  Fine-tuning: OK"
cd ..

# Stock Recommender
echo "[3/3] Setting up Stock Recommender..."
cd stock_recommender
pip install -r requirements.txt -q
echo "  Stock Recommender: OK"
cd ..

echo ""
echo "================================================"
echo "  All projects ready! Run:"
echo ""
echo "  python rag_medical/rag_app.py"
echo "  python llm_finetune/finetune_app.py lora"
echo "  python stock_recommender/stock_app.py"
echo "================================================"
echo ""
