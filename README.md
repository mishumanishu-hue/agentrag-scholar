# 📚 AgentRAG Scholar

**Live demo:** https://agentrag-scholar-kvaczexbxdwzzfsqcaesg5.streamlit.app

A multi-agent RAG system that answers questions from your PDFs with **page-level citations**. A Critic agent scores every answer and triggers a retry if quality is low. Built with LangGraph, ChromaDB and Gemini.

## Features

- **Hybrid retrieval:** vector search (ChromaDB) + BM25 keyword search
- **Page citations:** every answer shows the source file and page number
- **Multi-agent pipeline (LangGraph):** Planner → Retriever → Writer → Critic
- **Self-correction:** if the Critic score is below 8, the Writer retries (max 2 tries)
- **Guardrails:** blocks very short or very long questions and prompt-injection phrases
- **Honest answers:** replies "Not found in documents" when the PDF has no answer
- **Evaluation:** 17 test questions with LLM-as-judge scoring

## Tech stack

Python, Streamlit, LangGraph, ChromaDB, rank-bm25, pypdf, Google Gemini (`gemini-3.5-flash-lite`, free tier)

## Setup

1. Install dependencies: