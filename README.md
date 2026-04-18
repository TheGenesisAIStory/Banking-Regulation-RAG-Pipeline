# 🍏 Gen.Is.IA — Banking Regulation AI Engine

Gen.Is.IA is an offline-first AI system for banking regulation, designed to support IFRS 9, CRR and Basel analysis workflows.

Built by **Stefano**, **Risk Analyst @ Intesa Sanpaolo**, it combines:
- local LLMs via **Ollama**
- semantic retrieval
- Apple-style Streamlit UI
- export to **PDF / Word / TXT**

## Features

- Offline-first with Ollama
- IFRS 9 / CRR document download
- Embeddings-based semantic retrieval
- Context-grounded answers
- Source traceability
- Export of answers
- Fast mode for lighter hardware

## Stack

- Python
- Streamlit
- Ollama
- qwen2.5:3b
- embeddinggemma
- PyMuPDF
- NumPy

## Quick start

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Start Ollama

```bash
ollama serve
```

### 3. Pull local models

```bash
ollama pull qwen2.5:3b
ollama pull embeddinggemma
```

### 4. Run the app

```bash
streamlit run app.py
```

## Recommended flow

1. Click **Download normativa**
2. Click **Build index**
3. Ask a question
4. Export the answer if needed

## Example questions

- Quali sono i trigger qualitativi di SICR in IFRS 9?
- Secondo CRR art. 178 come è definito il default?
- Quali sono gli indicatori di Stage 3 per un portafoglio retail?

## Author

**Stefano**  
Risk Analyst — Intesa Sanpaolo

## Disclaimer

This tool is for analytical and educational support only.  
It does not replace formal regulatory interpretation.
