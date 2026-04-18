#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import io
from pathlib import Path

import fitz
import numpy as np
import requests
import streamlit as st
from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


# ==============================
# 🍏 GEN.IS.IA CONFIG
# ==============================

BASE_DIR = Path.home() / "rag-banca"
DOCS_DIR = BASE_DIR / "normativa"

EMBED_MODEL = "embeddinggemma"
CHAT_MODEL = "qwen2.5:3b"

OLLAMA_BASE_URL = "http://localhost:11434"
TOP_K = 3
CHUNK_SIZE = 2500
BATCH_SIZE = 5

RESOURCES = {
    "ifrs9": [
        (
            "IFRS9",
            "https://www.ifrs.org/content/dam/ifrs/publications/pdf-standards/english/2021/issued/part-a/ifrs-9-financial-instruments.pdf",
        )
    ],
    "crr": [
        (
            "CRR",
            "https://www.true-sale-international.de/fileadmin/tsi-gmbh/downloads/Regelwerke_und_Gesetzestexte/22a_CRR_english.pdf",
        )
    ],
}

# ==============================
# 🍏 PAGE STYLE
# ==============================

st.set_page_config(
    page_title="Gen.Is.IA",
    page_icon="🍏",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #f8f8fa 0%, #eef2f7 100%);
    }
    .main-title {
        font-size: 2.45rem;
        font-weight: 750;
        letter-spacing: -0.03em;
        color: #101828;
        margin-bottom: 0.15rem;
    }
    .sub-title {
        font-size: 1rem;
        color: #475467;
        margin-bottom: 1.2rem;
        line-height: 1.5;
    }
    .glass {
        background: rgba(255,255,255,0.76);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255,255,255,0.60);
        border-radius: 24px;
        padding: 1.2rem 1.2rem 0.9rem 1.2rem;
        box-shadow: 0 8px 24px rgba(16,24,40,0.08);
        margin-bottom: 1rem;
    }
    .metric-box {
        background: rgba(255,255,255,0.84);
        border-radius: 20px;
        padding: 0.95rem 1rem;
        box-shadow: 0 6px 20px rgba(16,24,40,0.06);
        border: 1px solid rgba(255,255,255,0.55);
        min-height: 94px;
    }
    .tiny {
        color: #667085;
        font-size: 0.92rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================
# 🛠️ HELPERS
# ==============================

def safe_get_json(response: requests.Response) -> dict:
    response.raise_for_status()
    try:
        return response.json()
    except Exception as exc:
        raise RuntimeError(f"Risposta non valida dal server: {exc}") from exc


def check_ollama_running() -> tuple[bool, str]:
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=10)
        response.raise_for_status()
        return True, "Ollama online"
    except Exception:
        return False, "Ollama offline"


def ensure_directories() -> None:
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)


def normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    return vec if norm == 0 else vec / norm


def download_file(url: str, path: Path) -> str:
    if path.exists():
        return f"✓ Già presente: {path.name}"

    response = requests.get(url, timeout=60)
    response.raise_for_status()
    path.write_bytes(response.content)
    return f"✓ Salvato: {path.name}"


def download_all() -> list[str]:
    ensure_directories()
    messages = []

    for category, items in RESOURCES.items():
        folder = DOCS_DIR / category
        folder.mkdir(parents=True, exist_ok=True)

        for name, url in items:
            file_path = folder / f"{name}.pdf"
            try:
                messages.append(download_file(url, file_path))
            except Exception as exc:
                messages.append(f"✗ Errore download {name}: {exc}")
    return messages


def load_pdf(file_path: Path) -> str:
    doc = fitz.open(file_path)
    parts = []
    for page in doc:
        text = page.get_text()
        if text and text.strip():
            parts.append(text)
    return "\n".join(parts)


def load_all_docs(load_only_ifrs9: bool = True):
    docs = []

    if load_only_ifrs9:
        pdf_paths = list((DOCS_DIR / "ifrs9").glob("*.pdf"))
    else:
        pdf_paths = list(DOCS_DIR.rglob("*.pdf"))

    for pdf in pdf_paths:
        try:
            text = load_pdf(pdf)
            if text.strip():
                docs.append((pdf.name, text))
        except Exception:
            pass

    return docs


def chunk_text(text: str, size: int = CHUNK_SIZE):
    clean_text = " ".join(text.split())
    return [clean_text[i:i + size] for i in range(0, len(clean_text), size)]


def embed(texts):
    if not texts:
        return []

    all_embeddings = []
    total_batches = (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        batch_num = i // BATCH_SIZE + 1
        with st.spinner(f"Embeddings batch {batch_num}/{total_batches}"):
            response = requests.post(
                f"{OLLAMA_BASE_URL}/api/embed",
                json={"model": EMBED_MODEL, "input": batch},
                timeout=120,
            )
            data = safe_get_json(response)

            if "embeddings" not in data:
                raise RuntimeError("La risposta embeddings di Ollama non contiene il campo 'embeddings'.")

            batch_embeddings = [normalize(np.array(v, dtype=np.float32)) for v in data["embeddings"]]
            all_embeddings.extend(batch_embeddings)

    return all_embeddings


def build_index(load_only_ifrs9: bool = True):
    docs = load_all_docs(load_only_ifrs9=load_only_ifrs9)
    if not docs:
        raise RuntimeError("Nessun documento caricato. Fai prima il download normativa.")

    chunks = []
    sources = []

    for name, text in docs:
        for chunk in chunk_text(text, size=CHUNK_SIZE):
            chunks.append(chunk)
            sources.append(name)

    embeddings = embed(chunks)
    return docs, chunks, sources, embeddings


def search(query: str, chunks, embeddings, sources, top_k: int = TOP_K):
    q_emb = embed([query])[0]
    scores = [float(np.dot(q_emb, e)) for e in embeddings]
    idx = np.argsort(scores)[-top_k:][::-1]
    return [(chunks[i], sources[i], scores[i]) for i in idx]


def ask(question: str, context: str) -> str:
    prompt = f"""
You are Gen.Is.IA, a banking regulation assistant created by Stefano, Risk Analyst at Intesa Sanpaolo.
You specialize in IFRS 9, CRR, Basel and banking risk methodology.

Context:
{context}

Question:
{question}

Rules:
- Answer only from context
- Be precise, technical and concise
- If information is missing, say it clearly
- Mention the source filename when possible
- Do not invent rules, articles or paragraphs
"""

    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json={
            "model": CHAT_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        },
        timeout=180,
    )
    data = safe_get_json(response)
    return data.get("message", {}).get("content", "Nessuna risposta ricevuta.")


def export_pdf_bytes(answer: str, sources_text: str) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, title="Gen.Is.IA Answer")
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Gen.Is.IA — Banking Regulation AI Engine", styles["Title"]),
        Spacer(1, 12),
        Paragraph("Creator: Stefano", styles["Normal"]),
        Paragraph("Role: Risk Analyst @ Intesa Sanpaolo", styles["Normal"]),
        Spacer(1, 12),
        Paragraph("Answer", styles["Heading2"]),
        Paragraph(answer.replace("\n", "<br/>"), styles["BodyText"]),
        Spacer(1, 12),
        Paragraph("Sources used", styles["Heading2"]),
        Paragraph(sources_text.replace("\n", "<br/>"), styles["BodyText"]),
    ]
    doc.build(story)
    return buffer.getvalue()


def export_docx_bytes(answer: str, sources_text: str) -> bytes:
    doc = Document()
    doc.add_heading("Gen.Is.IA — Banking Regulation AI Engine", 0)
    doc.add_paragraph("Creator: Stefano")
    doc.add_paragraph("Role: Risk Analyst @ Intesa Sanpaolo")
    doc.add_heading("Answer", level=1)
    doc.add_paragraph(answer)
    doc.add_heading("Sources used", level=1)
    doc.add_paragraph(sources_text)

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


# ==============================
# 🧠 SESSION STATE
# ==============================

for key in ["docs", "chunks", "sources", "embeddings", "last_answer", "last_sources_text"]:
    if key not in st.session_state:
        st.session_state[key] = None


# ==============================
# 🍏 HEADER
# ==============================

ok, status_msg = check_ollama_running()

left, right = st.columns([3, 1])
with left:
    st.markdown('<div class="main-title">🍏 Gen.Is.IA</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">New internal AI tool for banking regulation. '
        'Created by <b>Stefano</b>, Risk Analyst at <b>Intesa Sanpaolo</b>. '
        'Offline-first, powered by Ollama, designed for IFRS 9 / CRR workflows.</div>',
        unsafe_allow_html=True,
    )
with right:
    st.markdown(
        f'<div class="metric-box"><b>Status</b><br>{status_msg}<br>'
        f'<span class="tiny">Chat: {CHAT_MODEL}<br>Embeddings: {EMBED_MODEL}</span></div>',
        unsafe_allow_html=True,
    )

# ==============================
# SIDEBAR
# ==============================

with st.sidebar:
    st.markdown("### Settings")
    load_only_ifrs9 = st.toggle("Fast mode: only IFRS9", value=True)
    st.caption("Attivo = più veloce sul tuo Mac. Disattivo = IFRS9 + CRR.")

    st.markdown("### Quick actions")
    if st.button("Download normativa", use_container_width=True):
        try:
            messages = download_all()
            for msg in messages:
                st.write(msg)
            st.success("Download completato.")
        except Exception as exc:
            st.error(str(exc))

    if st.button("Build index", use_container_width=True):
        try:
            if not ok:
                raise RuntimeError("Ollama non è attivo. Avvia prima 'ollama serve'.")
            docs, chunks, sources, embeddings = build_index(load_only_ifrs9=load_only_ifrs9)
            st.session_state.docs = docs
            st.session_state.chunks = chunks
            st.session_state.sources = sources
            st.session_state.embeddings = embeddings
            st.success("Indice creato con successo.")
        except Exception as exc:
            st.error(str(exc))

    if st.button("Reset index", use_container_width=True):
        for key in ["docs", "chunks", "sources", "embeddings", "last_answer", "last_sources_text"]:
            st.session_state[key] = None
        st.success("Indice resettato.")

# ==============================
# METRICS
# ==============================

col1, col2, col3 = st.columns(3)
with col1:
    doc_count = len(st.session_state.docs) if st.session_state.docs else 0
    st.markdown(f'<div class="metric-box"><b>Documenti</b><br>{doc_count}</div>', unsafe_allow_html=True)
with col2:
    chunk_count = len(st.session_state.chunks) if st.session_state.chunks else 0
    st.markdown(f'<div class="metric-box"><b>Chunk</b><br>{chunk_count}</div>', unsafe_allow_html=True)
with col3:
    st.markdown(f'<div class="metric-box"><b>Top-K</b><br>{TOP_K}</div>', unsafe_allow_html=True)

# ==============================
# ASK
# ==============================

st.markdown('<div class="glass">', unsafe_allow_html=True)
question = st.text_area(
    "Ask Gen.Is.IA",
    placeholder="Es. Quali sono i trigger qualitativi di SICR in IFRS 9?",
    height=110,
)
ask_btn = st.button("Ask", type="primary", use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

if ask_btn:
    if not ok:
        st.error("Ollama non è attivo. Apri un terminale e lancia: ollama serve")
    elif not st.session_state.chunks:
        st.error("Prima fai Build index.")
    elif not question.strip():
        st.warning("Scrivi una domanda.")
    else:
        try:
            results = search(
                question,
                st.session_state.chunks,
                st.session_state.embeddings,
                st.session_state.sources,
                top_k=TOP_K,
            )

            context = "\n\n".join(
                [f"[Fonte: {src} | Score: {score:.3f}]\n{chunk}" for chunk, src, score in results]
            )

            with st.spinner("Gen.Is.IA sta rispondendo..."):
                answer = ask(question, context)

            sources_text = "\n".join([f"- {src} (score: {score:.3f})" for _, src, score in results])
            st.session_state.last_answer = answer
            st.session_state.last_sources_text = sources_text

            st.markdown('<div class="glass">', unsafe_allow_html=True)
            st.markdown("### Answer")
            st.write(answer)
            st.markdown('</div>', unsafe_allow_html=True)

            st.markdown('<div class="glass">', unsafe_allow_html=True)
            st.markdown("### Sources used")
            for _, src, score in results:
                st.write(f"- {src} (score: {score:.3f})")
            st.markdown('</div>', unsafe_allow_html=True)

            with st.expander("Retrieved context"):
                for i, (chunk, src, score) in enumerate(results, start=1):
                    st.markdown(f"**R{i} — {src} | score {score:.3f}**")
                    st.write(chunk)

        except Exception as exc:
            st.error(str(exc))

# ==============================
# EXPORTS
# ==============================

if st.session_state.last_answer:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.markdown("### Export")
    pdf_bytes = export_pdf_bytes(st.session_state.last_answer, st.session_state.last_sources_text or "")
    docx_bytes = export_docx_bytes(st.session_state.last_answer, st.session_state.last_sources_text or "")
    txt_bytes = (
        "Gen.Is.IA — Banking Regulation AI Engine\n"
        "Creator: Stefano\n"
        "Role: Risk Analyst @ Intesa Sanpaolo\n\n"
        f"Answer:\n{st.session_state.last_answer}\n\n"
        f"Sources used:\n{st.session_state.last_sources_text or ''}"
    ).encode("utf-8")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button(
            "Download PDF",
            data=pdf_bytes,
            file_name="genisia_answer.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with c2:
        st.download_button(
            "Download Word",
            data=docx_bytes,
            file_name="genisia_answer.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            use_container_width=True,
        )
    with c3:
        st.download_button(
            "Download TXT",
            data=txt_bytes,
            file_name="genisia_answer.txt",
            mime="text/plain",
            use_container_width=True,
        )
    st.markdown('</div>', unsafe_allow_html=True)

st.caption("Gen.Is.IA — experimental banking regulation assistant | Apple-style offline demo")
