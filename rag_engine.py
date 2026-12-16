
"""
DermaCheck AI - Retrieval Augmented Generation engine

PDF -> text extraction -> overlapping chunks -> MiniLM embeddings
-> FAISS similarity search -> Groq LLM response with page references.
"""

import os
from pathlib import Path

import faiss
import numpy as np
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
DEFAULT_TOP_K = 3


def get_pdf_path():
    """Get the PDF path from Streamlit secrets or environment."""
    configured_path = None

    try:
        configured_path = st.secrets.get("RAG_PDF_PATH")
    except Exception:
        pass

    configured_path = (
        configured_path
        or os.environ.get("RAG_PDF_PATH")
        or "Rag Training .pdf"
    )

    return str(Path(configured_path))


def load_pdf_pages(pdf_path):
    """Extract readable text from each PDF page."""
    path = Path(pdf_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"RAG PDF not found: {path}. "
            "Add your training PDF to the project root."
        )

    reader = PdfReader(str(path))
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()

        if page_text:
            pages.append((page_number, page_text))

    if not pages:
        raise ValueError(
            "No readable text found in the PDF. "
            "The PDF may need OCR processing."
        )

    return pages


def create_chunks(pages):
    """Create overlapping text chunks while preserving page numbers."""
    chunks = []
    metadata = []

    for page_number, page_text in pages:
        start = 0

        while start < len(page_text):
            end = start + CHUNK_SIZE
            chunk = page_text[start:end].strip()

            if chunk:
                chunks.append(chunk)
                metadata.append({"page": page_number})

            if end >= len(page_text):
                break

            start = end - CHUNK_OVERLAP

    if not chunks:
        raise ValueError("No chunks could be generated from the PDF.")

    return chunks, metadata


@st.cache_resource(show_spinner="Building DermaCheck knowledge base...")
def load_rag_assets(pdf_path):
    """
    Load PDF, generate embeddings and create FAISS index.
    Cached so the document is not embedded on every question.
    """
    pages = load_pdf_pages(pdf_path)
    chunks, metadata = create_chunks(pages)

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        device="cpu"
    )

    vectors = embedding_model.encode(
        chunks,
        convert_to_numpy=True,
        show_progress_bar=False,
        batch_size=32
    )

    vectors = np.asarray(vectors, dtype=np.float32)
    faiss.normalize_L2(vectors)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    return {
        "index": index,
        "embedding_model": embedding_model,
        "chunks": chunks,
        "metadata": metadata,
        "page_count": len(pages),
    }


def retrieve_content(question, rag_assets, num_chunks=DEFAULT_TOP_K):
    """Retrieve the most relevant document chunks."""
    if not question or not question.strip():
        return []

    query_vector = rag_assets["embedding_model"].encode(
        [question.strip()],
        convert_to_numpy=True,
        show_progress_bar=False
    )

    query_vector = np.asarray(query_vector, dtype=np.float32)
    faiss.normalize_L2(query_vector)

    total_chunks = len(rag_assets["chunks"])
    k = min(max(1, int(num_chunks)), total_chunks)

    scores, indices = rag_assets["index"].search(query_vector, k)

    retrieved = []

    for score, chunk_index in zip(scores[0], indices[0]):
        if chunk_index < 0:
            continue

        retrieved.append({
            "text": rag_assets["chunks"][int(chunk_index)],
            "page": rag_assets["metadata"][int(chunk_index)]["page"],
            "score": float(score)
        })

    return retrieved


def ask_rag(
    question,
    rag_assets,
    api_key,
    language="English",
    num_chunks=DEFAULT_TOP_K,
    model_name=DEFAULT_GROQ_MODEL
):
    """Generate an answer grounded in retrieved PDF content."""

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Add it to Streamlit secrets."
        )

    retrieved = retrieve_content(
        question,
        rag_assets,
        num_chunks
    )

    if not retrieved:
        return {
            "answer": (
                "Information Missing from the available knowledge base."
            ),
            "sources": []
        }

    background = "\n\n".join(
        f"[PDF page {item['page']}]\n{item['text']}"
        for item in retrieved
    )

    prompt = f"""
You are the DermaCheck AI dermatology information assistant.

RESPONSE LANGUAGE:
Reply in {language}.

STRICT KNOWLEDGE RULES:
1. Answer using ONLY the supplied document background.
2. Do not invent medical facts or add unsupported information.
3. If the document does not contain the answer, clearly state:
   "Information Missing from the available knowledge base."
4. Explain information in clear, patient-friendly language.
5. Do not diagnose a skin condition.
6. Do not prescribe medication or provide drug dosages.
7. Do not claim that an AI screening result confirms cancer.
8. Recommend qualified medical review for concerning or changing lesions.
9. Keep the answer concise and understandable.
10. Cite relevant PDF pages using [Page X].

DOCUMENT BACKGROUND:
{background}

USER QUESTION:
{question}

ANSWER:
"""

    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a cautious medical information assistant. "
                    "Follow the supplied evidence and safety instructions."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_tokens=700
    )

    answer = response.choices[0].message.content or (
        "I could not generate an answer."
    )

    sources = []
    seen_pages = set()

    for item in retrieved:
        page = item["page"]

        if page not in seen_pages:
            sources.append({
                "title": f"RAG Training PDF - Page {page}",
                "page": page,
                "score": item["score"]
            })
            seen_pages.add(page)

    return {
        "answer": answer,
        "sources": sources
    }
