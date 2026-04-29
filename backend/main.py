import os
import uuid
import shutil
from typing import List, Dict, Any

import faiss
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from groq import Groq

load_dotenv()

app = FastAPI(title="PDF-Constrained Conversational Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

PDF_STORE: Dict[str, Dict[str, Any]] = {}


def extract_text_from_pdf(pdf_path: str):
    reader = PdfReader(pdf_path)
    pages = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append({
            "page_number": i + 1,
            "text": text.strip()
        })

    return pages


def chunk_text(pages, chunk_size=900, overlap=150):
    chunks = []

    for page in pages:
        text = page["text"]
        page_number = page["page_number"]

        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]

            if chunk.strip():
                chunks.append({
                    "text": chunk.strip(),
                    "page_number": page_number
                })

            start += chunk_size - overlap

    return chunks


def create_faiss_index(chunks):
    texts = [chunk["text"] for chunk in chunks]
    embeddings = embedding_model.encode(texts)

    embeddings = np.array(embeddings).astype("float32")
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index, embeddings


def retrieve_chunks(pdf_id: str, query: str, k=4):
    data = PDF_STORE[pdf_id]
    index = data["index"]
    chunks = data["chunks"]

    query_embedding = embedding_model.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")
    faiss.normalize_L2(query_embedding)

    scores, indices = index.search(query_embedding, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        results.append({
            "text": chunks[idx]["text"],
            "page_number": chunks[idx]["page_number"],
            "score": float(score)
        })

    return results


def is_context_relevant(results, threshold=0.2):
    if not results:
        return False

    best_score = results[0]["score"]
    return best_score >= threshold


def build_context(results):
    context_parts = []

    for item in results:
        context_parts.append(
            f"[Page {item['page_number']}]\n{item['text']}"
        )

    return "\n\n".join(context_parts)


def ask_llm(question: str, context: str):
    system_prompt = """
You are a strict PDF-constrained conversational agent.

Rules:
1. Answer ONLY using the provided PDF context.
2. Do not use outside knowledge.
3. If the answer is not clearly present in the context, say:
   "I cannot find this information in the provided PDF."
4. Always include citations using page numbers.
5. Keep the answer clear, concise, and helpful.
6. Do not invent facts, names, dates, examples, or explanations.
"""

    user_prompt = f"""
PDF Context:
{context}

User Question:
{question}

Answer with citations:
"""

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.1,
        max_tokens=700
    )

    return response.choices[0].message.content


@app.get("/")
def health_check():
    return {
        "status": "running",
        "message": "PDF-Constrained Conversational Agent backend is live"
    }


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        return {"error": "Only PDF files are allowed."}

    pdf_id = str(uuid.uuid4())
    file_path = os.path.join(UPLOAD_DIR, f"{pdf_id}.pdf")

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    pages = extract_text_from_pdf(file_path)
    chunks = chunk_text(pages)

    if not chunks:
        return {"error": "No readable text found in the PDF."}

    index, embeddings = create_faiss_index(chunks)

    PDF_STORE[pdf_id] = {
        "filename": file.filename,
        "file_path": file_path,
        "pages": pages,
        "chunks": chunks,
        "index": index,
        "embeddings": embeddings
    }

    return {
        "message": "PDF uploaded and processed successfully.",
        "pdf_id": pdf_id,
        "filename": file.filename,
        "total_pages": len(pages),
        "total_chunks": len(chunks)
    }


@app.post("/chat")
async def chat_with_pdf(
    pdf_id: str = Form(...),
    question: str = Form(...)
):
    if pdf_id not in PDF_STORE:
        return {"error": "Invalid PDF ID. Please upload a PDF first."}

    results = retrieve_chunks(pdf_id, question, k=4)

    if not is_context_relevant(results):
        return {
            "answer": "I cannot answer this because the information is not available in the provided PDF.",
            "citations": [],
            "retrieved_context": results,
            "status": "out_of_scope"
        }

    context = build_context(results)
    answer = ask_llm(question, context)

    citations = sorted(list(set([item["page_number"] for item in results])))

    return {
        "answer": answer,
        "citations": citations,
        "retrieved_context": results,
        "status": "answered"
    }


@app.get("/pdf/{pdf_id}/summary")
def pdf_summary(pdf_id: str):
    if pdf_id not in PDF_STORE:
        return {"error": "Invalid PDF ID."}

    data = PDF_STORE[pdf_id]

    return {
        "filename": data["filename"],
        "total_pages": len(data["pages"]),
        "total_chunks": len(data["chunks"])
    }
