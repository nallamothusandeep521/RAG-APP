from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List

from rag_engine import (
    save_uploaded_pdfs,
    list_documents,
    delete_document,
    clear_all_documents,
    ask,
)

app = FastAPI(title="RAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Models ----------

class Question(BaseModel):
    question: str


# ---------- API ----------

@app.post("/api/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")
    result = save_uploaded_pdfs(files)
    if not result["saved_files"]:
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")
    return result


@app.get("/api/documents")
async def get_documents():
    return {"documents": list_documents()}


@app.delete("/api/documents/{filename}")
async def remove_document(filename: str):
    if not delete_document(filename):
        raise HTTPException(status_code=404, detail="File not found")
    return {"deleted": filename}


@app.post("/api/clear")
async def clear_documents():
    count = clear_all_documents()
    return {"deleted_count": count}


@app.post("/api/ask")
async def ask_question(payload: Question):
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    return ask(payload.question)


@app.get("/health")
async def health():
    return {"status": "ok"}


# ---------- Serve Frontend ----------
# Mount after API routes so /api/* is not shadowed.
import os
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")
if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/")
    async def root():
        return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))