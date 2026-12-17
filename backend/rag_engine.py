import os
import shutil
from pathlib import Path
from typing import List, Dict, Any

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env file")

# ---------- Paths ----------
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

VECTOR_DIR = Path("backend/vectorstore")
VECTOR_DIR.mkdir(parents=True, exist_ok=True)
FAISS_INDEX_PATH = VECTOR_DIR / "faiss_index"

# ---------- LLM ----------
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    max_tokens=2048,
    api_key=GROQ_API_KEY,
)

# ---------- Embeddings ----------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

# ---------- Prompt ----------
PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are a helpful AI assistant.

Answer the question using ONLY the provided context.

If the answer is not available in the context,
clearly say that the information is not available
in the provided documents.

Do not make up information.

Context:
{context}

Question:
{question}

Answer:
""",
)

rag_chain = PROMPT | llm | StrOutputParser()

# ---------- In-memory retriever (rebuilt after each upload) ----------
_retriever = None


def _rebuild_vectorstore():
    """Load all PDFs from uploads/, embed, and persist FAISS index."""
    global _retriever

    pdf_files = sorted(UPLOAD_DIR.glob("*.pdf"))
    if not pdf_files:
        _retriever = None
        return 0

    documents = []
    for pdf_file in pdf_files:
        loader = PyPDFLoader(str(pdf_file))
        docs = loader.load()
        # Tag each doc with the original filename
        for d in docs:
            d.metadata["source_file"] = pdf_file.name
        documents.extend(docs)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(str(FAISS_INDEX_PATH))

    _retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    return len(chunks)


def _ensure_retriever():
    """Lazy-load FAISS index on first use if it exists on disk."""
    global _retriever
    if _retriever is not None:
        return True
    if FAISS_INDEX_PATH.exists():
        try:
            vs = FAISS.load_local(
                str(FAISS_INDEX_PATH),
                embeddings,
                allow_dangerous_deserialization=True,
            )
            _retriever = vs.as_retriever(search_kwargs={"k": 4})
            return True
        except Exception:
            return False
    return False


# ---------- Public API ----------

def save_uploaded_pdfs(files: List[Any]) -> Dict[str, Any]:
    """Save uploaded PDFs to disk and rebuild the vectorstore."""
    saved = []
    for f in files:
        if not f.filename.lower().endswith(".pdf"):
            continue
        dest = UPLOAD_DIR / f.filename
        with open(dest, "wb") as buffer:
            shutil.copyfileobj(f.file, buffer)
        saved.append(f.filename)

    chunk_count = _rebuild_vectorstore()
    return {
        "saved_files": saved,
        "total_chunks": chunk_count,
        "total_pdfs": len(list(UPLOAD_DIR.glob("*.pdf"))),
    }


def list_documents() -> List[Dict[str, Any]]:
    return [
        {
            "name": p.name,
            "size_kb": round(p.stat().st_size / 1024, 1),
        }
        for p in sorted(UPLOAD_DIR.glob("*.pdf"))
    ]


def delete_document(filename: str) -> bool:
    target = UPLOAD_DIR / filename
    if not target.exists():
        return False
    target.unlink()
    _rebuild_vectorstore()
    return True


def ask(question: str) -> Dict[str, Any]:
    if not _ensure_retriever():
        return {
            "answer": "No documents have been uploaded yet. Please upload PDFs first.",
            "sources": [],
        }

    docs = _retriever.invoke(question)
    if not docs:
        return {
            "answer": "I couldn't find any relevant information in the documents.",
            "sources": [],
        }

    context = "\n\n".join(d.page_content for d in docs)
    answer = rag_chain.invoke({"context": context, "question": question})

    sources = [
        {
            "file": d.metadata.get("source_file") or d.metadata.get("source", "unknown"),
            "page": d.metadata.get("page", 0) + 1,
            "snippet": d.page_content[:300] + ("…" if len(d.page_content) > 300 else ""),
        }
        for d in docs
    ]

    return {"answer": answer, "sources": sources}


def clear_all_documents() -> int:
    """Delete every uploaded PDF and reset the index."""
    global _retriever
    count = 0
    for p in UPLOAD_DIR.glob("*.pdf"):
        p.unlink()
        count += 1
    if FAISS_INDEX_PATH.exists():
        shutil.rmtree(VECTOR_DIR, ignore_errors=True)
        VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    _retriever = None
    return count