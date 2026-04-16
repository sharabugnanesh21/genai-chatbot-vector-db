from fastapi import APIRouter, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from app.services.rag_service import (
    upload_document,
    get_documents,
    rag_chat,
    rag_chat_stream
)
import uuid
import asyncio
import io
import pdfplumber

router = APIRouter(prefix="/api/v1/rag", tags=["RAG"])

class ChatRequest(BaseModel):
    doc_id: str
    query: str

class ChatResponse(BaseModel):
    doc_id: str
    query: str
    response: str

class UploadResponse(BaseModel):
    doc_id: str
    name: str
    chunks: int

@router.post("/upload", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    """Upload document (TXT or PDF)"""
    content = await file.read()
    
    if file.filename.lower().endswith('.pdf'):
        try:
            with pdfplumber.open(io.BytesIO(content)) as pdf:
                text_content = ""
                for page in pdf.pages:
                    text_content += page.extract_text() or ""
        except Exception as e:
            raise ValueError(f"Could not extract text from PDF: {str(e)}")
    else:
        text_content = None
        for encoding in ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']:
            try:
                text_content = content.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        
        if text_content is None:
            raise ValueError("Could not decode file.")
    
    if not text_content or text_content.strip() == "":
        raise ValueError("File is empty.")
    
    doc_id = str(uuid.uuid4())[:8]
    result = upload_document(doc_id, file.filename, text_content)
    
    return UploadResponse(
        doc_id=result["doc_id"],
        name=result["name"],
        chunks=result["chunks_count"]
    )

@router.get("/documents")
async def list_documents():
    """Get list of uploaded documents"""
    docs = get_documents()
    return {"documents": docs}

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Chat with RAG"""
    response = rag_chat(request.query, request.doc_id)
    
    return ChatResponse(
        doc_id=request.doc_id,
        query=request.query,
        response=response
    )

@router.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Streaming chat with RAG"""
    async def stream_generator():
        for content in rag_chat_stream(request.query, request.doc_id):
            yield content
            await asyncio.sleep(0.05)
    
    return StreamingResponse(stream_generator(), media_type="text/plain")
