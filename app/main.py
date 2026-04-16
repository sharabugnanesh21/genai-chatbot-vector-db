from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routes.rag import router as rag_router

app = FastAPI(
    title="GenAI RAG Chatbot with Vector DB",
    description="File upload + RAG with Chroma vector database",
    version="4.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routes
app.include_router(rag_router)

@app.get("/")
async def health():
    return {"status": "RAG Chat API with Vector DB is running"}
