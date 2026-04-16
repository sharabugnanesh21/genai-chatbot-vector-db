import requests
import json
from dotenv import load_dotenv
import os
import chromadb
from chromadb.config import Settings

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = "https://openrouter.ai/api/v1"
MODEL = "gpt-3.5-turbo"
TEMPERATURE = 0.7

# Initialize Chroma client
chroma_client = chromadb.Client()

# Store collection references
collections = {}  # {doc_id: collection}

def get_headers() -> dict:
    """Get request headers for OpenRouter API"""
    return {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

def get_payload(messages: list, stream: bool = False) -> dict:
    """Get request payload for OpenRouter API"""
    return {
        "model": MODEL,
        "messages": messages,
        "stream": stream,
        "temperature": TEMPERATURE
    }

def chunk_text(text: str, chunk_size: int = 500) -> list:
    """Split text into chunks"""
    chunks = []
    words = text.split()
    
    current_chunk = []
    current_size = 0
    
    for word in words:
        current_chunk.append(word)
        current_size += len(word) + 1
        
        if current_size >= chunk_size:
            chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_size = 0
    
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    
    return chunks

def upload_document(doc_id: str, doc_name: str, content: str):
    """
    Upload document to Chroma vector DB
    Chunks text and stores with embeddings
    """
    chunks = chunk_text(content)
    
    # Create collection in Chroma
    collection = chroma_client.create_collection(
        name=f"doc_{doc_id}",
        metadata={"doc_name": doc_name}
    )
    # Collection "doc_abc123"
    # ├─ Chunk 0: "office hours are..." 
    # │  ├─ ID: "doc_abc123_0"
    # │  ├─ Embeddings: [0.25, -0.18, 0.92, ...]
    # │  └─ Metadata: {doc_id: "abc123", chunk_index: 0}
    # │
    # ├─ Chunk 1: "lunch policy is..."
    # │  ├─ ID: "doc_abc123_1"
    # │  ├─ Embeddings: [0.10, 0.45, 0.22, ...]
    # │  └─ Metadata: {doc_id: "abc123", chunk_index: 1}
    # │
    # └─ Chunk 2: "attendance..."
    # ├─ ID: "doc_abc123_2"
    # ├─ Embeddings: [0.30, -0.10, 0.88, ...]
    # └─ Metadata: {doc_id: "abc123", chunk_index: 2}

    collections[doc_id] = collection
    
    # Add chunks to collection
    # Chroma auto-generates embeddings for each chunk
    collection.add(
        documents=chunks,
        ids=[f"{doc_id}_{i}" for i in range(len(chunks))],
        metadatas=[{"doc_id": doc_id, "chunk_index": i} for i in range(len(chunks))]
    )
    
    # Collection "doc_abc123"
    # ├─ Collection metadata: {"doc_name": "school handbook"}
    # │  (belongs to whole collection)
    # │
    # │
    # └─ Documents (each has own metadata):
        # ├─ Row 0:
        # │  ├─ ID: "doc_abc123_0"
        # │  ├─ Text: "office hours are..."
        # │  ├─ Embeddings: [0.25, -0.18, 0.92, ...] ← AUTO-GENERATED!
        # │  └─ Metadata: {"doc_id": "abc123", "chunk_index": 0}
        # │
        # ├─ Row 1:
        # │  ├─ ID: "doc_abc123_1"
        # │  ├─ Text: "lunch policy is..."
        # │  ├─ Embeddings: [0.10, 0.45, 0.22, ...] ← AUTO-GENERATED!
        # │  └─ Metadata: {"doc_id": "abc123", "chunk_index": 1}
        # │
        # └─ Row 2:
        # ├─ ID: "doc_abc123_2"
        # ├─ Text: "attendance policy..."
        # ├─ Embeddings: [0.30, -0.10, 0.88, ...] ← AUTO-GENERATED!
        # └─ Metadata: {"doc_id": "abc123", "chunk_index": 2}

        ####################################
        # Like SQL table:

        # ID              | Text                | Embeddings        | Metadata
        # ─────────────────────────────────────────────────────────────────
        # doc_abc123_0  | "office hours..."   | [0.25, -0.18, ...]| {"doc_id": "abc123", chunk_index: 0}
        # doc_abc123_1  | "lunch policy..."   | [0.10, 0.45, ...]| {"doc_id": "abc123", chunk_index: 1}


    return {
        "doc_id": doc_id,
        "name": doc_name,
        "chunks_count": len(chunks)
    }

def retrieve_chunks(query: str, doc_id: str, top_k: int = 3) -> list:
    """
    Retrieve chunks using semantic similarity
    Chroma converts query to embedding and finds similar chunks
    """
    if doc_id not in collections:
        return []
    
    collection = collections[doc_id]
    
    # Query Chroma - it handles embedding conversion automatically
    results = collection.query(
        query_texts=[query],
        n_results=top_k
    )
    
    # Extract documents from results
    if results and results['documents'] and len(results['documents']) > 0:
        return results['documents'][0]  # Returns list of matching chunks
    
    return []

def get_documents() -> list:
    """Get list of uploaded documents"""
    docs = []
    for doc_id, collection in collections.items():
        doc_name = collection.metadata.get("doc_name", "Unknown")
        chunk_count = collection.count()
        docs.append({
            "doc_id": doc_id,
            "name": doc_name,
            "chunks": chunk_count
        })
    return docs

def rag_chat(query: str, doc_id: str) -> str:
    """Chat with RAG using vector similarity"""
    relevant_chunks = retrieve_chunks(query, doc_id)
    
    if not relevant_chunks:
        return "No relevant information found in the document."
    
    context = "\n\n".join(relevant_chunks)
    
    system_prompt = """You are a helpful assistant answering questions based on provided document content.
        Use the context provided to answer the user's question.
        If the answer is not in the context, say "I don't have information about that in the document."
    """
    
    user_prompt = f"""Context from document:
        {context}

        User question: {query}
    """
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    
    headers = get_headers()
    payload = get_payload(messages, stream=False)
    
    try:
        response = requests.post(
            f"{BASE_URL}/chat/completions",
            headers=headers,
            json=payload,
            timeout=30
        )
        
        data = response.json()
        return data["choices"][0]["message"]["content"]
    
    except Exception as e:
        print(f"Error: {str(e)}")
        raise

def rag_chat_stream(query: str, doc_id: str):
    """Streaming chat with RAG"""
    relevant_chunks = retrieve_chunks(query, doc_id)
    
    if not relevant_chunks:
        yield "No relevant information found in the document."
        return
    
    context = "\n\n".join(relevant_chunks)
    
    system_prompt = """You are a helpful assistant answering questions based on provided document content.
Use the context provided to answer the user's question.
If the answer is not in the context, say "I don't have information about that in the document."
"""
    
    user_prompt = f"""Context from document:
{context}

User question: {query}
"""
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    
    headers = get_headers()
    payload = get_payload(messages, stream=True)
    
    try:
        response = requests.post(
            f"{BASE_URL}/chat/completions",
            headers=headers,
            json=payload,
            stream=True,
            timeout=30
        )
        
        for chunk in response.iter_lines():
            if chunk:
                try:
                    data = json.loads(chunk.decode('utf-8').replace('data: ', ''))
                    if "choices" in data:
                        content = data["choices"][0]["delta"].get("content", "")
                        if content:
                            yield content
                except:
                    pass
    
    except Exception as e:
        print(f"Error: {str(e)}")
        raise
