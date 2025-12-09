import random
import time
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance, PointStruct
from langgraph.graph import StateGraph, END


# Embedding Service
# -----------------------------------------------------
class EmbeddingService:
    """Simple embedding service wrapper."""
    def __init__(self, vector_size: int = 128): # Small vector for demo
        self.vector_size = vector_size

    def embed(self, text: str):
        random.seed(abs(hash(text)) % 10000) #deterministic
        return [random.random() for _ in range(self.vector_size)]



# Document Store
# -----------------------------------------------------
class DocumentStore:
    """Abstract document storage interface."""
    def add(self, text: str, emb: List[float]) -> int:
        raise NotImplementedError

    def search(self, query_emb: List[float], query_text: str) -> List[str]:
        raise NotImplementedError


class QdrantDocumentStore(DocumentStore):
    def __init__(self, client: QdrantClient, collection: str):
        self.client = client
        self.collection = collection

    def add(self, text: str, emb: List[float]) -> int:
        doc_id = abs(hash(text)) % 10_000_000  # deterministic
        payload = {"text": text}
        self.client.upsert(
            collection_name=self.collection,
            points=[PointStruct(id=doc_id, vector=emb, payload=payload)]
        )
        return doc_id

    def search(self, query_emb: List[float], _: str) -> List[str]:
        hits = self.client.search(
            collection_name=self.collection,
            query_vector=query_emb,
            limit=2
        )
        return [hit.payload["text"] for hit in hits]


class InMemoryDocumentStore(DocumentStore):
    def __init__(self):
        self.docs = []

    def add(self, text: str, emb: List[float]) -> int:
        self.docs.append(text)
        return len(self.docs) - 1

    def search(self, _, query_text: str) -> List[str]:
        # naive text matching
        results = [d for d in self.docs if query_text.lower() in d.lower()]
        if not results and self.docs:
            return [self.docs[0]]
        return results



# RAG Workflow
# -----------------------------------------------------
class RagWorkflow:
    def __init__(self, store: DocumentStore, embedder: EmbeddingService):
        self.store = store
        self.embedder = embedder
        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(dict)
        workflow.add_node("retrieve", self._retrieve)
        workflow.add_node("answer", self._answer)
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "answer")
        workflow.add_edge("answer", END)
        return workflow.compile()

    def _retrieve(self, state):
        question = state["question"]
        emb = self.embedder.embed(question)
        state["context"] = self.store.search(emb, question)
        return state

    def _answer(self, state):
        ctx = state.get("context", [])
        if ctx:
            state["answer"] = f"I found this: '{ctx[0][:100]}...'"
        else:
            state["answer"] = "Sorry, I don't know."
        return state

    def ask(self, question: str):
        return self.graph.invoke({"question": question})



# Dependency Initialization
# -----------------------------------------------------
def init_document_store():
    """Attempt Qdrant, else fallback to memory."""
    try:
        client = QdrantClient("http://localhost:6333")
        client.recreate_collection(
            collection_name="demo_collection",
            vectors_config=VectorParams(size=128, distance=Distance.COSINE)
        )
        print("Using Qdrant backend.")
        return QdrantDocumentStore(client, "demo_collection"), True
    except Exception:
        print("⚠️  Qdrant not available. Falling back to in-memory list.")
        return InMemoryDocumentStore(), False


embedder = EmbeddingService()
store, USING_QDRANT = init_document_store()
rag = RagWorkflow(store, embedder)



# API Definition
# -----------------------------------------------------
app = FastAPI(title="Learning RAG Demo")


class QuestionRequest(BaseModel):
    question: str


@app.post("/ask")
def ask_question(req: QuestionRequest):
    start = time.time()
    try:
        result = rag.ask(req.question)
        return {
            "question": req.question,
            "answer": result.get("answer"),
            "context_used": result.get("context", []),
            "latency_sec": round(time.time() - start, 3)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class DocumentRequest(BaseModel):
    text: str


@app.post("/add")
def add_document(req: DocumentRequest):
    try:
        emb = embedder.embed(req.text)
        doc_id = store.add(req.text, emb)
        return {"id": doc_id, "status": "added"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/status")
def status():
    # InMemoryDocumentStore has no docs attribute; check safely
    docs_count = getattr(store, "docs", None)
    if isinstance(docs_count, list):
        count = len(docs_count)
    else:
        count = "Qdrant-managed"

    return {
        "qdrant_ready": USING_QDRANT,
        "docs_count": count,
        "graph_ready": True
    }
