import json
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from .classifier import TextClassifier
from .config import KNOWLEDGE_FILE, STATIC_DIR, TRAIN_FILE
from .rag import RagQA
from .vector_store import VectorStore

store = VectorStore()
classifier = TextClassifier()
rag = RagQA(store)


def load_knowledge():
    with open(KNOWLEDGE_FILE, encoding="utf-8") as f:
        data = json.load(f)
    docs = [item["content"] for item in data]
    store.build(docs)
    return len(docs)


def load_train():
    with open(TRAIN_FILE, encoding="utf-8") as f:
        data = json.load(f)
    texts = [item["text"] for item in data]
    labels = [item["label"] for item in data]
    classifier.train(texts, labels)
    return len(texts)


@asynccontextmanager
async def lifespan(app):
    load_knowledge()
    load_train()
    yield


app = FastAPI(title="RAG 智能文本问答与分类系统", lifespan=lifespan)


class QARequest(BaseModel):
    question: str
    top_k: int = 3


class ClassifyRequest(BaseModel):
    text: str


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.post("/api/qa")
def qa(req: QARequest):
    result = rag.answer(req.question, req.top_k)
    return JSONResponse(result)


@app.post("/api/classify")
def classify(req: ClassifyRequest):
    label = classifier.predict(req.text)
    proba = classifier.predict_proba(req.text)
    return JSONResponse({"label": label, "probabilities": proba})


@app.get("/api/health")
def health():
    return JSONResponse({"status": "ok"})