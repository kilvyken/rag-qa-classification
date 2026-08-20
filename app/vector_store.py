import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .preprocessing import tokenize


class VectorStore:
    def __init__(self):
        self.vectorizer = None
        self.documents = []
        self.vectors = None

    def build(self, documents):
        self.documents = documents
        self.vectorizer = TfidfVectorizer(analyzer=tokenize)
        self.vectors = self.vectorizer.fit_transform(documents).toarray()

    def search(self, query, top_k=3):
        q = self.vectorizer.transform([query]).toarray()
        q = q / (np.linalg.norm(q) + 1e-9)
        v = self.vectors / (np.linalg.norm(self.vectors, axis=1, keepdims=True) + 1e-9)
        scores = (v @ q.T).ravel()
        order = np.argsort(-scores)[:top_k]
        return [(self.documents[i], float(scores[i])) for i in order]