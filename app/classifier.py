from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .preprocessing import tokenize


class TextClassifier:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(analyzer=tokenize, max_features=5000)
        self.model = LogisticRegression(max_iter=1000)
        self.labels = []

    def train(self, texts, labels):
        self.labels = sorted(set(labels))
        x = self.vectorizer.fit_transform(texts)
        self.model.fit(x, labels)

    def predict(self, text):
        x = self.vectorizer.transform([text])
        return self.model.predict(x)[0]

    def predict_proba(self, text):
        x = self.vectorizer.transform([text])
        proba = self.model.predict_proba(x)[0]
        pairs = list(zip(self.model.classes_, proba))
        pairs.sort(key=lambda p: p[1], reverse=True)
        return [(str(c), round(float(p), 4)) for c, p in pairs]