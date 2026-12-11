"""Multinomial Naive Bayes, written by hand."""

import csv
import json
import math
import os
import random
from collections import Counter

from .text import tokenize

DATA_FILE = os.path.join(os.path.dirname(__file__), "data", "reviews.csv")


class SentimentModel:
    def __init__(self, alpha=1.0, bigrams=True):
        self.alpha = alpha          # Laplace smoothing
        self.bigrams = bigrams
        self.classes = []
        self.doc_counts = Counter()
        self.word_counts = {}
        self.total_words = {}
        self.vocab = set()

    # ---------- training ----------

    def fit(self, texts, labels):
        self.classes = sorted(set(labels))
        if len(self.classes) < 2:
            raise ValueError("need at least 2 different labels to train")
        self.doc_counts = Counter(labels)
        self.word_counts = {c: Counter() for c in self.classes}
        for text, label in zip(texts, labels):
            self.word_counts[label].update(tokenize(text, self.bigrams))
        self.vocab = set()
        for c in self.classes:
            self.vocab.update(self.word_counts[c])
        self.total_words = {c: sum(self.word_counts[c].values()) for c in self.classes}
        return self

    # ---------- predicting ----------

    def _word_logp(self, w, c):
        V = len(self.vocab)
        return math.log((self.word_counts[c][w] + self.alpha) / (self.total_words[c] + self.alpha * V))

    def _scores(self, tokens):
        n = sum(self.doc_counts.values())
        scores = {}
        for c in self.classes:
            s = math.log(self.doc_counts[c] / n)
            # words never seen in training say nothing, so skip them
            for w in tokens:
                if w in self.vocab:
                    s += self._word_logp(w, c)
            scores[c] = s
        return scores

    def predict_proba(self, text):
        scores = self._scores(tokenize(text, self.bigrams))
        m = max(scores.values())
        exp = {c: math.exp(s - m) for c, s in scores.items()}
        total = sum(exp.values())
        return {c: v / total for c, v in exp.items()}

    def predict(self, text):
        p = self.predict_proba(text)
        return max(p, key=p.get)

    def analyze(self, text):
        """Prediction plus which words pushed it which way."""
        tokens = tokenize(text, self.bigrams)
        proba = self.predict_proba(text)
        label = max(proba, key=proba.get)
        words = []
        if len(self.classes) == 2:
            pos, neg = self.classes[1], self.classes[0]
            if "pos" in self.classes and "neg" in self.classes:
                pos, neg = "pos", "neg"
            for w in dict.fromkeys(tokens):   # keep order, drop repeats
                is_bigram = "_" in w.replace("NOT_", "").replace("LEX_", "")
                if w in self.vocab and not is_bigram:
                    words.append((w, round(self._word_logp(w, pos) - self._word_logp(w, neg), 3)))
        known = [t for t in tokens if t in self.vocab]
        return {
            "text": text,
            "label": label,
            "confidence": round(proba[label], 4),
            "probabilities": {c: round(p, 4) for c, p in proba.items()},
            "tokens": tokens,
            "word_scores": words,      # >0 pushes positive, <0 pushes negative
            "unknown_ratio": round(1 - len(known) / len(tokens), 2) if tokens else 1.0,
        }

    def top_words(self, label, n=10, unigrams_only=True):
        others = [c for c in self.classes if c != label]

        def score(w):
            return self._word_logp(w, label) - max(self._word_logp(w, o) for o in others)

        words = [w for w in self.vocab if not (unigrams_only and "_" in w.replace("NOT_", ""))]
        return sorted(words, key=score, reverse=True)[:n]

    # ---------- saving ----------

    def save(self, path):
        data = {
            "alpha": self.alpha,
            "bigrams": self.bigrams,
            "doc_counts": dict(self.doc_counts),
            "word_counts": {c: dict(wc) for c, wc in self.word_counts.items()},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        m = cls(alpha=data["alpha"], bigrams=data["bigrams"])
        m.doc_counts = Counter(data["doc_counts"])
        m.classes = sorted(m.doc_counts)
        m.word_counts = {c: Counter(wc) for c, wc in data["word_counts"].items()}
        m.vocab = set()
        for c in m.classes:
            m.vocab.update(m.word_counts[c])
        m.total_words = {c: sum(m.word_counts[c].values()) for c in m.classes}
        return m


# ---------- data helpers ----------

def load_csv(path=DATA_FILE, text_col="text", label_col="label"):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if rows and (text_col not in rows[0] or label_col not in rows[0]):
        raise ValueError(f"CSV needs '{text_col}' and '{label_col}' columns, found {list(rows[0])}")
    rows = [r for r in rows if r[text_col].strip() and r[label_col].strip()]
    return [r[text_col] for r in rows], [r[label_col].strip() for r in rows]


_default = None


def default_model():
    """Model trained on the bundled dataset (takes a few ms, cached)."""
    global _default
    if _default is None:
        _default = SentimentModel().fit(*load_csv())
    return _default


def cross_validate(texts, labels, k=5, seed=42, **model_kwargs):
    idx = list(range(len(texts)))
    random.Random(seed).shuffle(idx)
    folds = [idx[i::k] for i in range(k)]
    classes = sorted(set(labels))
    confusion = {a: Counter() for a in classes}   # confusion[actual][predicted]
    mistakes = []
    for f in range(k):
        test = set(folds[f])
        m = SentimentModel(**model_kwargs).fit(
            [t for i, t in enumerate(texts) if i not in test],
            [l for i, l in enumerate(labels) if i not in test])
        for i in folds[f]:
            p = m.predict(texts[i])
            confusion[labels[i]][p] += 1
            if p != labels[i]:
                mistakes.append((texts[i], labels[i], p))
    total = len(texts)
    correct = sum(confusion[c][c] for c in classes)
    per_class = {}
    for c in classes:
        tp = confusion[c][c]
        predicted = sum(confusion[a][c] for a in classes)
        actual = sum(confusion[c].values())
        prec = tp / predicted if predicted else 0.0
        rec = tp / actual if actual else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[c] = {"precision": prec, "recall": rec, "f1": f1}
    return {"accuracy": correct / total, "per_class": per_class,
            "confusion": {a: dict(confusion[a]) for a in classes}, "mistakes": mistakes}
