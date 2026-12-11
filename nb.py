"""
Naive Bayes sentiment classifier for Roman Urdu reviews.
Written from scratch (no sklearn) so I can see every step.

    python nb.py                 -> train, test, print accuracy
    python nb.py "khana acha tha" -> predict one sentence
"""

import csv
import math
import random
import re
import sys
from collections import Counter

# Roman Urdu words that show up everywhere and don't carry sentiment.
# Note: "nahi" is NOT here on purpose, it flips meaning.
STOPWORDS = {
    "hai", "tha", "thi", "the", "hain", "ho", "ka", "ki", "ke", "ko", "se",
    "mein", "aur", "bhi", "is", "ye", "yeh", "wo", "par", "pe", "ne", "hi",
    "kar", "kuch", "sab", "ab", "jo", "jaisa", "liye",
}


def tokenize(text):
    words = re.findall(r"[a-z]+", text.lower())
    words = [w for w in words if w not in STOPWORDS]

    # Handle negation: "acha nahi" -> "NOT_acha". Without this
    # "acha nahi tha" looks positive because of "acha".
    out = []
    for i, w in enumerate(words):
        if w == "nahi":
            continue
        nxt = words[i + 1] if i + 1 < len(words) else ""
        prev = words[i - 1] if i > 0 else ""
        if nxt == "nahi" or prev == "nahi":
            out.append("NOT_" + w)
        else:
            out.append(w)
    return out


class NaiveBayes:
    def fit(self, texts, labels):
        self.classes = sorted(set(labels))
        self.word_counts = {c: Counter() for c in self.classes}
        self.doc_counts = Counter(labels)
        for text, label in zip(texts, labels):
            self.word_counts[label].update(tokenize(text))

        self.vocab = set()
        for c in self.classes:
            self.vocab.update(self.word_counts[c])
        self.total_words = {c: sum(self.word_counts[c].values()) for c in self.classes}
        return self

    def log_probs(self, text):
        n_docs = sum(self.doc_counts.values())
        V = len(self.vocab)
        scores = {}
        for c in self.classes:
            # prior: P(class)
            score = math.log(self.doc_counts[c] / n_docs)
            for w in tokenize(text):
                # Laplace smoothing (+1) so unseen words don't make P = 0
                count = self.word_counts[c][w]
                score += math.log((count + 1) / (self.total_words[c] + V))
            scores[c] = score
        return scores

    def predict(self, text):
        scores = self.log_probs(text)
        return max(scores, key=scores.get)

    def confidence(self, text):
        # turn log scores back into probabilities (softmax)
        scores = self.log_probs(text)
        m = max(scores.values())
        exp = {c: math.exp(s - m) for c, s in scores.items()}
        total = sum(exp.values())
        return {c: v / total for c, v in exp.items()}

    def top_words(self, c, n=8):
        other = [x for x in self.classes if x != c][0]
        V = len(self.vocab)

        def ratio(w):
            p_c = (self.word_counts[c][w] + 1) / (self.total_words[c] + V)
            p_o = (self.word_counts[other][w] + 1) / (self.total_words[other] + V)
            return math.log(p_c / p_o)

        return sorted(self.vocab, key=ratio, reverse=True)[:n]


def load(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r["text"] for r in rows], [r["label"] for r in rows]


def k_folds(n, k=5, seed=42):
    """Shuffle indexes and cut them into k groups."""
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    return [idx[i::k] for i in range(k)]


def main():
    texts, labels = load("data/reviews.csv")

    if len(sys.argv) > 1:
        model = NaiveBayes().fit(texts, labels)
        sentence = " ".join(sys.argv[1:])
        conf = model.confidence(sentence)
        pred = max(conf, key=conf.get)
        print(f"'{sentence}' -> {pred} ({conf[pred]:.0%})")
        print("tokens:", tokenize(sentence))
        return

    # 5-fold cross validation: every sentence gets tested exactly once,
    # by a model that never saw it during training.
    # With such a small dataset this is much fairer than one random split.
    k = 5
    folds = k_folds(len(texts), k)
    tp = fp = fn = tn = 0
    wrong = []
    fold_acc = []
    for f in range(k):
        test_idx = set(folds[f])
        Xtr = [t for i, t in enumerate(texts) if i not in test_idx]
        ytr = [l for i, l in enumerate(labels) if i not in test_idx]
        model = NaiveBayes().fit(Xtr, ytr)

        ok = 0
        for i in folds[f]:
            x, y = texts[i], labels[i]
            p = model.predict(x)
            ok += p == y
            if p == "pos" and y == "pos": tp += 1
            elif p == "pos" and y == "neg": fp += 1
            elif p == "neg" and y == "pos": fn += 1
            else: tn += 1
            if p != y:
                wrong.append((x, y, p))
        fold_acc.append(ok / len(folds[f]))

    total = tp + fp + fn + tn
    print(f"sentences: {total}  folds: {k}")
    print("accuracy per fold:", "  ".join(f"{a:.0%}" for a in fold_acc))
    print(f"overall accuracy: {(tp + tn) / total:.2%}")
    print(f"precision (pos): {tp / (tp + fp):.2f}   recall (pos): {tp / (tp + fn):.2f}\n")

    model = NaiveBayes().fit(texts, labels)  # final model on all data
    print("confusion matrix")
    print("            pred pos  pred neg")
    print(f"actual pos  {tp:>8}  {fn:>8}")
    print(f"actual neg  {fp:>8}  {tn:>8}\n")

    if wrong:
        print(f"some mistakes ({len(wrong)} total):")
        for x, y, p in wrong[:10]:
            print(f"  '{x}'  (real: {y}, said: {p})")
        print()

    print("most positive words:", ", ".join(model.top_words("pos")))
    print("most negative words:", ", ".join(model.top_words("neg")))


if __name__ == "__main__":
    main()
