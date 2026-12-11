"""Sentiment analysis for Roman Urdu.

    >>> from roman_sentiment import predict
    >>> predict("khana bohat acha tha")
    'pos'
"""

__version__ = "1.0.0"

from .model import SentimentModel, default_model, load_csv  # noqa: F401
from .text import normalize, tokenize  # noqa: F401


def predict(text):
    """'pos' or 'neg' using the built-in model."""
    return default_model().predict(text)


def analyze(text):
    """Label, confidence and per-word scores using the built-in model."""
    return default_model().analyze(text)
