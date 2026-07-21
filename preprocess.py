"""
Shared text-cleaning utilities used by the training notebook and the FastAPI app.
Matches the cleaning pipeline from the Spam Email Classification project notebook.
"""

from __future__ import annotations

import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

for _pkg in ("stopwords", "punkt", "punkt_tab", "wordnet", "omw-1.4"):
    nltk.download(_pkg, quiet=True)

_STOP_WORDS = set(stopwords.words("english"))
_LEMMATIZER = WordNetLemmatizer()


def clean_text(text: str) -> str:
    """Full text cleaning pipeline used at train and inference time.

    Steps
    -----
    1. Lowercase
    2. Strip URLs
    3. Strip digits
    4. Strip punctuation
    5. Tokenize
    6. Drop stop-words and single-character tokens
    7. Lemmatize (verb POS)
    8. Re-join tokens
    """
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in _STOP_WORDS and len(t) > 1]
    tokens = [_LEMMATIZER.lemmatize(t, pos="v") for t in tokens]
    return " ".join(tokens)
