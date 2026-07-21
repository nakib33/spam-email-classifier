"""
Spam Email Classification API
FastAPI backend that serves the trained TF-IDF + Logistic Regression model
and a lightweight HTML front-end.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from preprocess import clean_text

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "spam_classifier.joblib"
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

bundle: dict[str, Any] | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global bundle
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model not found at {MODEL_PATH}. "
            "Run spam_email_classification.ipynb first to train and save the model."
        )
    bundle = joblib.load(MODEL_PATH)
    print(
        f"Loaded model: {bundle.get('model_name')} | "
        f"features: {bundle.get('n_features'):,} | "
        f"accuracy: {bundle.get('test_accuracy', 0):.4f}"
    )
    yield
    bundle = None


app = FastAPI(
    title="Spam Email Classification API",
    description=(
        "Binary spam/ham classifier trained on the SMS Spam Collection dataset "
        "using TF-IDF features and Logistic Regression."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Raw email / SMS text to classify",
        examples=["Congratulations! You have won a FREE iPhone. Click here to claim."],
    )


class PredictResponse(BaseModel):
    label: str
    is_spam: bool
    probability_spam: float
    probability_ham: float
    confidence_pct: float
    cleaned_message: str
    model_name: str
    char_count: int
    word_count: int


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse, tags=["UI"])
async def home(request: Request):
    model_meta = {}
    if bundle:
        model_meta = {
            "model_name": bundle.get("model_name"),
            "n_features": bundle.get("n_features"),
            "test_accuracy": bundle.get("test_accuracy"),
            "test_f1": bundle.get("test_f1"),
            "test_auc": bundle.get("test_auc"),
        }
    return templates.TemplateResponse(
        request,
        "index.html",
        {"meta": model_meta},
    )


@app.get("/health", tags=["Health"])
def health():
    if bundle is None:
        return {"status": "degraded", "model_loaded": False}
    return {
        "status": "ok",
        "model_loaded": True,
        "model_name": bundle.get("model_name"),
        "n_features": bundle.get("n_features"),
        "test_accuracy": bundle.get("test_accuracy"),
        "test_f1": bundle.get("test_f1"),
        "test_auc": bundle.get("test_auc"),
        "train_rows": bundle.get("train_rows"),
        "test_rows": bundle.get("test_rows"),
    }


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
def predict(payload: PredictRequest):
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    raw = payload.message.strip()
    if not raw:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    try:
        cleaned = clean_text(raw)
        vectorizer = bundle["vectorizer"]
        model = bundle["model"]
        features = vectorizer.transform([cleaned])
        pred = int(model.predict(features)[0])
        probs = model.predict_proba(features)[0]
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    # Convention from the notebook: ham=0, spam=1
    prob_ham = float(probs[0])
    prob_spam = float(probs[1])
    is_spam = pred == 1
    label = "SPAM" if is_spam else "HAM"
    confidence = max(prob_ham, prob_spam) * 100.0

    return PredictResponse(
        label=label,
        is_spam=is_spam,
        probability_spam=round(prob_spam, 4),
        probability_ham=round(prob_ham, 4),
        confidence_pct=round(confidence, 1),
        cleaned_message=cleaned,
        model_name=bundle.get("model_name", "Logistic Regression"),
        char_count=len(raw),
        word_count=len(raw.split()),
    )


@app.get("/examples", tags=["Info"])
def examples():
    return {
        "spam": [
            "Congratulations! You have won a FREE iPhone. Click here to claim your prize.",
            "WINNER!! As a valued network customer you have been selected to receive a £900 prize reward!",
            "Urgent! You have won a 1 week FREE membership. Call 09061701461 now.",
            "Free entry in 2 a wkly comp to win FA Cup final tkts. Text FA to 87121.",
        ],
        "ham": [
            "Hey, are you free tonight? Want to catch a movie?",
            "Your appointment with Dr. Smith is confirmed for Monday at 10:30 AM.",
            "Can you pick up some groceries on your way home please?",
            "The meeting is moved to 3pm. Let me know if that works for you.",
        ],
    }


@app.get("/metrics", tags=["Info"])
def metrics():
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return {
        "model_name": bundle.get("model_name"),
        "n_features": bundle.get("n_features"),
        "test_accuracy": bundle.get("test_accuracy"),
        "test_precision": bundle.get("test_precision"),
        "test_recall": bundle.get("test_recall"),
        "test_f1": bundle.get("test_f1"),
        "test_auc": bundle.get("test_auc"),
        "train_rows": bundle.get("train_rows"),
        "test_rows": bundle.get("test_rows"),
        "vectorizer": bundle.get("vectorizer_type"),
        "preprocessing": [
            "lowercase",
            "remove URLs",
            "remove digits",
            "remove punctuation",
            "tokenize",
            "remove stopwords",
            "lemmatize (verb)",
        ],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
