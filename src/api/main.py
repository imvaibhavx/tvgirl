from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.models.aspects import tag_aspects

MODEL_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "model.joblib"
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = joblib.load(MODEL_PATH)
    state["model"] = model
    state["pos_idx"] = list(model.classes_).index(True)
    yield
    state.clear()


app = FastAPI(title="Entertainment Review Analyzer", lifespan=lifespan)


class Review(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
def analyze(review: Review):
    text = review.text[:1000]  # same truncation as training
    p_pos = float(state["model"].predict_proba([text])[0][state["pos_idx"]])
    return {
        "sentiment": "positive" if p_pos >= 0.5 else "negative",
        "positive_probability": round(p_pos, 3),
        "aspects": tag_aspects(text),
    }