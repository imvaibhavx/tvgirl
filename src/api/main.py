import json
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi.responses import RedirectResponse
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models.aspects import tag_aspects

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = joblib.load(ARTIFACTS / "model.joblib")
    state["model"] = model
    state["pos_idx"] = list(model.classes_).index(True)
    state["summaries"] = json.loads(
        (ARTIFACTS / "game_summaries.json").read_text(encoding="utf-8")
    )
    yield
    state.clear()


app = FastAPI(title="Entertainment Review Analyzer", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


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


@app.get("/games")
def list_games():
    return sorted(state["summaries"]["games"])


@app.get("/game/{name}")
def game_summary(name: str):
    games = state["summaries"]["games"]
    matches = [g for g in games if name.lower() in g.lower()]
    if not matches:
        raise HTTPException(status_code=404, detail=f"No data for '{name}'")
    if len(matches) > 1:
        raise HTTPException(status_code=400, detail=f"Ambiguous name, matches: {matches}")
    return {**games[matches[0]], "generated_at": state["summaries"]["generated_at"]}
