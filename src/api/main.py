import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import psycopg2
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models.aspects import tag_aspects

load_dotenv()

MODEL_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "model.joblib"
state = {}

def get_conn():
    return psycopg2.connect(
        host=os.getenv("WAREHOUSE_HOST", "localhost"),
        port=int(os.getenv("WAREHOUSE_PORT", 5433)),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD"),
        dbname=os.getenv("POSTGRES_DB"),
    )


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

@app.get("/game/{name}")
def game_summary(name: str):
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT item_name, text, voted_up FROM reviews "
                "WHERE source = 'steam' AND item_name ILIKE %s",
                (f"%{name}%",),  # parameterized, so user input can't inject SQL
            )
            rows = cur.fetchall()
    finally:
        conn.close()

    if not rows:
        raise HTTPException(status_code=404, detail=f"No reviews found for '{name}'")
    names = sorted({r[0] for r in rows})
    if len(names) > 1:
        raise HTTPException(status_code=400, detail=f"Ambiguous name, matches: {names}")

    texts = [r[1] for r in rows]
    probs = state["model"].predict_proba(texts)[:, state["pos_idx"]].tolist()

    stats = {}
    for text, p in zip(texts, probs):
        for a in tag_aspects(text):
            s = stats.setdefault(a, {"mentions": 0, "negative": 0})
            s["mentions"] += 1
            s["negative"] += int(p < 0.5)

    aspects = sorted(
        (
            {"aspect": a, "mentions": s["mentions"],
             "negative_pct": round(100 * s["negative"] / s["mentions"], 1)}
            for a, s in stats.items()
        ),
        key=lambda d: d["mentions"],
        reverse=True,
    )
    n = len(rows)
    return {
        "game": names[0],
        "reviews": n,
        "model_positive_pct": round(100 * sum(p >= 0.5 for p in probs) / n, 1),
        "steam_thumbs_up_pct": round(100 * sum(r[2] for r in rows) / n, 1),
        "aspects": aspects,
    }