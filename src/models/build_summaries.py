import json
from datetime import date
from pathlib import Path

import joblib

from src.ingestion.load import connect
from src.models.aspects import tag_aspects

ART = Path("artifacts")


def summarize(game, rows, model, pos_idx):
    texts = [r[0] for r in rows]
    probs = model.predict_proba(texts)[:, pos_idx]
    n = len(rows)
    neg_rate = float((probs < 0.5).mean())
    stats = {}
    for text, p in zip(texts, probs):
        for a in tag_aspects(text):
            s = stats.setdefault(a, [0, 0])
            s[0] += 1
            s[1] += int(p < 0.5)
    aspects = []
    for a, (mentions, neg) in stats.items():
        pct = neg / mentions
        aspects.append({
            "aspect": a,
            "mentions": mentions,
            "negative_pct": round(100 * pct, 1),
            # lift = how much more negative this aspect is than the game overall
            "lift": round(pct / neg_rate, 2) if neg_rate else None,
        })
    aspects.sort(key=lambda d: d["mentions"], reverse=True)
    return {
        "game": game,
        "reviews": n,
        "model_positive_pct": round(100 * (1 - neg_rate), 1),
        "steam_thumbs_up_pct": round(100 * sum(r[1] for r in rows) / n, 1),
        "aspects": aspects,
    }


if __name__ == "__main__":
    model = joblib.load(ART / "model.joblib")
    pos_idx = list(model.classes_).index(True)
    with connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT item_name, text, voted_up FROM reviews WHERE source = 'steam'")
        data = cur.fetchall()

    by_game = {}
    for name, text, up in data:
        by_game.setdefault(name, []).append((text, up))

    out = {
        "generated_at": date.today().isoformat(),
        "games": {n: summarize(n, rows, model, pos_idx) for n, rows in by_game.items()},
    }
    (ART / "game_summaries.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for n, g in out["games"].items():
        print(f"{n}: {g['reviews']} reviews, {len(g['aspects'])} aspects")
