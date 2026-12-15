# Entertainment Review Analyzer
 
![CI](https://github.com/imvaibhavx/tvgirl/actions/workflows/ci.yml/badge.svg)
 
An end-to-end MLOps project that collects Steam game reviews, scores their sentiment, tags what players are talking about (bugs, performance, story, and so on), and serves the results through a containerized API.
 
**Live demo:** https://tvgirl.onrender.com (interactive API docs open at the root)
**Experiment tracking:** https://dagshub.com/imvaibhavx/tvgirl
 
> The demo runs on Render's free tier, which sleeps after 15 minutes without traffic. The first request after a quiet period can take about a minute to wake it up.
 
![API docs](docs/images/api-docs.png)
 
## What it does
 
- Pulls reviews for four games (Baldur's Gate 3, Elden Ring, Cyberpunk 2077, Dota 2) from Steam on a daily schedule.
- Predicts whether a review is positive or negative, and tags it with the aspects it mentions.
- Summarizes each game: overall sentiment, plus for every aspect how often it is mentioned and how much more negative those reviews are than the game overall (`lift`).
 
```
GET  /games              list of games
GET  /game/{name}        sentiment + aspect summary for one game
POST /analyze            sentiment + aspects for any review text
GET  /health             liveness check
```
 
Example (`/game/Elden Ring`, shortened):
 
```json
{
  "game": "Elden Ring",
  "reviews": 1032,
  "model_positive_pct": 92.1,
  "steam_thumbs_up_pct": 95.1,
  "aspects": [
    {"aspect": "gameplay", "mentions": 256, "negative_pct": 12.5, "lift": 1.57},
    {"aspect": "performance", "mentions": 16, "negative_pct": 25.0, "lift": 3.15}
  ]
}
```
 
## Architecture
 
```
Steam API -> Airflow (daily DAG) -> Postgres -> cleaning
                                        |
                       DVC-versioned data (remote on DagsHub)
                                        |
        train / evaluate (scikit-learn, Hugging Face) -> MLflow on DagsHub
                                        |
                  best model exported as a 155 KB file
                                        |
   batch job writes per-game summaries -> FastAPI -> Docker -> Render
                                        |
                  GitHub Actions: tests + image build + smoke test
```
 
| Stage | Tools |
|---|---|
| Ingestion and scheduling | Airflow, Postgres, Docker Compose |
| Data versioning | DVC (remote on DagsHub) |
| Experiments and model registry | MLflow on DagsHub |
| Models | scikit-learn (TF-IDF + logistic regression), Hugging Face DistilBERT |
| Serving | FastAPI, Docker |
| CI and deployment | GitHub Actions, Render |
 
## Data
 
- Source: Steam's review API for four games, collected daily by an Airflow DAG into Postgres.
- Cleaning: reviews under 20 characters are dropped, mostly non-English text is filtered out, and text is truncated to 1,000 characters.
- Labels: Steam's thumbs-up / thumbs-down vote. About 89% of reviews are positive, so accuracy alone is misleading. Models are judged on the negative class.
- Evaluation uses a frozen, stratified train/test split (2,185 / 547 reviews, about 11% negative in both), tracked with DVC so every result can be tied to an exact data version.
 
## Models and results
 
All numbers are on the same 547-review test set, which contains only about 60 negative reviews.
 
| Model | Accuracy | Negative precision | Negative recall | **Negative F1** | Macro F1 |
|---|---|---|---|---|---|
| DistilBERT, pretrained on movie sentences | 0.753 | 0.291 | 0.867 | 0.435 | 0.639 |
| **TF-IDF + logistic regression (shipped)** | 0.887 | 0.486 | 0.567 | **0.523** | 0.729 |
| DistilBERT, fine-tuned on this data | 0.899 | 0.536 | 0.617 | 0.574 | 0.758 |
 
What I took from it:
 
- **The pretrained model over-flags negatives.** It treats gaming slang ("brutal", "addictive", "this game ruined my life") as complaints, so it catches 87% of negatives but is wrong about 7 times in 10 when it predicts one. This is a domain mismatch, since it was trained on movie text.
- **A small model trained on in-domain data beat it** (negative F1 0.435 to 0.523).
- **Tuning did not help.** A 5-fold cross-validated sweep over 24 TF-IDF settings gave a cross-validated negative F1 of 0.478 and picked the settings I had already used. The top settings were tied within noise, so the limit is the data and not the knobs.
- **Fine-tuning DistilBERT scored higher (0.574 vs 0.523), but the gap is about three reviews' worth on a test set with roughly 60 negatives, so I treat the two as tied.**
- **I shipped TF-IDF.** The model file is 155 KB against about 260 MB for the fine-tuned transformer, it answers in milliseconds on a free 512 MB server, and it scored the same within noise.
 
Every run, including the ones that lost, is logged in MLflow on DagsHub.
 
## Design decisions
 
- **Precomputed summaries instead of a live database in production.** The free hosting tier has no database, and republishing Steam users' review text is not something I want to do. A batch job (`src/models/build_summaries.py`) scores all stored reviews and writes aggregates only to `artifacts/game_summaries.json`, which the API serves. `/analyze` still runs the model live.
- **Slim API image.** The API installs only what it needs (`requirements-api.txt`: no PyTorch, no training code), pinned to the scikit-learn version the model was trained with so the pickled model loads cleanly.
- **Model chosen on evidence, not size.** I kept the simpler model because the extra accuracy was within noise.
- **Hosting.** I wanted a $0, no-card deployment. Hugging Face Docker Spaces turned out to be paid-only for free accounts, and AWS needs more setup and a card, so the container runs on Render's free tier. The Dockerfile is portable, and moving it to AWS or another host is a configuration change. For production I would run Postgres on a managed database such as RDS.
 
## Known limitations
 
- **Sarcasm and context.** The model sees words, not world knowledge. A review calling Elden Ring "easy and bright" comes back about 80% positive with no aspect tags. Catching that takes a large language model, which is too heavy to deploy here. Aggregates over hundreds of reviews are much less affected than a single review.
- **Noisy labels.** The thumbs vote and the text sometimes disagree ("best game ever, too hard to get into" is a thumbs-down). Some model errors are the label's fault.
- **Keyword aspect tags detect a mention, not a complaint.** They also miss typos and unusual phrasing. Combining each tag with the sentiment score (`lift`) helps, but `lift` is unreliable below roughly 10-15 mentions, so ignore aspects with few mentions.
- **Small test set.** About 60 negative reviews means differences of a point or two are noise.
- **Summary numbers are slightly optimistic.** Roughly the first 500 reviews per game were in the model's training data. Newer reviews it has not seen are the fairer test.
- **Games only so far.** The original plan included movies and shows, but the TMDB site was unreachable from my network, so version 1 covers Steam games only.
 
## Run it locally
 
```bash
git clone https://github.com/imvaibhavx/tvgirl.git
cd tvgirl
```
 
**API only** (needs no database):
 
```bash
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements-api.txt
uvicorn src.api.main:app --reload
# open http://127.0.0.1:8000/docs
```
 
**API in Docker:**
 
```bash
docker build -t review-api .
docker run -p 8000:8000 review-api
```
 
**Full pipeline** (Postgres, Airflow and the API; copy `.env.example` to `.env` and fill it in first):
 
```bash
docker compose up -d
# Airflow UI: http://localhost:8080
```
 
**Tests:**
 
```bash
pip install pytest httpx
python -m pytest -q
```
 
**Models** (needs Postgres running and `data/processed/` from `dvc pull`, which requires DagsHub credentials, or run `python -m src.models.make_splits` after loading data):
 
```bash
python -m src.models.evaluate        # pretrained baseline
python -m src.models.train_tfidf     # TF-IDF + logistic regression
python -m src.models.sweep           # cross-validated sweep, registers the best model
python -m src.models.finetune        # DistilBERT fine-tuning (GPU recommended)
```
 
## Repository layout
 
```
dags/            Airflow DAG (Steam -> Postgres)
src/ingestion/   Steam fetcher and Postgres loader
src/models/      training, evaluation, aspect tagging, summaries, export
src/api/         FastAPI service
artifacts/       exported model and per-game summaries
tests/           API and tagger tests
.github/         CI workflow
```
 
## Roadmap
 
- A designed front end for browsing games and aspects
- Movies and shows from a source that is reachable
- Monitoring and drift checks on incoming reviews
- Embedding-based aspect tagging, scored against a hand-labeled evaluation set
- Live ingestion and scheduled summary rebuilds in the cloud
 