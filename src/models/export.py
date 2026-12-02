from pathlib import Path

import joblib
import mlflow.sklearn
from dotenv import load_dotenv

load_dotenv()

OUT = Path("artifacts")
OUT.mkdir(exist_ok=True)

if __name__ == "__main__":
    model = mlflow.sklearn.load_model("models:/steam-sentiment-model/1")
    path = OUT / "model.joblib"
    joblib.dump(model, path, compress=3)
    print(f"saved {path} ({path.stat().st_size / 1024:.0f} KB)")
    print(model.predict(["great game, love it", "constant crashes, want a refund"]))