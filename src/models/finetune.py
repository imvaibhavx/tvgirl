import copy

import mlflow
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.models.baseline import MODEL
from src.models.evaluate import score

PARAMS = {"epochs": 3, "lr": 2e-5, "batch_size": 16, "max_length": 128, "seed": 42}
DEV = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = DEV == "cuda"


def make_loader(texts, labels, tok, shuffle):
    data = list(zip(texts, labels))

    def collate(batch):
        t, y = zip(*batch)
        enc = tok(list(t), truncation=True, max_length=PARAMS["max_length"],
                  padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([int(v) for v in y])
        return enc

    return DataLoader(data, batch_size=PARAMS["batch_size"],
                      shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict_ft(model, loader):
    model.eval()
    preds = []
    for batch in loader:
        batch = {k: v.to(DEV) for k, v in batch.items() if k != "labels"}
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP):
            logits = model(**batch).logits
        preds += (logits.argmax(-1) == 1).cpu().tolist()
    return preds


if __name__ == "__main__":
    torch.manual_seed(PARAMS["seed"])
    mlflow.set_experiment("steam-sentiment")

    train = pd.read_csv("data/processed/train.csv")
    test = pd.read_csv("data/processed/test.csv")
    tr, val = train_test_split(train, test_size=0.15, random_state=42,
                               stratify=train["voted_up"])

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).to(DEV)

    tr_loader = make_loader(tr["text"], tr["voted_up"], tok, True)
    val_loader = make_loader(val["text"], val["voted_up"], tok, False)
    test_loader = make_loader(test["text"], test["voted_up"], tok, False)

    n_pos = int(tr["voted_up"].sum())
    n_neg = len(tr) - n_pos
    weights = torch.tensor([len(tr) / (2 * n_neg), len(tr) / (2 * n_pos)],
                           dtype=torch.float, device=DEV)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=PARAMS["lr"], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    best_f1, best_state = -1.0, None
    with mlflow.start_run(run_name="distilbert-finetuned"):
        mlflow.log_params({"model": MODEL, "type": "finetuned", "class_weights": "balanced",
                           "train_rows": len(tr), "val_rows": len(val),
                           "test_rows": len(test), **PARAMS})
        for epoch in range(PARAMS["epochs"]):
            model.train()
            total = 0.0
            for batch in tr_loader:
                batch = {k: v.to(DEV) for k, v in batch.items()}
                labels = batch.pop("labels")
                opt.zero_grad()
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP):
                    logits = model(**batch).logits
                loss = loss_fn(logits.float(), labels)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                total += loss.item()

            vm = score(val["voted_up"], predict_ft(model, val_loader))
            mlflow.log_metric("train_loss", total / len(tr_loader), step=epoch)
            mlflow.log_metric("val_neg_f1", vm["neg_f1"], step=epoch)
            print(f"epoch {epoch + 1}: loss {total / len(tr_loader):.3f}, "
                  f"val neg_f1 {vm['neg_f1']:.3f}")
            if vm["neg_f1"] > best_f1:
                best_f1 = vm["neg_f1"]
                best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        metrics = score(test["voted_up"], predict_ft(model, test_loader))  # test used once
        mlflow.log_metrics(metrics)
        mlflow.log_metric("best_val_neg_f1", best_f1)
        mlflow.log_artifact("data/processed.dvc")
        model.save_pretrained("models/distilbert-ft")
        tok.save_pretrained("models/distilbert-ft")
        print("TEST:", {k: round(float(v), 3) for k, v in metrics.items()})