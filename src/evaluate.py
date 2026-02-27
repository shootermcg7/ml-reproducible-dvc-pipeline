import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

TEST_PATH = Path("data/processed/test.csv")
MODEL_PATH = Path("models/model.pkl")
METRICS_DIR = Path("metrics")
METRICS_PATH = Path(METRICS_DIR / "metrics.json")

TARGET = "survived"


def main():
    df = pd.read_csv(TEST_PATH)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    model = joblib.load(MODEL_PATH)
    preds = model.predict(X)

    metrics = {
        "accuracy": float(accuracy_score(y,preds)),
        "precision": float(precision_score(y, preds, zero_division=0)),
        "recall": float(recall_score(y,preds,zero_division=0)),
        "f1": float(f1_score(y,preds,zero_division=0)),
        "n_test": int(len(y)),
    }

    METRICS_DIR.mkdir(parents=True,exist_ok=True)
    with open(METRICS_PATH,"w") as f:
        json.dump(metrics,f,indent=4)

    print("Evaluation complete.")
    print(f"Metrics saved to {METRICS_PATH}")
    print(metrics)


if __name__ == "__main__":
    main()