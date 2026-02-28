import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
import joblib
import yaml

TRAIN_PATH = Path("data/processed/train.csv")
MODEL_DIR = Path("models")
MODEL_PATH = Path(MODEL_DIR / "model.pkl")

TARGET = "survived"


def main():
    df = pd.read_csv(TRAIN_PATH)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)

    max_iter = params["train"]["max_iter"]
    
    model = LogisticRegression(max_iter=max_iter)

    model.fit(X,y)

    MODEL_DIR.mkdir(parents=True,exist_ok=True)
    joblib.dump(model,MODEL_PATH)

    print("Training complete.")
    print(f"Model saved to {MODEL_PATH}")



if __name__ == "__main__":
    main()