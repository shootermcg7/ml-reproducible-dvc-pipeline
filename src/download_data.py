import seaborn as sns
from pathlib import Path

def download():
    df = sns.load_dataset("titanic")

    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_dir / "titanic.csv", index=False)

    print("Titanic dataset saved to data/raw/titanic.csv")

if __name__ == "__main__":
    download()