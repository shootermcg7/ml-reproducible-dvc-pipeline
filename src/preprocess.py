import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

RAW_PATH = Path("data/raw/titanic.csv")
OUT_DIR = Path("data/processed")

TARGET = "survived"

DROP_COLS = ["alive", "deck", "embark_town"] # drop leakage + sparse + redundant

NUMS_COLS = ["pclass", "age", "sibsp", "parch", "fare"]
CAT_COLS = ["sex","embarked","class","who"]
BOOL_COLS = ["adult_male","alone"]


def main(test_size: float = 0.2, random_state: int = 42) -> None:
    df = pd.read_csv(RAW_PATH)

    # Seperate target
    y = df[TARGET]
    X = df.drop(columns=[TARGET] + DROP_COLS)

    # Ensure booleans are 0/1
    for col in BOOL_COLS:
        X[col] = X[col].astype(int)

    # Train/test split (stratify keeps class balance similar)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state,stratify=y
    )

    # Pipelines for different column types
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore",sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMS_COLS),
            ("cat", categorical_pipe, CAT_COLS),
            ("bool", "passthrough", BOOL_COLS),
        ],
        remainder='drop'
    )

    # Fit only on train (prevents leakage)
    preprocessor.fit(X_train)

    # Transform train/test
    X_train_t = preprocessor.transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    #Build output column names
    cat_feature_names = preprocessor.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(CAT_COLS)
    feature_names = NUMS_COLS +  list(cat_feature_names) + BOOL_COLS
    
    train_df = pd.DataFrame(X_train_t, columns=feature_names)
    test_df = pd.DataFrame(X_test_t,columns=feature_names)

    # Add target back
    train_df[TARGET] = y_train.reset_index(drop=True).values
    test_df[TARGET] = y_test.reset_index(drop=True).values

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(OUT_DIR / "train.csv", index=False)
    test_df.to_csv(OUT_DIR / "test.csv", index=False)

    print("Preprocessing complete.")
    print(f"Saved: {OUT_DIR / 'train.csv'} ({train_df.shape})")
    print(f"Saved: {OUT_DIR / 'test.csv'} ({test_df.shape})")


if __name__ == "__main__":
    main()