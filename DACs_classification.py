"""
CSE 5120 Assignment 1
Train and evaluate Support Vector Machine (SVM) and Random Forest (RF)
models for DACs classification using the disadvantaged communities dataset.
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.svm import SVC


DATA_FILE = "disadvantaged_communities.csv"
TARGET_COL = "CES 4.0 Percentile Range"
TEST_SIZE = 0.20
RANDOM_STATE = 42
MISSINGNESS_DROP_THRESHOLD = 0.20
SVM_MODEL_FILE = "SvmClassifier.sav"
RF_MODEL_FILE = "RfClassifier.sav"


@dataclass
class ModelResult:
    name: str
    accuracy: float
    precision_weighted: float
    recall_weighted: float
    specificity_macro: float
    confusion_matrix_df: pd.DataFrame


def get_base_dir() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def resolve_path(filename: str) -> str:
    return os.path.join(get_base_dir(), filename)


def load_dataset(csv_path: str | None = None) -> pd.DataFrame:
    path = csv_path or resolve_path(DATA_FILE)
    return pd.read_csv(path)


def show_basic_statistics(df: pd.DataFrame) -> None:
    print("=" * 80)
    print("Dataset overview")
    print("=" * 80)
    print(f"Dataset size: {df.shape}")
    print("\nColumn names:")
    for idx, col in enumerate(df.columns, start=1):
        print(f"{idx:>2}. {col}")

    print("\nTarget class distribution:")
    class_counts = df[TARGET_COL].value_counts(dropna=False).sort_index()
    print(class_counts.to_string())

    print("\nTarget class percentage distribution:")
    class_pct = (df[TARGET_COL].value_counts(normalize=True, dropna=False).sort_index() * 100).round(2)
    print(class_pct.to_string())


def clean_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    cleaned = df.copy()
    missing_fraction = cleaned.isna().mean()
    columns_to_drop = missing_fraction[missing_fraction > MISSINGNESS_DROP_THRESHOLD].index.tolist()

    if columns_to_drop:
        print("\nDropping columns with >20% missing values:")
        print(columns_to_drop)
        cleaned = cleaned.drop(columns=columns_to_drop)
    else:
        print("\nNo columns exceeded the 20% missing-value threshold.")

    if cleaned[TARGET_COL].isna().any():
        cleaned = cleaned.dropna(subset=[TARGET_COL]).copy()

    return cleaned, columns_to_drop


def get_feature_lists(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    categorical_cols = X.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()
    numeric_cols = [col for col in X.columns if col not in categorical_cols]
    return numeric_cols, categorical_cols


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=[TARGET_COL]).copy()
    y = df[TARGET_COL].copy()
    return X, y


# Create a reproducible stratified 80/20 train-test split.
def build_splits(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X, y = split_features_target(df)
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def prepare_train_test_data(csv_path: str | None = None) -> Dict[str, object]:
    raw_df = load_dataset(csv_path)
    cleaned_df, dropped_columns = clean_dataset(raw_df)
    X_train, X_test, y_train, y_test = build_splits(cleaned_df)
    numeric_cols, categorical_cols = get_feature_lists(X_train)

    return {
        "raw_df": raw_df,
        "cleaned_df": cleaned_df,
        "dropped_columns": dropped_columns,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
    }


def create_svm_pipeline(numeric_cols: List[str], categorical_cols: List[str]) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="mean")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                            ),
                        ),
                    ]
                ),
                categorical_cols,
            ),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                SVC(
                    kernel="rbf",
                    C=100.0,
                    gamma="scale",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def create_rf_pipeline(numeric_cols: List[str], categorical_cols: List[str]) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(steps=[("imputer", SimpleImputer(strategy="mean"))]),
                numeric_cols,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                            ),
                        ),
                    ]
                ),
                categorical_cols,
            ),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=10, random_state=RANDOM_STATE)),
        ]
    )


def multiclass_specificity(y_true: pd.Series, y_pred: np.ndarray, labels: List[str]) -> float:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    total = cm.sum()
    class_specificities = []

    for i in range(len(labels)):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = total - tp - fn - fp
        denom = tn + fp
        class_specificities.append(tn / denom if denom else 0.0)

    return float(np.mean(class_specificities))


def evaluate_model(name: str, model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> ModelResult:
    labels = sorted(y_test.unique())
    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)

    return ModelResult(
        name=name,
        accuracy=accuracy_score(y_test, y_pred),
        precision_weighted=precision_score(y_test, y_pred, average="weighted", zero_division=0),
        recall_weighted=recall_score(y_test, y_pred, average="weighted", zero_division=0),
        specificity_macro=multiclass_specificity(y_test, y_pred, labels),
        confusion_matrix_df=cm_df,
    )


def print_model_result(result: ModelResult) -> None:
    print("\n" + "=" * 88)
    print(f"{result.name} results")
    print("=" * 88)
    print(f"Accuracy              : {result.accuracy:0.4f}")
    print(f"Precision (weighted)  : {result.precision_weighted:0.4f}")
    print(f"Recall (weighted)     : {result.recall_weighted:0.4f}")
    print(f"Specificity (macro)   : {result.specificity_macro:0.4f}")
    print("\nConfusion matrix:")
    print(result.confusion_matrix_df.to_string())


def save_model(model: Pipeline, filename: str) -> None:
    out_path = resolve_path(filename)
    with open(out_path, "wb") as file_obj:
        pickle.dump(model, file_obj)
    print(f"Saved model to: {out_path}")


def train_models(csv_path: str | None = None, verbose: bool = True) -> Tuple[ModelResult, ModelResult]:
    prepared = prepare_train_test_data(csv_path=csv_path)
    raw_df = prepared["raw_df"]
    X_train = prepared["X_train"]
    X_test = prepared["X_test"]
    y_train = prepared["y_train"]
    y_test = prepared["y_test"]
    numeric_cols = prepared["numeric_cols"]
    categorical_cols = prepared["categorical_cols"]
    dropped_columns = prepared["dropped_columns"]

    if verbose:
        show_basic_statistics(raw_df)
        print(f"\nTrain/test split: {1 - TEST_SIZE:0.0%}/{TEST_SIZE:0.0%}")
        print(f"Training samples: {len(X_train)}")
        print(f"Testing samples : {len(X_test)}")
        print(f"Dropped columns : {dropped_columns if dropped_columns else 'None'}")
        print(f"Numeric columns : {len(numeric_cols)}")
        print(f"Categorical columns: {len(categorical_cols)}")

    svm_model = create_svm_pipeline(numeric_cols, categorical_cols)
    svm_model.fit(X_train, y_train)
    svm_result = evaluate_model("Support Vector Machine", svm_model, X_test, y_test)
    print_model_result(svm_result)
    save_model(svm_model, SVM_MODEL_FILE)

    rf_model = create_rf_pipeline(numeric_cols, categorical_cols)
    rf_model.fit(X_train, y_train)
    rf_result = evaluate_model("Random Forest", rf_model, X_test, y_test)
    print_model_result(rf_result)
    save_model(rf_model, RF_MODEL_FILE)

    return svm_result, rf_result


def main() -> None:
    train_models(verbose=True)


if __name__ == "__main__":
    main()