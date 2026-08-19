"""
CSE 5120 Assignment 1
Load the saved SVM and Random Forest models and evaluate them on the
held-out test set created by DACs_classification.py.
"""

from __future__ import annotations

import argparse
import os
import pickle
from typing import Dict

from DACs_classification import (
    RF_MODEL_FILE,
    SVM_MODEL_FILE,
    evaluate_model,
    prepare_train_test_data,
    print_model_result,
    resolve_path,
)


def load_saved_model(model_path: str):
    with open(model_path, "rb") as file_obj:
        return pickle.load(file_obj)


def evaluate_saved_models(model_choice: str = "all") -> Dict[str, object]:
    # Recreate the same deterministic held-out test split used during training.
    prepared = prepare_train_test_data()
    X_test = prepared["X_test"]
    y_test = prepared["y_test"]

    results: Dict[str, object] = {}

    if model_choice in ("svm", "all"):
        svm_path = resolve_path(SVM_MODEL_FILE)
        if not os.path.exists(svm_path):
            raise FileNotFoundError(
                f"Saved SVM model not found: {svm_path}. Run DACs_classification.py first."
            )
        svm_model = load_saved_model(svm_path)
        svm_result = evaluate_model("Support Vector Machine", svm_model, X_test, y_test)
        print_model_result(svm_result)
        results["svm"] = svm_result

    if model_choice in ("rf", "all"):
        rf_path = resolve_path(RF_MODEL_FILE)
        if not os.path.exists(rf_path):
            raise FileNotFoundError(
                f"Saved Random Forest model not found: {rf_path}. Run DACs_classification.py first."
            )
        rf_model = load_saved_model(rf_path)
        rf_result = evaluate_model("Random Forest", rf_model, X_test, y_test)
        print_model_result(rf_result)
        results["rf"] = rf_result

    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Load saved disadvantaged communities classifiers and evaluate them on the "
            "held-out test set generated with DACs_classification.py helper functions."
        )
    )
    parser.add_argument(
        "--model",
        choices=["svm", "rf", "all"],
        default="all",
        help="Choose which saved model to evaluate.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    evaluate_saved_models(model_choice=args.model)


if __name__ == "__main__":
    main()