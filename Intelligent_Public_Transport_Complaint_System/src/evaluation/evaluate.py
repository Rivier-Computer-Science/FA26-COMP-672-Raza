
"""Calculate evaluation metrics for both classification models."""

from pathlib import Path
import json

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report
)

ROOT = Path(__file__).resolve().parents[2]

PREDICTION_DIR = ROOT / "artifacts" / "predictions"
METRICS_DIR = ROOT / "artifacts" / "metrics"

MODEL_FILES = {
    "TF-IDF": PREDICTION_DIR / "tfidf_test_predictions.csv",
    "Sentence-BERT": PREDICTION_DIR / "sbert_test_predictions.csv"
}

ACTUAL_COLUMN = "Actual_Category"
PREDICTED_COLUMN = "Predicted_Category"
ID_COLUMN = "Record_ID"


def load_predictions():
    """Load predictions and verify that both models used the same test data."""

    predictions = {}

    for model_name, file_path in MODEL_FILES.items():

        if not file_path.exists():
            raise FileNotFoundError(
                f"{model_name} prediction file not found: {file_path}"
            )

        df = pd.read_csv(
            file_path,
            encoding="utf-8-sig",
            keep_default_na=False
        )

        required = [
            ID_COLUMN,
            ACTUAL_COLUMN,
            PREDICTED_COLUMN
        ]

        missing = [column for column in required if column not in df.columns]

        if missing:
            raise ValueError(
                f"{model_name} file is missing columns: {missing}"
            )

        if df.empty:
            raise ValueError(f"{model_name} prediction file is empty.")

        if df[ID_COLUMN].duplicated().any():
            raise ValueError(
                f"Duplicate Record_ID values found in {model_name}."
            )

        if df[required].eq("").any().any():
            raise ValueError(
                f"Empty required values found in {model_name}."
            )

        predictions[model_name] = df

    tfidf = predictions["TF-IDF"].sort_values(ID_COLUMN).reset_index(drop=True)
    sbert = predictions["Sentence-BERT"].sort_values(ID_COLUMN).reset_index(drop=True)

    if not tfidf[ID_COLUMN].equals(sbert[ID_COLUMN]):
        raise ValueError(
            "The two prediction files do not contain identical test Record_IDs."
        )

    if not tfidf[ACTUAL_COLUMN].equals(sbert[ACTUAL_COLUMN]):
        raise ValueError(
            "Actual test labels do not match between the two models."
        )

    predictions["TF-IDF"] = tfidf
    predictions["Sentence-BERT"] = sbert

    print("Prediction files loaded successfully.")
    print(f"Test records checked: {len(tfidf)}")
    print("Record IDs match: PASSED")
    print("Actual labels match: PASSED")

    return predictions


def calculate_metrics(df):
    """Calculate overall and category-level metrics."""

    actual = df[ACTUAL_COLUMN].astype(str)
    predicted = df[PREDICTED_COLUMN].astype(str)

    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        actual,
        predicted,
        average="macro",
        zero_division=0
    )

    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            actual,
            predicted,
            average="weighted",
            zero_division=0
        )
    )

    report = classification_report(
        actual,
        predicted,
        output_dict=True,
        zero_division=0
    )

    overall = {
        "test_records": int(len(df)),
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1)
    }

    category_rows = []

    for category, values in report.items():

        if category in ("accuracy", "macro avg", "weighted avg"):
            continue

        category_rows.append({
            "Category": category,
            "Precision": values["precision"],
            "Recall": values["recall"],
            "F1-score": values["f1-score"],
            "Support": int(values["support"])
        })

    category_metrics = pd.DataFrame(category_rows)

    return overall, category_metrics


def save_evaluation_results(predictions):
    """Calculate and save model metrics."""

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    overall_results = {}
    category_results = {}

    for model_name, df in predictions.items():

        overall, categories = calculate_metrics(df)

        overall_results[model_name] = overall
        category_results[model_name] = categories

        print(f"\n{model_name} results:")
        for metric, value in overall.items():
            if metric == "test_records":
                print(f"{metric}: {value}")
            else:
                print(f"{metric}: {value:.4f}")

    comparison = pd.DataFrame(overall_results).T
    comparison.index.name = "Model"

    comparison.to_csv(
        METRICS_DIR / "model_comparison.csv",
        encoding="utf-8-sig"
    )

    combined_categories = []

    for model_name, df in category_results.items():
        copy = df.copy()
        copy.insert(0, "Model", model_name)
        combined_categories.append(copy)

    category_comparison = pd.concat(
        combined_categories,
        ignore_index=True
    )

    category_comparison.to_csv(
        METRICS_DIR / "category_metrics_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    with open(
        METRICS_DIR / "evaluation_results.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            overall_results,
            file,
            indent=4
        )

    print("\nEvaluation files saved:")
    print(METRICS_DIR / "model_comparison.csv")
    print(METRICS_DIR / "category_metrics_comparison.csv")
    print(METRICS_DIR / "evaluation_results.json")

    return overall_results, category_results


if __name__ == "__main__":
    prediction_data = load_predictions()
    save_evaluation_results(prediction_data)
