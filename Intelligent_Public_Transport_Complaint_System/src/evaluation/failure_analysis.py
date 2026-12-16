
"""Identify incorrect predictions and disagreements between models."""

from pathlib import Path

import pandas as pd

from evaluate import load_predictions

ROOT = Path(__file__).resolve().parents[2]

PREDICTION_DIR = ROOT / "artifacts" / "predictions"
METRICS_DIR = ROOT / "artifacts" / "metrics"

METRICS_DIR.mkdir(parents=True, exist_ok=True)


def analyze_failures(predictions):

    tfidf = predictions["TF-IDF"].copy()
    sbert = predictions["Sentence-BERT"].copy()

    # Both dataframes are already sorted and verified by Record_ID.
    result = tfidf[
        ["Record_ID", "Actual_Category", "Predicted_Category"]
    ].rename(
        columns={"Predicted_Category": "TFIDF_Prediction"}
    )

    result["SBERT_Prediction"] = sbert["Predicted_Category"].to_numpy()

    result["TFIDF_Correct"] = (
        result["TFIDF_Prediction"] == result["Actual_Category"]
    )

    result["SBERT_Correct"] = (
        result["SBERT_Prediction"] == result["Actual_Category"]
    )

    result["Models_Agree"] = (
        result["TFIDF_Prediction"] == result["SBERT_Prediction"]
    )

    result["Failure_Type"] = "Both models correct"

    result.loc[
        ~result["TFIDF_Correct"] & result["SBERT_Correct"],
        "Failure_Type"
    ] = "Only TF-IDF incorrect"

    result.loc[
        result["TFIDF_Correct"] & ~result["SBERT_Correct"],
        "Failure_Type"
    ] = "Only Sentence-BERT incorrect"

    result.loc[
        ~result["TFIDF_Correct"] & ~result["SBERT_Correct"],
        "Failure_Type"
    ] = "Both models incorrect"

    # Include original test text for manual error inspection.
    test_file = ROOT / "data" / "splits" / "test.csv"

    test_data = pd.read_csv(
        test_file,
        encoding="utf-8-sig",
        keep_default_na=False
    )

    if "Cleaned_Tweet" in test_data.columns:
        text_data = test_data[
            ["Record_ID", "Cleaned_Tweet"]
        ]

        result = result.merge(
            text_data,
            on="Record_ID",
            how="left",
            validate="one_to_one"
        )

    result.to_csv(
        METRICS_DIR / "failure_analysis.csv",
        index=False,
        encoding="utf-8-sig"
    )

    incorrect = result[
        ~result["TFIDF_Correct"] | ~result["SBERT_Correct"]
    ].copy()

    incorrect.to_csv(
        METRICS_DIR / "incorrect_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    disagreements = result[
        ~result["Models_Agree"]
    ].copy()

    disagreements.to_csv(
        METRICS_DIR / "model_disagreements.csv",
        index=False,
        encoding="utf-8-sig"
    )

    both_wrong = result[
        ~result["TFIDF_Correct"] & ~result["SBERT_Correct"]
    ]

    print("\nFAILURE ANALYSIS")
    print("=" * 55)

    print(f"Total test records: {len(result)}")
    print(
        f"Both models correct: "
        f"{(result['TFIDF_Correct'] & result['SBERT_Correct']).sum()}"

    )
    print(f"TF-IDF incorrect: {(~result['TFIDF_Correct']).sum()}")
    print(f"Sentence-BERT incorrect: {(~result['SBERT_Correct']).sum()}")
    print(f"Both models incorrect: {len(both_wrong)}")
    print(f"Model disagreements: {len(disagreements)}")

    print("\nFailure types:")
    print(result["Failure_Type"].value_counts())

    print("\nSaved:")
    print(METRICS_DIR / "failure_analysis.csv")
    print(METRICS_DIR / "incorrect_predictions.csv")
    print(METRICS_DIR / "model_disagreements.csv")

    return result


if __name__ == "__main__":
    prediction_data = load_predictions()
    analyze_failures(prediction_data)
