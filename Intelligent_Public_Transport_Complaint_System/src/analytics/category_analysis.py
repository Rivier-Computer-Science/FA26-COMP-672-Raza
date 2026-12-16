
"""Analyze complaint categories and dataset distributions."""

from pathlib import Path
import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "processed_complaints.csv"
METRICS_DIR = ROOT / "artifacts" / "metrics"

METRICS_DIR.mkdir(parents=True, exist_ok=True)

NON_COMPLAINT = "non_complaint"


def load_dataset():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Processed dataset not found: {INPUT_FILE}")

    df = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8-sig",
        keep_default_na=False
    )

    required_columns = ["Record_ID", "Label", "Category"]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df.empty:
        raise ValueError("The processed dataset is empty.")

    print(f"Dataset loaded: {len(df)} records")
    return df


def analyze_binary_labels(df):
    """Calculate complaint and non-complaint distribution."""

    counts = df["Label"].value_counts().rename_axis(
        "Label"
    ).reset_index(name="Record_Count")

    counts["Percentage"] = (
        counts["Record_Count"] / len(df) * 100
    ).round(2)

    counts.to_csv(
        METRICS_DIR / "binary_label_distribution.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return counts


def analyze_all_categories(df):
    """Calculate the distribution of all final categories."""

    counts = df["Category"].value_counts().rename_axis(
        "Category"
    ).reset_index(name="Record_Count")

    counts["Percentage"] = (
        counts["Record_Count"] / len(df) * 100
    ).round(2)

    counts.to_csv(
        METRICS_DIR / "all_category_distribution.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return counts


def analyze_complaint_categories(df):
    """Analyze complaint categories without non-complaint records."""

    complaints = df[
        df["Label"].astype(str).str.lower() == "complaint"
    ].copy()

    if complaints.empty:
        raise ValueError("No complaint records were found.")

    counts = complaints["Category"].value_counts().rename_axis(
        "Category"
    ).reset_index(name="Complaint_Count")

    counts["Percentage"] = (
        counts["Complaint_Count"] / len(complaints) * 100
    ).round(2)

    counts["Cumulative_Percentage"] = (
        counts["Percentage"].cumsum()
    ).round(2)

    counts.to_csv(
        METRICS_DIR / "complaint_category_distribution.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return complaints, counts


def analyze_original_types(complaints):
    """Compare the original dataset categories for complaint records."""

    if "Original_Type" not in complaints.columns:
        print("Original_Type column not available. Skipping this analysis.")
        return pd.DataFrame()

    original_types = (
        complaints["Original_Type"]
        .replace("", "missing")
        .value_counts()
        .rename_axis("Original_Type")
        .reset_index(name="Complaint_Count")
    )

    original_types["Percentage"] = (
        original_types["Complaint_Count"]
        / len(complaints) * 100
    ).round(2)

    original_types.to_csv(
        METRICS_DIR / "original_type_distribution.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return original_types


def create_summary(df, binary_counts, all_categories, complaint_categories):
    """Save the main dataset statistics."""

    summary = {
        "total_records": int(len(df)),
        "complaint_records": int(
            (df["Label"].astype(str).str.lower() == "complaint").sum()
        ),
        "non_complaint_records": int(
            (df["Label"].astype(str).str.lower() == NON_COMPLAINT).sum()
        ),
        "number_of_categories": int(df["Category"].nunique()),
        "number_of_complaint_categories": int(
            complaint_categories["Category"].nunique()
        ),
        "most_common_complaint_category": str(
            complaint_categories.iloc[0]["Category"]
        ),
        "most_common_complaint_category_count": int(
            complaint_categories.iloc[0]["Complaint_Count"]
        )
    }

    with open(
        METRICS_DIR / "complaint_analytics_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nDATASET SUMMARY")
    print("=" * 50)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nBINARY LABEL DISTRIBUTION")
    print(binary_counts.to_string(index=False))

    print("\nCOMPLAINT CATEGORY DISTRIBUTION")
    print(complaint_categories.to_string(index=False))

    print("\nALL CATEGORY DISTRIBUTION")
    print(all_categories.to_string(index=False))

    print(f"\nAnalytics saved in: {METRICS_DIR}")

    return summary


def run_analysis():
    print("=" * 60)
    print("PHASE 8: COMPLAINT CATEGORY ANALYSIS")
    print("=" * 60)

    df = load_dataset()

    binary_counts = analyze_binary_labels(df)
    all_categories = analyze_all_categories(df)

    complaints, complaint_categories = analyze_complaint_categories(df)

    original_types = analyze_original_types(complaints)

    summary = create_summary(
        df,
        binary_counts,
        all_categories,
        complaint_categories
    )

    print("\nTop 10 original complaint types:")
    if not original_types.empty:
        print(original_types.head(10).to_string(index=False))

    print("\nCATEGORY ANALYSIS COMPLETED")

    return {
        "dataset": df,
        "complaints": complaints,
        "binary_counts": binary_counts,
        "all_categories": all_categories,
        "complaint_categories": complaint_categories,
        "original_types": original_types,
        "summary": summary
    }


if __name__ == "__main__":
    run_analysis()
