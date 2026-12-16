
"""Check whether reliable dates are available for temporal analysis."""

from pathlib import Path
import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "processed_complaints.csv"
METRICS_DIR = ROOT / "artifacts" / "metrics"

METRICS_DIR.mkdir(parents=True, exist_ok=True)

# Only these types of fields are considered possible date sources.
DATE_COLUMN_CANDIDATES = [
    "Date",
    "date",
    "Created_At",
    "created_at",
    "Timestamp",
    "timestamp",
    "Created",
    "created",
    "Tweet_Date",
    "tweet_date",
    "Complaint_Date",
    "complaint_date"
]

MIN_DATE_VALIDITY = 0.80


def check_temporal_information():
    print("=" * 60)
    print("PHASE 8: TEMPORAL DATA AVAILABILITY CHECK")
    print("=" * 60)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Processed dataset not found: {INPUT_FILE}")

    df = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8-sig",
        keep_default_na=False
    )

    selected_column = None
    selected_dates = None
    validity = 0.0

    for column in DATE_COLUMN_CANDIDATES:

        if column not in df.columns:
            continue

        parsed = pd.to_datetime(
            df[column],
            errors="coerce",
            utc=True
        )

        current_validity = float(parsed.notna().mean())

        if current_validity > validity:
            selected_column = column
            selected_dates = parsed
            validity = current_validity

    reliable = (
        selected_column is not None
        and validity >= MIN_DATE_VALIDITY
    )

    if reliable:

        dated = df.copy()
        dated["Analysis_Date"] = selected_dates

        dated = dated.dropna(subset=["Analysis_Date"])

        dated["Year"] = dated["Analysis_Date"].dt.year
        dated["Month"] = dated["Analysis_Date"].dt.to_period(
            "M"
        ).astype(str)

        yearly = (
            dated.groupby(["Year", "Label"])
            .size()
            .reset_index(name="Record_Count")
        )

        monthly = (
            dated.groupby(["Month", "Label"])
            .size()
            .reset_index(name="Record_Count")
        )

        yearly.to_csv(
            METRICS_DIR / "yearly_complaint_counts.csv",
            index=False,
            encoding="utf-8-sig"
        )

        monthly.to_csv(
            METRICS_DIR / "monthly_complaint_counts.csv",
            index=False,
            encoding="utf-8-sig"
        )

        report = {
            "temporal_analysis_available": True,
            "date_column": selected_column,
            "valid_date_percentage": round(validity * 100, 2),
            "records_with_valid_dates": int(dated.shape[0]),
            "total_records": int(df.shape[0]),
            "note": "Temporal counts were generated using the available date field."
        }

        print(f"Date column found: {selected_column}")
        print(f"Valid dates: {validity * 100:.2f}%")
        print("Yearly and monthly counts saved.")

    else:

        report = {
            "temporal_analysis_available": False,
            "date_column": selected_column,
            "valid_date_percentage": round(validity * 100, 2),
            "total_records": int(df.shape[0]),
            "note": (
                "The processed dataset does not contain a reliable date/time "
                "field. Monthly and yearly complaint trends cannot be "
                "calculated from this dataset."
            )
        }

        print("No reliable date/time field was found.")
        print("Monthly and yearly trend analysis is unavailable.")
        print("Category distribution analysis remains available.")

    with open(
        METRICS_DIR / "temporal_analysis_report.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    note = (
        "TEMPORAL ANALYSIS LIMITATION\n"
        "============================\n\n"
        "The selected public transport complaint dataset does not provide "
        "a reliable date/time field in the processed records.\n\n"
        "Therefore, this project does not calculate or present monthly, "
        "yearly, or chronological complaint trends using this dataset.\n\n"
        "The project analyzes complaint category distributions and "
        "differences between complaint types instead. No dates have been "
        "invented or inferred from record order.\n"
    )

    with open(
        METRICS_DIR / "temporal_analysis_limitation.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(note)

    print(f"\nTemporal report saved: {METRICS_DIR / 'temporal_analysis_report.json'}")
    print(f"Limitation note saved: {METRICS_DIR / 'temporal_analysis_limitation.txt'}")

    return report


if __name__ == "__main__":
    check_temporal_information()
