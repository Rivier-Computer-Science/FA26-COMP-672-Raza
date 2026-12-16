
from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "inidian_railway_complaint_tweets.csv"
)


def inspect_dataset():
    print("=" * 70)
    print("PHASE 2: DATASET INSPECTION")
    print("=" * 70)

    if not DATASET_PATH.exists():
        print(f"\nERROR: Dataset not found:\n{DATASET_PATH}")
        return

    try:
        df = pd.read_csv(DATASET_PATH)
    except Exception as error:
        print(f"\nERROR reading dataset: {error}")
        return

    # 1. Basic information
    print("\n1. DATASET INFORMATION")
    print("-" * 70)
    print(f"Dataset file: {DATASET_PATH.name}")
    print(f"Total records: {len(df)}")
    print(f"Total columns: {len(df.columns)}")

    # 2. Column names and data types
    print("\n2. COLUMN NAMES AND DATA TYPES")
    print("-" * 70)

    for column in df.columns:
        print(f"{column}: {df[column].dtype}")

    # 3. First records
    print("\n3. FIRST 10 RECORDS")
    print("-" * 70)
    print(df.head(10).to_string(index=False))

    # 4. Identify important columns
    print("\n4. IMPORTANT DATASET COLUMNS")
    print("-" * 70)

    for column in df.columns:
        print(f"Column: {column}")

        if column.lower() in ["tweet", "text", "complaint", "sentimenttext"]:
            print("Possible complaint text column")

        elif column.lower() in ["label", "sentiment", "is_complaint"]:
            print("Possible classification label column")

        elif column.lower() in ["type", "category", "complaint_type"]:
            print("Possible complaint category column")

        elif "date" in column.lower() or "time" in column.lower():
            print("Possible date/time column")

    # 5. Label distribution
    label_column = next(
        (
            column for column in df.columns
            if column.lower() in ["label", "sentiment", "is_complaint"]
        ),
        None
    )

    if label_column:
        print("\n5. LABEL DISTRIBUTION")
        print("-" * 70)
        print(df[label_column].value_counts(dropna=False).to_string())
    else:
        print("\n5. No recognized label column found.")

    # 6. Category distribution
    category_column = next(
        (
            column for column in df.columns
            if column.lower() in ["type", "category", "complaint_type"]
        ),
        None
    )

    if category_column:
        print("\n6. CATEGORY DISTRIBUTION")
        print("-" * 70)
        print(df[category_column].value_counts(dropna=False).to_string())
        print(f"\nNumber of unique categories: {df[category_column].nunique()}")
    else:
        print("\n6. No recognized category column found.")

    # 7. Date availability
    date_columns = [
        column for column in df.columns
        if "date" in column.lower() or "time" in column.lower()
    ]

    print("\n7. DATE INFORMATION")
    print("-" * 70)

    if date_columns:
        print("Possible date/time columns:", date_columns)
        for column in date_columns:
            print(f"\n{column} sample values:")
            print(df[column].head(10).to_string(index=False))
    else:
        print("No obvious date/time column found.")

    # 8. Text samples
    text_column = next(
        (
            column for column in df.columns
            if column.lower() in ["tweet", "text", "complaint", "sentimenttext"]
        ),
        None
    )

    print("\n8. TEXT SAMPLES")
    print("-" * 70)

    if text_column:
        for index, value in enumerate(df[text_column].dropna().head(10), start=1):
            print(f"{index}. {value}")
    else:
        print("No recognized text column found.")

    print("\n" + "=" * 70)
    print("DATASET INSPECTION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    inspect_dataset()
