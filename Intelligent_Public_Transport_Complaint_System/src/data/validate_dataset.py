
from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "inidian_railway_complaint_tweets.csv"
)


def validate_dataset():
    print("=" * 70)
    print("PHASE 2: DATASET VALIDATION")
    print("=" * 70)

    if not DATASET_PATH.exists():
        print(f"\nERROR: Dataset not found:\n{DATASET_PATH}")
        return

    try:
        df = pd.read_csv(DATASET_PATH)
    except Exception as error:
        print(f"\nERROR reading dataset: {error}")
        return

    # 1. Missing values
    print("\n1. MISSING VALUES")
    print("-" * 70)

    missing_values = df.isnull().sum()
    print(missing_values.to_string())

    total_missing = int(missing_values.sum())
    print(f"\nTotal missing values: {total_missing}")

    # 2. Duplicate records
    print("\n2. DUPLICATE RECORDS")
    print("-" * 70)

    duplicate_rows = int(df.duplicated().sum())
    print(f"Duplicate rows: {duplicate_rows}")

    # 3. Identify text column
    text_column = next(
        (
            column for column in df.columns
            if column.lower() in ["tweet", "text", "complaint", "sentimenttext"]
        ),
        None
    )

    if text_column:
        print("\n3. TEXT VALIDATION")
        print("-" * 70)

        text_data = df[text_column].fillna("").astype(str).str.strip()

        empty_text = int(text_data.eq("").sum())
        duplicate_text = int(text_data[text_data != ""].duplicated().sum())

        print(f"Empty text records: {empty_text}")
        print(f"Duplicate text records: {duplicate_text}")

        text_lengths = text_data.str.len()

        valid_lengths = text_lengths[text_data != ""]

        if not valid_lengths.empty:
            print(f"Minimum text length: {valid_lengths.min()}")
            print(f"Maximum text length: {valid_lengths.max()}")
            print(f"Average text length: {valid_lengths.mean():.2f}")

        print("\nText quality examples:")
        print("Texts shorter than 5 characters:")
        print(int(((text_lengths < 5) & (text_data != "")).sum()))

        print("Texts containing URLs:")
        print(int(text_data.str.contains(r"http[s]?://", case=False).sum()))

        print("Texts containing mentions:")
        print(int(text_data.str.contains(r"@\w+", regex=True).sum()))

        print("Texts containing hashtags:")
        print(int(text_data.str.contains(r"#\w+", regex=True).sum()))

    else:
        print("\n3. TEXT VALIDATION")
        print("-" * 70)
        print("No recognized text column found.")

    # 4. Missing labels
    label_column = next(
        (
            column for column in df.columns
            if column.lower() in ["label", "sentiment", "is_complaint"]
        ),
        None
    )

    print("\n4. LABEL VALIDATION")
    print("-" * 70)

    if label_column:
        print(f"Label column: {label_column}")
        print(f"Missing labels: {df[label_column].isnull().sum()}")
        print("\nLabel counts:")
        print(df[label_column].value_counts(dropna=False).to_string())
    else:
        print("No recognized label column found.")

    # 5. Missing categories
    category_column = next(
        (
            column for column in df.columns
            if column.lower() in ["type", "category", "complaint_type"]
        ),
        None
    )

    print("\n5. CATEGORY VALIDATION")
    print("-" * 70)

    if category_column:
        print(f"Category column: {category_column}")
        print(f"Missing categories: {df[category_column].isnull().sum()}")
        print(f"Unique categories: {df[category_column].nunique()}")
    else:
        print("No recognized category column found.")

    # 6. Date validation
    date_columns = [
        column for column in df.columns
        if "date" in column.lower() or "time" in column.lower()
    ]

    print("\n6. DATE VALIDATION")
    print("-" * 70)

    if date_columns:
        for column in date_columns:
            parsed_dates = pd.to_datetime(df[column], errors="coerce")
            print(f"{column}:")
            print(f"Valid dates: {parsed_dates.notna().sum()}")
            print(f"Invalid or missing dates: {parsed_dates.isna().sum()}")
    else:
        print("No obvious date/time column found.")

    # 7. Final summary
    print("\n7. VALIDATION SUMMARY")
    print("-" * 70)

    print(f"Total records: {len(df)}")
    print(f"Total columns: {len(df.columns)}")
    print(f"Total missing values: {total_missing}")
    print(f"Duplicate rows: {duplicate_rows}")

    print("\nDataset validation completed.")
    print("=" * 70)


if __name__ == "__main__":
    validate_dataset()
