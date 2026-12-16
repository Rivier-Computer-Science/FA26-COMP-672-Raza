
"""
Phase 4: Dataset Splitting and Reproducibility

Creates training, validation, and testing datasets.
Uses stratified splitting based on Category.
Both models must use these same saved files.
"""

from pathlib import Path
import json
import hashlib
import random

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# Project paths
ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "processed_complaints.csv"
SPLIT_DIR = ROOT / "data" / "splits"

TRAIN_FILE = SPLIT_DIR / "train.csv"
VALIDATION_FILE = SPLIT_DIR / "validation.csv"
TEST_FILE = SPLIT_DIR / "test.csv"

CONFIG_FILE = SPLIT_DIR / "split_config.json"
DISTRIBUTION_FILE = SPLIT_DIR / "split_distribution.csv"


# Reproducibility settings
RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

STRATIFY_COLUMN = "Category"


def set_random_seeds():
    """Set random seeds for reproducibility."""
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)


def load_dataset():
    """Load and validate the processed dataset."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8-sig",
        keep_default_na=False
    )

    required_columns = [
        "Record_ID",
        "Cleaned_Tweet",
        "Label",
        "Category"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("The processed dataset is empty.")

    if df[required_columns].eq("").any().any():
        raise ValueError(
            "Empty values found in required columns."
        )

    if df["Record_ID"].duplicated().any():
        raise ValueError(
            "Duplicate Record_ID values found."
        )

    if df["Category"].nunique() < 2:
        raise ValueError(
            "At least two categories are required for stratification."
        )

    # Each category needs enough records for all three splits.
    category_counts = df["Category"].value_counts()

    insufficient = category_counts[category_counts < 3]

    if not insufficient.empty:
        raise ValueError(
            "Some categories have fewer than three records:\n"
            + insufficient.to_string()
        )

    print("=" * 65)
    print("PHASE 4: DATASET SPLITTING")
    print("=" * 65)

    print(f"Input dataset: {INPUT_FILE}")
    print(f"Total records: {len(df)}")
    print(f"Number of categories: {df['Category'].nunique()}")

    print("\nOriginal category distribution:")
    print(category_counts.to_string())

    return df


def create_splits(df):
    """Create reproducible 70/15/15 stratified splits."""

    set_random_seeds()

    # First separate 15% for testing.
    train_validation, test = train_test_split(
        df,
        test_size=TEST_RATIO,
        random_state=RANDOM_SEED,
        stratify=df[STRATIFY_COLUMN]
    )

    # Split the remaining 85% into 70% training and 15% validation.
    validation_fraction = (
        VALIDATION_RATIO / (TRAIN_RATIO + VALIDATION_RATIO)
    )

    train, validation = train_test_split(
        train_validation,
        test_size=validation_fraction,
        random_state=RANDOM_SEED,
        stratify=train_validation[STRATIFY_COLUMN]
    )

    # Reset indexes for clean CSV output.
    train = train.reset_index(drop=True)
    validation = validation.reset_index(drop=True)
    test = test.reset_index(drop=True)

    return train, validation, test


def verify_splits(original, train, validation, test):
    """Verify sizes, category distributions, and record separation."""

    original_ids = set(original["Record_ID"])
    train_ids = set(train["Record_ID"])
    validation_ids = set(validation["Record_ID"])
    test_ids = set(test["Record_ID"])

    # No record should occur in more than one split.
    if train_ids & validation_ids:
        raise ValueError("Training and validation records overlap.")

    if train_ids & test_ids:
        raise ValueError("Training and testing records overlap.")

    if validation_ids & test_ids:
        raise ValueError("Validation and testing records overlap.")

    # All original records must be included exactly once.
    combined_ids = train_ids | validation_ids | test_ids

    if combined_ids != original_ids:
        raise ValueError(
            "Some records are missing or extra records were introduced."
        )

    if (
        len(train) + len(validation) + len(test)
        != len(original)
    ):
        raise ValueError("Split record totals do not match.")

    print("\nSplit sizes:")
    print(f"Training:   {len(train)} ({len(train) / len(original):.2%})")
    print(f"Validation: {len(validation)} ({len(validation) / len(original):.2%})")
    print(f"Testing:    {len(test)} ({len(test) / len(original):.2%})")

    print("\nRecord overlap check: PASSED")
    print("Record coverage check: PASSED")

    # Verify that every category occurs in each split.
    original_categories = set(original[STRATIFY_COLUMN])

    for name, split in [
        ("Training", train),
        ("Validation", validation),
        ("Testing", test)
    ]:
        split_categories = set(split[STRATIFY_COLUMN])

        if split_categories != original_categories:
            raise ValueError(
                f"{name} split does not contain every category."
            )

        print(
            f"{name} category check: PASSED "
            f"({len(split_categories)} categories)"
        )


def save_splits(train, validation, test):
    """Save the three datasets."""

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    train.to_csv(
        TRAIN_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    validation.to_csv(
        VALIDATION_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    test.to_csv(
        TEST_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nSaved split files:")
    print(f"Training:   {TRAIN_FILE}")
    print(f"Validation: {VALIDATION_FILE}")
    print(f"Testing:    {TEST_FILE}")


def create_distribution_report(train, validation, test):
    """Save category and binary-label counts for every split."""

    rows = []

    split_data = {
        "train": train,
        "validation": validation,
        "test": test
    }

    for split_name, split in split_data.items():

        for category, count in split["Category"].value_counts().items():
            rows.append({
                "Split": split_name,
                "Column": "Category",
                "Class": category,
                "Count": int(count),
                "Percentage": round(
                    count / len(split) * 100, 2
                )
            })

        for label, count in split["Label"].value_counts().items():
            rows.append({
                "Split": split_name,
                "Column": "Label",
                "Class": label,
                "Count": int(count),
                "Percentage": round(
                    count / len(split) * 100, 2
                )
            })

    report = pd.DataFrame(rows)

    report.to_csv(
        DISTRIBUTION_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nDistribution report: {DISTRIBUTION_FILE}")

    print("\nCategory distributions by split:")

    for name, split in split_data.items():
        print(f"\n{name.upper()}")
        print(split["Category"].value_counts().to_string())


def save_configuration(original, train, validation, test):
    """Save reproducibility settings and split fingerprints."""

    def ids_hash(df):
        ids = sorted(df["Record_ID"].astype(str).tolist())
        content = "\n".join(ids)
        return hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()

    configuration = {
        "phase": "Phase 4 - Dataset Splitting and Reproducibility",
        "input_file": "data/processed/processed_complaints.csv",
        "random_seed": RANDOM_SEED,
        "train_ratio": TRAIN_RATIO,
        "validation_ratio": VALIDATION_RATIO,
        "test_ratio": TEST_RATIO,
        "stratification_column": STRATIFY_COLUMN,
        "split_method": "Stratified train_test_split",
        "total_records": len(original),
        "category_count": int(original["Category"].nunique()),
        "split_records": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test)
        },
        "record_id_sha256": {
            "train": ids_hash(train),
            "validation": ids_hash(validation),
            "test": ids_hash(test)
        },
        "model_split_policy": (
            "Both TF-IDF and Sentence-BERT must use these exact CSV files."
        )
    }

    with open(CONFIG_FILE, "w", encoding="utf-8") as file:
        json.dump(
            configuration,
            file,
            indent=4
        )

    print(f"\nConfiguration saved: {CONFIG_FILE}")


def main():

    df = load_dataset()

    train, validation, test = create_splits(df)

    verify_splits(
        df,
        train,
        validation,
        test
    )

    save_splits(
        train,
        validation,
        test
    )

    create_distribution_report(
        train,
        validation,
        test
    )

    save_configuration(
        df,
        train,
        validation,
        test
    )

    print("\n" + "=" * 65)
    print("PHASE 4: DATASET SPLITTING COMPLETED")
    print("=" * 65)

    print("Random seed:", RANDOM_SEED)
    print("Stratification:", STRATIFY_COLUMN)
    print("All records assigned exactly once.")
    print("No overlap between training, validation and testing.")
    print("Both models must use the saved split files.")


if __name__ == "__main__":
    main()
