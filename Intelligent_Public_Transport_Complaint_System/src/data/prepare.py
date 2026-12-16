"""clean source data, generate annotations, and save processed data."""

from pathlib import Path
import hashlib
import html
import re
import unicodedata
import pandas as pd

from label_mapping import normalize_binary_label, normalize_category, CATEGORIES
from annotate import create_or_update_template, ANNOTATION_FILE

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "inidian_railway_complaint_tweets.csv"
OUTPUT = ROOT / "data" / "processed" / "processed_complaints.csv"


def normalize_text(value):
    if pd.isna(value):
        return ""
    text = html.unescape(str(value))
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = text.replace("#", "")
    return re.sub(r"\s+", " ", text).strip().lower()


def make_record_id(text, label):
    raw = f"{text}|{label}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def load_clean_data():
    if not RAW.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW}")

    df = pd.read_csv(RAW, encoding="utf-8-sig")
    required = ["Tweet", "Label", "Type"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Raw dataset is missing columns: {missing}")

    original_count = len(df)
    df["Original_Tweet"] = df["Tweet"]
    df["Original_Label"] = df["Label"]
    df["Original_Type"] = df["Type"]

    df = df.dropna(subset=["Tweet", "Label"]).copy()
    df["Tweet"] = df["Tweet"].astype(str).str.strip()
    df["Label"] = df["Label"].apply(normalize_binary_label)
    df["Original_Type"] = df["Original_Type"].fillna("").astype(str).str.strip()
    df = df[df["Label"].isin(["complaint", "non_complaint"])].copy()
    df["Cleaned_Tweet"] = df["Tweet"].apply(normalize_text)
    df = df[df["Cleaned_Tweet"].str.len() >= 5].copy()
    after_basic = len(df)

    before = len(df)
    df = df.drop_duplicates(
        subset=["Tweet", "Label", "Original_Type"], keep="first"
    ).copy()
    exact_removed = before - len(df)

    label_counts = df.groupby("Cleaned_Tweet")["Label"].nunique()
    conflicting_texts = label_counts[label_counts > 1].index
    conflict_rows = int(df["Cleaned_Tweet"].isin(conflicting_texts).sum())
    df = df[~df["Cleaned_Tweet"].isin(conflicting_texts)].copy()

    before = len(df)
    df = df.drop_duplicates(
        subset=["Cleaned_Tweet", "Label"], keep="first"
    ).copy()
    repeated_removed = before - len(df)

    df["Record_ID"] = df.apply(
        lambda row: make_record_id(row["Cleaned_Tweet"], row["Label"]), axis=1
    )
    if df["Record_ID"].duplicated().any():
        raise ValueError("Duplicate Record_ID values were generated.")

    print("=" * 65)
    print("PHASE 3: DATA CLEANING")
    print("=" * 65)
    print(f"Original records: {original_count}")
    print(f"After required-field, label and text filtering: {after_basic}")
    print(f"Exact duplicate rows removed: {exact_removed}")
    print(f"Rows excluded due to conflicting binary labels: {conflict_rows}")
    print(f"Repeated same-label normalized texts removed: {repeated_removed}")
    print(f"Remaining records: {len(df)}")
    print("\nBinary label counts:")
    print(df["Label"].value_counts().to_string())
    return df


def validate_annotations(complaints):
    if not ANNOTATION_FILE.exists():
        create_or_update_template(complaints)
        print("\nAnnotation template created.")
        print("Next run: python src/data/annotate.py")
        return None

    ann = pd.read_csv(
        ANNOTATION_FILE,
        encoding="utf-8-sig",
        keep_default_na=False,
        dtype={"Record_ID": str},
    )

    required = [
        "Record_ID", "Tweet", "Cleaned_Tweet", "Original_Label",
        "Original_Type", "Category", "Annotation_Status", "Annotator_Notes",
    ]
    missing_cols = [col for col in required if col not in ann.columns]
    if missing_cols:
        raise ValueError(f"Annotation CSV missing columns: {missing_cols}")

    if ann["Record_ID"].duplicated().any():
        raise ValueError("Duplicate Record_ID values in annotation CSV.")

    expected = set(complaints["Record_ID"].astype(str))
    actual = set(ann["Record_ID"].astype(str))
    if expected != actual:
        raise ValueError(
            "Annotation IDs do not match the current cleaned complaints. "
            f"Missing IDs: {len(expected - actual)}; unexpected IDs: {len(actual - expected)}. "
            "Do not edit Record_ID."
        )

    # Protect original source fields from accidental spreadsheet edits.
    source = complaints.set_index("Record_ID")
    indexed = ann.set_index("Record_ID")
    for col in ["Tweet", "Cleaned_Tweet", "Original_Label", "Original_Type"]:
        left = source[col].astype(str).sort_index()
        right = indexed[col].astype(str).sort_index()
        if not left.equals(right):
            raise ValueError(f"Source column {col} was changed in the annotation CSV.")

    ann["Category"] = ann["Category"].apply(normalize_category)
    ann["Annotation_Status"] = (
        ann["Annotation_Status"].astype(str).str.strip().str.lower()
    )

    valid_categories = ann["Category"].isin(CATEGORIES)
    valid_status = ann["Annotation_Status"].isin({"auto_suggested", "reviewed"})
    complete = valid_categories & valid_status

    if not complete.all():
        print("\nAnnotation CSV still has incomplete rows.")
        print("Rows needing attention:")
        print(
            ann.loc[
                ~complete,
                ["Record_ID", "Tweet", "Category", "Annotation_Status"],
            ].head(20).to_string(index=False)
        )
        print("\nRun: python src/data/annotate.py")
        return None

    print("\nAnnotation status counts:")
    print(ann["Annotation_Status"].value_counts().to_string())
    return ann[["Record_ID", "Category", "Annotation_Status"]].copy()


def main():
    df = load_clean_data()
    complaints = df[df["Label"] == "complaint"].copy()
    non_complaints = df[df["Label"] == "non_complaint"].copy()

    print(f"\nComplaint records: {len(complaints)}")
    print(f"Non-complaint records: {len(non_complaints)}")

    annotations = validate_annotations(complaints)
    if annotations is None:
        return

    processed = df.merge(
        annotations, on="Record_ID", how="left", validate="one_to_one"
    )
    processed.loc[
        processed["Label"] == "non_complaint", "Category"
    ] = "non_complaint"
    processed.loc[
        processed["Label"] == "non_complaint", "Annotation_Status"
    ] = "not_applicable"

    if processed.loc[
        processed["Label"] == "complaint", "Category"
    ].isna().any():
        raise ValueError("At least one complaint has no category.")

    processed = processed[
        [
            "Record_ID", "Original_Tweet", "Tweet", "Cleaned_Tweet",
            "Label", "Original_Label", "Original_Type", "Category",
            "Annotation_Status",
        ]
    ].copy()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

    print("\nFinal binary label counts:")
    print(processed["Label"].value_counts().to_string())
    print("\nFinal category counts:")
    print(processed["Category"].value_counts().to_string())
    print("\nComplaint category counts:")
    print(
        processed.loc[
            processed["Label"] == "complaint", "Category"
        ].value_counts().to_string()
    )
    print(f"\nSaved processed dataset: {OUTPUT}")
    print(f"Total processed records: {len(processed)}")
    print(f"Missing values: {int(processed.isna().sum().sum())}")
    print(f"Duplicate Record_IDs: {int(processed['Record_ID'].duplicated().sum())}")
    print("\nPHASE 3 DATA PREPARATION COMPLETED")
    print(
        "Note: auto_suggested labels are rule-based and have not been "
        "independently human-verified."
    )


if __name__ == "__main__":
    main()
