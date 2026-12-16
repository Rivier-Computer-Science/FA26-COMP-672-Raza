

from pathlib import Path
import re
import pandas as pd

from label_mapping import CATEGORIES, KEYWORD_RULES, TYPE_MAPPING, normalize_category

ROOT = Path(__file__).resolve().parents[2]
ANNOTATION_FILE = ROOT / "data" / "annotated" / "complaint_annotations.csv"

# Additional railway-specific phrases that were missing from the first rules.
EXTRA_RULES = {
    "punctuality": [
        "train cancelled", "train cancellation", "train not running",
        "train running late", "running behind", "missed connection",
        "stuck at", "halted for", "departure delayed", "arrival delayed",
        "not stopping at", "skipping station", "skip the station",
    ],
    "cleanliness": [
        "bedsheet", "bed sheet", "bed sheets", "linen dirty",
        "dirty linen", "used linen", "blanket dirty", "dirty blanket",
        "unhygienic", "washroom dirty", "toilet dirty", "smell in toilet",
        "bad smell", "coach is dirty", "garbage in coach",
    ],
    "ticketing": [
        "tatkal ticket", "confirmed ticket", "ticket not issued",
        "ticket not available", "unable to book", "booking failed",
        "reservation chart", "seat allotment", "seat number",
        "ticket examiner", "tte asking", "extra fare",
    ],
    "staff_behaviour": [
        "staff refused", "attendant refused", "employee refused",
        "staff not helping", "staff not responding", "misbehaved",
        "rude behaviour", "rude behavior", "abused by",
    ],
    "safety_security": [
        "unauthorised people", "unauthorized people", "unauthorised entry",
        "unauthorized entry", "overcrowded", "overcrowding", "crowded coach",
        "chain pulling", "pulled the chain", "passenger fight",
        "threatened", "theft", "stolen",
    ],
    "food_catering": [
        "meal not served", "meals not served", "food not served",
        "food not provided", "breakfast not provided", "lunch not provided",
        "dinner not provided", "pantry", "catering", "food quality",
        "drinking water",
    ],
    "refunds_payments": [
        "refund", "refund not received", "refund pending",
        "ticket cancelled refund", "ticket cancellation refund",
        "money deducted", "amount deducted", "payment failed",
        "payment deducted", "fare returned",
    ],
    "facilities_service": [
        "bedroll", "bed roll", "bedsheet not provided",
        "bed sheet not provided", "blanket not provided",
        "linen not provided", "not provided with linen",
        "coach maintenance", "maintenance issue", "hammering noise",
        "water leakage", "water leaking", "water dripping",
        "ac not working", "ac is not working", "fan not working",
        "electricity not working", "wheelchair", "battery operated car",
        "lift not working", "escalator not working", "no ground help",
        "no help from", "no response", "service not available",
        "facility not available", "coach condition", "seat broken",
        "no announcement", "display not working", "coach number",
        "platform display", "train information",
    ],
    "medical_assistance": [
        "medical emergency", "medical help", "doctor required",
        "ambulance required", "first aid", "passenger fell ill",
        "passenger injured", "wheelchair for patient",
    ],
}

# Specific original Type values that can help when text keywords are insufficient.
TYPE_HINTS = {
    "bed roll": "facilities_service",
    "bedroll": "facilities_service",
    "maintenance": "facilities_service",
    "electrical equipment": "facilities_service",
    "crowding": "safety_security",
    "catering & vending service": "food_catering",
    "refund": "refunds_payments",
    "punctuality": "punctuality",
    "cleanliness": "cleanliness",
    "facility": "facilities_service",
    "service": "facilities_service",
    "ticketing": "ticketing",
    "ticket": "ticketing",
    "staff behaviour": "staff_behaviour",
    "security": "safety_security",
    "medical": "medical_assistance",
}


def clean_for_matching(value):
    text = str(value or "").lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = text.replace("#", " ")
    return re.sub(r"\s+", " ", text).strip()


def suggest_category(tweet, original_type=""):
    text = clean_for_matching(tweet)
    all_rules = {category: list(KEYWORD_RULES.get(category, [])) for category in CATEGORIES}
    for category, terms in EXTRA_RULES.items():
        all_rules.setdefault(category, []).extend(terms)

    scores = {}
    matched_terms = {}

    for category, terms in all_rules.items():
        hits = [term for term in terms if term in text]
        if hits:
            # Prefer specific multiword phrases over broad single words.
            scores[category] = sum(max(1, len(term.split()) * 2) for term in hits)
            matched_terms[category] = hits

    if scores:
        best_score = max(scores.values())
        winners = [cat for cat, score in scores.items() if score == best_score]
        if len(winners) == 1:
            chosen = winners[0]
            note = "AUTO-SUGGESTED; matched: " + ", ".join(matched_terms[chosen][:6])
            return chosen, note

        # Use Original_Type only to resolve a tie when it directly supports one winner.
        original = str(original_type or "").strip().lower()
        type_hint = TYPE_HINTS.get(original)
        if type_hint in winners:
            return type_hint, f"AUTO-SUGGESTED; text match and original Type: {original_type}"

        return "other", (
            "AUTO-SUGGESTED; multiple categories matched: "
            + ", ".join(winners)
            + "; review recommended"
        )

    original = str(original_type or "").strip().lower()
    if original in TYPE_HINTS:
        return TYPE_HINTS[original], f"AUTO-SUGGESTED from original Type: {original_type}"

    # Fall back to the original project's general mapping when exact match exists.
    for key, category in TYPE_MAPPING.items():
        if original == key or original.startswith(key + " "):
            return category, f"AUTO-SUGGESTED from original Type: {original_type}"

    return "other", "AUTO-SUGGESTED; no clear rule matched; review recommended"


def auto_annotate():
    if not ANNOTATION_FILE.exists():
        raise FileNotFoundError(
            "Annotation CSV not found. Run python src/data/prepare.py first."
        )

    ann = pd.read_csv(
        ANNOTATION_FILE,
        encoding="utf-8-sig",
        keep_default_na=False,
        dtype={"Record_ID": str},
    )

    required = [
        "Record_ID", "Cleaned_Tweet", "Original_Type", "Category",
        "Annotation_Status", "Annotator_Notes",
    ]
    missing = [col for col in required if col not in ann.columns]
    if missing:
        raise ValueError(f"Annotation CSV missing columns: {missing}")

    recalculated = 0
    preserved_reviewed = 0
    counts = {}

    for index, row in ann.iterrows():
        status = str(row["Annotation_Status"]).strip().lower()
        current_category = normalize_category(row["Category"])

        # Do not overwrite a category explicitly marked as human-reviewed.
        if status == "reviewed":
            if current_category not in CATEGORIES:
                raise ValueError(
                    f"Reviewed row has invalid category. Record_ID={row['Record_ID']}"
                )
            preserved_reviewed += 1
            continue

        # Recalculate old automatic suggestions so improved rules take effect.
        category, note = suggest_category(
            row["Cleaned_Tweet"], row["Original_Type"]
        )
        ann.at[index, "Category"] = category
        ann.at[index, "Annotation_Status"] = "auto_suggested"
        ann.at[index, "Annotator_Notes"] = note
        recalculated += 1
        counts[category] = counts.get(category, 0) + 1

    ann.to_csv(ANNOTATION_FILE, index=False, encoding="utf-8-sig")

    print("=" * 60)
    print("PHASE 3: IMPROVED AUTOMATIC CATEGORY SUGGESTIONS")
    print("=" * 60)
    print(f"Automatic suggestions generated/recalculated: {recalculated}")
    print(f"Human-reviewed rows preserved: {preserved_reviewed}")
    print("\nUpdated category counts:")
    for category in CATEGORIES:
        if category in counts:
            print(f"{category}: {counts[category]}")
    print("\nAutomatic suggestions remain marked auto_suggested.")
    print(f"Saved: {ANNOTATION_FILE}")

def create_or_update_template(complaints):
    """Create or update the annotation template without losing annotations."""
    ANNOTATION_FILE.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "Record_ID", "Tweet", "Cleaned_Tweet",
        "Original_Label", "Original_Type",
        "Category", "Annotation_Status", "Annotator_Notes"
    ]

    source = complaints[
        ["Record_ID", "Tweet", "Cleaned_Tweet",
         "Original_Label", "Original_Type"]
    ].copy()

    source["Record_ID"] = source["Record_ID"].astype(str)

    if ANNOTATION_FILE.exists():
        old = pd.read_csv(
            ANNOTATION_FILE,
            encoding="utf-8-sig",
            keep_default_na=False,
            dtype={"Record_ID": str}
        )

        for col in columns:
            if col not in old.columns:
                old[col] = ""

        old = old[columns].copy()

        if old["Record_ID"].duplicated().any():
            raise ValueError("Duplicate Record_ID found in annotation CSV.")

        old_ids = set(old["Record_ID"])
        new_rows = source[~source["Record_ID"].isin(old_ids)].copy()

        if not new_rows.empty:
            new_rows["Category"] = ""
            new_rows["Annotation_Status"] = "pending"
            new_rows["Annotator_Notes"] = ""
            old = pd.concat(
                [old, new_rows[columns]], ignore_index=True
            )

        old = old[old["Record_ID"].isin(set(source["Record_ID"]))].copy()
        result = old
    else:
        result = source.copy()
        result["Category"] = ""
        result["Annotation_Status"] = "pending"
        result["Annotator_Notes"] = ""

    result[columns].to_csv(
        ANNOTATION_FILE, index=False, encoding="utf-8-sig"
    )

    print(f"Annotation file: {ANNOTATION_FILE}")
    print(f"Complaint records: {len(result)}")
    print("Annotation template is ready.")

    return ANNOTATION_FILE


if __name__ == "__main__":
    auto_annotate()
