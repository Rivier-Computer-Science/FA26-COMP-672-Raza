

CATEGORIES = (
    "punctuality",
    "cleanliness",
    "ticketing",
    "staff_behaviour",
    "safety_security",
    "food_catering",
    "refunds_payments",
    "facilities_service",
    "medical_assistance",
    "other",
)

VALID_ANNOTATION_STATUSES = {"auto_suggested", "reviewed"}


def normalize_binary_label(value):
    if value is None:
        return ""
    value = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if value == "complaint":
        return "complaint"
    if value in {"non_complaint", "noncomplaint"}:
        return "non_complaint"
    return ""


def normalize_category(value):
    if value is None:
        return ""
    return str(value).strip().lower().replace(" ", "_")


# These mappings use the dataset's original Type field only when its meaning
# clearly matches one of the project's final categories.
TYPE_MAPPING = {
    "punctuality": "punctuality",
    "delay": "punctuality",
    "cleanliness": "cleanliness",
    "ticket": "ticketing",
    "ticketing": "ticketing",
    "booking": "ticketing",
    "staff": "staff_behaviour",
    "staff behaviour": "staff_behaviour",
    "security": "safety_security",
    "safety": "safety_security",
    "food": "food_catering",
    "catering": "food_catering",
    "refund": "refunds_payments",
    "payment": "refunds_payments",
    "facility": "facilities_service",
    "facilities": "facilities_service",
    "medical": "medical_assistance",
}


KEYWORD_RULES = {
    "punctuality": [
        "running late", "train late", "hours late", "delay", "delayed",
        "rescheduled", "cancelled", "canceled", "train stopped",
        "not arrived", "waiting for train", "late running",
    ],
    "cleanliness": [
        "dirty", "cleanliness", "toilet", "bio toilet", "garbage",
        "dustbin", "stinking", "filthy", "unclean", "waste",
    ],
    "ticketing": [
        "ticket", "booking", "reservation", "waiting list", "waitlist",
        "irctc", "uts app", "ticket counter", "platform ticket",
    ],
    "staff_behaviour": [
        "rude staff", "staff behaviour", "staff behavior", "misbehaviour",
        "misbehavior", "abusive staff", "harassed", "harassment by staff",
        "staff misbehaved",
    ],
    "safety_security": [
        "theft", "stolen", "security", "police", "rpf", "unsafe",
        "robbery", "chain snatching", "molestation", "passenger safety",
    ],
    "food_catering": [
        "food", "breakfast", "lunch", "dinner", "catering",
        "food quality", "overpriced food", "meal",
    ],
    "refunds_payments": [
        "refund", "money deducted", "payment failed", "payment issue",
        "amount deducted", "refund pending", "money not returned",
        "transaction failed",
    ],
    "facilities_service": [
        "no response", "poor service", "facility", "facilities", "fan",
        "ac not working", "air conditioning", "electricity",
        "water supply", "broken seat", "coach condition", "not working",
    ],
    "medical_assistance": [
        "medical", "doctor", "ambulance", "first aid",
        "medical emergency", "sick passenger", "injured",
        "hospital", "medicine",
    ],
}
