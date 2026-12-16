
"""
Phase 5: TF-IDF Baseline Model

Trains Logistic Regression using TF-IDF features.
Selects settings using validation Macro F1.
Retrains on training + validation data.
Evaluates once on the test dataset.
"""

from pathlib import Path
import json
import hashlib
import time

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    f1_score
)


# Project paths
ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = ROOT / "data" / "splits"

TRAIN_FILE = SPLIT_DIR / "train.csv"
VALIDATION_FILE = SPLIT_DIR / "validation.csv"
TEST_FILE = SPLIT_DIR / "test.csv"

MODEL_DIR = ROOT / "artifacts" / "models" / "tfidf"
PREDICTION_DIR = ROOT / "artifacts" / "predictions"
METRICS_DIR = ROOT / "artifacts" / "metrics"

MODEL_FILE = MODEL_DIR / "tfidf_logistic_regression.joblib"
PREDICTION_FILE = PREDICTION_DIR / "tfidf_test_predictions.csv"
METRICS_FILE = METRICS_DIR / "tfidf_metrics.json"
TUNING_FILE = METRICS_DIR / "tfidf_validation_results.csv"
CONFIG_FILE = MODEL_DIR / "tfidf_config.json"


# Experiment settings
RANDOM_SEED = 42
TEXT_COLUMN = "Cleaned_Tweet"
TARGET_COLUMN = "Category"
ID_COLUMN = "Record_ID"

MAX_FEATURES = 50000
MAX_ITERATIONS = 2000


# Settings to compare
PARAMETER_OPTIONS = [
    {
        "ngram_range": (1, 1),
        "min_df": 1,
        "C": 0.5,
        "class_weight": None
    },
    {
        "ngram_range": (1, 1),
        "min_df": 1,
        "C": 1.0,
        "class_weight": None
    },
    {
        "ngram_range": (1, 1),
        "min_df": 1,
        "C": 2.0,
        "class_weight": None
    },
    {
        "ngram_range": (1, 2),
        "min_df": 1,
        "C": 0.5,
        "class_weight": None
    },
    {
        "ngram_range": (1, 2),
        "min_df": 1,
        "C": 1.0,
        "class_weight": None
    },
    {
        "ngram_range": (1, 2),
        "min_df": 2,
        "C": 1.0,
        "class_weight": None
    },
    {
        "ngram_range": (1, 1),
        "min_df": 1,
        "C": 0.5,
        "class_weight": "balanced"
    },
    {
        "ngram_range": (1, 1),
        "min_df": 1,
        "C": 1.0,
        "class_weight": "balanced"
    },
    {
        "ngram_range": (1, 1),
        "min_df": 1,
        "C": 2.0,
        "class_weight": "balanced"
    },
    {
        "ngram_range": (1, 2),
        "min_df": 1,
        "C": 0.5,
        "class_weight": "balanced"
    },
    {
        "ngram_range": (1, 2),
        "min_df": 1,
        "C": 1.0,
        "class_weight": "balanced"
    },
    {
        "ngram_range": (1, 2),
        "min_df": 2,
        "C": 1.0,
        "class_weight": "balanced"
    }
]


def load_split(file_path, split_name):
    """Load and check one saved dataset split."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"{split_name} dataset not found: {file_path}"
        )

    df = pd.read_csv(
        file_path,
        encoding="utf-8-sig",
        keep_default_na=False
    )

    required = [ID_COLUMN, TEXT_COLUMN, TARGET_COLUMN]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(
            f"{split_name} dataset is missing columns: {missing}"
        )

    if df.empty:
        raise ValueError(f"{split_name} dataset is empty.")

    if df[required].eq("").any().any():
        raise ValueError(
            f"Empty values found in {split_name} dataset."
        )

    if df[ID_COLUMN].duplicated().any():
        raise ValueError(
            f"Duplicate Record_ID values in {split_name} dataset."
        )

    return df


def load_data():
    """Load the existing Phase 4 splits."""

    train = load_split(TRAIN_FILE, "Training")
    validation = load_split(VALIDATION_FILE, "Validation")
    test = load_split(TEST_FILE, "Testing")

    train_ids = set(train[ID_COLUMN])
    validation_ids = set(validation[ID_COLUMN])
    test_ids = set(test[ID_COLUMN])

    if train_ids & validation_ids:
        raise ValueError("Training and validation data overlap.")

    if train_ids & test_ids:
        raise ValueError("Training and testing data overlap.")

    if validation_ids & test_ids:
        raise ValueError("Validation and testing data overlap.")

    if (
        set(train[TARGET_COLUMN].unique())
        != set(validation[TARGET_COLUMN].unique())
        or set(train[TARGET_COLUMN].unique())
        != set(test[TARGET_COLUMN].unique())
    ):
        raise ValueError(
            "Class labels do not match across the three splits."
        )

    print("=" * 65)
    print("PHASE 5: TF-IDF BASELINE MODEL")
    print("=" * 65)

    print(f"Training records: {len(train)}")
    print(f"Validation records: {len(validation)}")
    print(f"Testing records: {len(test)}")

    print(f"Target classes: {train[TARGET_COLUMN].nunique()}")

    return train, validation, test


def build_model(settings):
    """Create a TF-IDF and Logistic Regression model."""

    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=settings["ngram_range"],
        min_df=settings["min_df"],
        max_features=MAX_FEATURES,
        sublinear_tf=True
    )

    classifier = LogisticRegression(
        C=settings["C"],
        class_weight=settings["class_weight"],
        max_iter=MAX_ITERATIONS,
        solver="lbfgs",
        random_state=RANDOM_SEED
    )

    return vectorizer, classifier


def tune_model(train, validation):
    """Compare settings using the validation Macro F1-score."""

    X_train = train[TEXT_COLUMN].astype(str)
    y_train = train[TARGET_COLUMN].astype(str)

    X_validation = validation[TEXT_COLUMN].astype(str)
    y_validation = validation[TARGET_COLUMN].astype(str)

    results = []

    best_score = -1
    best_settings = None

    print("\nStarting model tuning...")
    print(f"Settings to test: {len(PARAMETER_OPTIONS)}")

    for number, settings in enumerate(PARAMETER_OPTIONS, start=1):

        start_time = time.perf_counter()

        vectorizer, classifier = build_model(settings)

        # Fit the vectorizer only on training text.
        X_train_vectors = vectorizer.fit_transform(X_train)

        # Transform validation text without fitting again.
        X_validation_vectors = vectorizer.transform(X_validation)

        classifier.fit(
            X_train_vectors,
            y_train
        )

        predictions = classifier.predict(X_validation_vectors)

        macro_f1 = f1_score(
            y_validation,
            predictions,
            average="macro",
            zero_division=0
        )

        accuracy = accuracy_score(
            y_validation,
            predictions
        )

        elapsed = time.perf_counter() - start_time

        result = {
            "setting": number,
            "ngram_range": str(settings["ngram_range"]),
            "min_df": settings["min_df"],
            "C": settings["C"],
            "class_weight": (
                settings["class_weight"]
                if settings["class_weight"] is not None
                else "None"
            ),
            "validation_macro_f1": round(macro_f1, 6),
            "validation_accuracy": round(accuracy, 6),
            "execution_time_seconds": round(elapsed, 3)
        }

        results.append(result)

        print(
            f"Setting {number}/{len(PARAMETER_OPTIONS)} | "
            f"Macro F1: {macro_f1:.4f} | "
            f"Accuracy: {accuracy:.4f} | "
            f"Time: {elapsed:.2f}s"
        )

        # Select the highest Macro F1.
        if macro_f1 > best_score:
            best_score = macro_f1
            best_settings = settings.copy()

    tuning_results = pd.DataFrame(results)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    tuning_results.to_csv(
        TUNING_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    if best_settings is None:
        raise RuntimeError("Model tuning did not produce a valid model.")

    print("\nBest validation settings:")
    print(best_settings)
    print(f"Best validation Macro F1: {best_score:.4f}")

    return best_settings, best_score, tuning_results


def train_final_model(train, validation, best_settings):
    """Retrain using training and validation data."""

    combined = pd.concat(
        [train, validation],
        ignore_index=True
    )

    X = combined[TEXT_COLUMN].astype(str)
    y = combined[TARGET_COLUMN].astype(str)

    vectorizer, classifier = build_model(best_settings)

    start_time = time.perf_counter()

    X_vectors = vectorizer.fit_transform(X)

    classifier.fit(X_vectors, y)

    training_time = time.perf_counter() - start_time

    final_model = {
        "vectorizer": vectorizer,
        "classifier": classifier,
        "text_column": TEXT_COLUMN,
        "target_column": TARGET_COLUMN,
        "random_seed": RANDOM_SEED
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        final_model,
        MODEL_FILE
    )

    print("\nFinal model training completed.")
    print(f"Final training records: {len(combined)}")
    print(f"Training execution time: {training_time:.3f} seconds")
    print(f"Model saved: {MODEL_FILE}")

    return final_model, training_time


def evaluate_test_model(final_model, test):
    """Generate predictions and evaluate on the test dataset."""

    X_test = test[TEXT_COLUMN].astype(str)
    y_test = test[TARGET_COLUMN].astype(str)

    start_time = time.perf_counter()

    test_vectors = final_model["vectorizer"].transform(X_test)

    predictions = final_model["classifier"].predict(test_vectors)

    prediction_time = time.perf_counter() - start_time

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    labels = sorted(y_test.unique())

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    predictions_df = pd.DataFrame({
        "Record_ID": test[ID_COLUMN],
        "Actual_Category": y_test,
        "Predicted_Category": predictions,
        "Correct": y_test.to_numpy() == predictions
    })

    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

    predictions_df.to_csv(
        PREDICTION_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 65)
    print("TF-IDF TEST RESULTS")
    print("=" * 65)

    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Macro precision: {precision:.4f}")
    print(f"Macro recall: {recall:.4f}")
    print(f"Macro F1-score: {macro_f1:.4f}")
    print(f"Weighted F1-score: {weighted_f1:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print(f"Prediction execution time: {prediction_time:.3f} seconds")

    metrics = {
        "model": "TF-IDF + Logistic Regression",
        "test_records": len(test),
        "test_accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "prediction_time_seconds": float(prediction_time),
        "classification_report": report,
        "confusion_matrix": {
            "labels": labels,
            "values": matrix.tolist()
        }
    }

    return metrics, predictions_df


def save_experiment_configuration(
    best_settings,
    best_validation_score,
    tuning_results,
    training_time,
    test_metrics
):
    """Save model settings and execution details."""

    configuration = {
        "phase": "Phase 5 - TF-IDF Baseline Model",
        "model": "TF-IDF + Logistic Regression",
        "random_seed": RANDOM_SEED,
        "text_column": TEXT_COLUMN,
        "target_column": TARGET_COLUMN,
        "training_data": "data/splits/train.csv",
        "validation_data": "data/splits/validation.csv",
        "testing_data": "data/splits/test.csv",
        "vectorizer_settings": {
            "lowercase": True,
            "strip_accents": "unicode",
            "max_features": MAX_FEATURES,
            "sublinear_tf": True,
            "ngram_range": list(best_settings["ngram_range"]),
            "min_df": best_settings["min_df"]
        },
        "logistic_regression_settings": {
            "C": best_settings["C"],
            "class_weight": best_settings["class_weight"],
            "max_iter": MAX_ITERATIONS,
            "solver": "lbfgs",
            "random_state": RANDOM_SEED
        },
        "best_validation_macro_f1": float(best_validation_score),
        "number_of_settings_tested": len(tuning_results),
        "final_training_time_seconds": float(training_time),
        "test_metrics": test_metrics
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    with open(CONFIG_FILE, "w", encoding="utf-8") as file:
        json.dump(
            configuration,
            file,
            indent=4
        )

    with open(METRICS_FILE, "w", encoding="utf-8") as file:
        json.dump(
            test_metrics,
            file,
            indent=4
        )

    print(f"\nModel configuration saved: {CONFIG_FILE}")
    print(f"Test metrics saved: {METRICS_FILE}")
    print(f"Tuning results saved: {TUNING_FILE}")


def main():

    overall_start = time.perf_counter()

    train, validation, test = load_data()

    best_settings, best_validation_score, tuning_results = tune_model(
        train,
        validation
    )

    final_model, training_time = train_final_model(
        train,
        validation,
        best_settings
    )

    test_metrics, predictions_df = evaluate_test_model(
        final_model,
        test
    )

    save_experiment_configuration(
        best_settings,
        best_validation_score,
        tuning_results,
        training_time,
        test_metrics
    )

    total_time = time.perf_counter() - overall_start

    print("\n" + "=" * 65)
    print("PHASE 5: TF-IDF BASELINE COMPLETED")
    print("=" * 65)

    print(f"Total execution time: {total_time:.3f} seconds")
    print(f"Best validation Macro F1: {best_validation_score:.4f}")
    print(f"Final test Macro F1: {test_metrics['macro_f1']:.4f}")
    print(f"Saved model: {MODEL_FILE}")
    print(f"Saved predictions: {PREDICTION_FILE}")


if __name__ == "__main__":
    main()
