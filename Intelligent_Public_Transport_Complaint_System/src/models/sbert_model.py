
"""
Phase 6: Sentence-BERT Proposed Model

Generates sentence embeddings and trains Logistic Regression.
Selects settings using validation Macro F1.
Retrains using training and validation data.
Evaluates once on the test dataset.
"""

from pathlib import Path
import json
import random
import time
import hashlib

import joblib
import numpy as np
import pandas as pd
import torch

from sentence_transformers import SentenceTransformer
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

MODEL_DIR = ROOT / "artifacts" / "models" / "sbert"
EMBEDDING_DIR = MODEL_DIR / "embeddings"
PREDICTION_DIR = ROOT / "artifacts" / "predictions"
METRICS_DIR = ROOT / "artifacts" / "metrics"

CLASSIFIER_FILE = MODEL_DIR / "sbert_logistic_regression.joblib"
ENCODER_DIR = MODEL_DIR / "sentence_transformer"

CONFIG_FILE = MODEL_DIR / "sbert_config.json"
METRICS_FILE = METRICS_DIR / "sbert_metrics.json"
TUNING_FILE = METRICS_DIR / "sbert_validation_results.csv"
PREDICTION_FILE = PREDICTION_DIR / "sbert_test_predictions.csv"


# Experiment settings
RANDOM_SEED = 42

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TEXT_COLUMN = "Cleaned_Tweet"
TARGET_COLUMN = "Category"
ID_COLUMN = "Record_ID"

BATCH_SIZE = 32
MAX_ITERATIONS = 2000

# Settings to compare using validation data.
PARAMETER_OPTIONS = [
    {"C": 0.1, "class_weight": None},
    {"C": 0.5, "class_weight": None},
    {"C": 1.0, "class_weight": None},
    {"C": 2.0, "class_weight": None},
    {"C": 0.1, "class_weight": "balanced"},
    {"C": 0.5, "class_weight": "balanced"},
    {"C": 1.0, "class_weight": "balanced"},
    {"C": 2.0, "class_weight": "balanced"}
]


def set_random_seeds():
    """Set random seeds for reproducibility."""

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)


def load_split(file_path, split_name):
    """Load and validate one saved dataset split."""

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
    """Load the exact Phase 4 split files."""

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

    train_classes = set(train[TARGET_COLUMN])
    validation_classes = set(validation[TARGET_COLUMN])
    test_classes = set(test[TARGET_COLUMN])

    if not (
        train_classes == validation_classes == test_classes
    ):
        raise ValueError("Class labels do not match across splits.")

    print("=" * 65)
    print("PHASE 6: SENTENCE-BERT PROPOSED MODEL")
    print("=" * 65)

    print(f"Training records: {len(train)}")
    print(f"Validation records: {len(validation)}")
    print(f"Testing records: {len(test)}")
    print(f"Target classes: {len(train_classes)}")

    return train, validation, test


def load_encoder():
    """Load the pretrained Sentence-BERT encoder."""

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("\nLoading Sentence-BERT model...")
    print(f"Model: {MODEL_NAME}")
    print(f"Device: {device}")

    start_time = time.perf_counter()

    encoder = SentenceTransformer(
        MODEL_NAME,
        device=device
    )

    load_time = time.perf_counter() - start_time

    print(f"Encoder loading time: {load_time:.3f} seconds")

    return encoder, device, load_time


def generate_embeddings(encoder, df, split_name):
    """Convert complaint text into sentence embeddings."""

    texts = df[TEXT_COLUMN].astype(str).tolist()

    print(f"\nGenerating {split_name} embeddings...")
    print(f"Records: {len(texts)}")

    start_time = time.perf_counter()

    embeddings = encoder.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    elapsed = time.perf_counter() - start_time

    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2:
        raise ValueError(
            f"Unexpected embedding shape for {split_name}: "
            f"{embeddings.shape}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            f"Invalid numerical values in {split_name} embeddings."
        )

    print(f"{split_name} embedding shape: {embeddings.shape}")
    print(f"{split_name} processing time: {elapsed:.3f} seconds")

    return embeddings, elapsed


def save_embeddings(df, embeddings, split_name):
    """Save embeddings and their corresponding record IDs."""

    EMBEDDING_DIR.mkdir(parents=True, exist_ok=True)

    embedding_file = EMBEDDING_DIR / f"{split_name}_embeddings.npy"
    ids_file = EMBEDDING_DIR / f"{split_name}_record_ids.csv"

    np.save(embedding_file, embeddings)

    pd.DataFrame({
        ID_COLUMN: df[ID_COLUMN].astype(str)
    }).to_csv(
        ids_file,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"Saved {split_name} embeddings: {embedding_file}")

    return embedding_file, ids_file


def build_classifier(settings):
    """Create the Logistic Regression classifier."""

    return LogisticRegression(
        C=settings["C"],
        class_weight=settings["class_weight"],
        max_iter=MAX_ITERATIONS,
        solver="lbfgs",
        random_state=RANDOM_SEED
    )


def tune_model(
    train_embeddings,
    train,
    validation_embeddings,
    validation
):
    """Select Logistic Regression settings using validation Macro F1."""

    y_train = train[TARGET_COLUMN].astype(str)
    y_validation = validation[TARGET_COLUMN].astype(str)

    results = []

    best_score = -1
    best_settings = None

    print("\nStarting Logistic Regression tuning...")
    print(f"Settings to test: {len(PARAMETER_OPTIONS)}")

    for number, settings in enumerate(PARAMETER_OPTIONS, start=1):

        start_time = time.perf_counter()

        classifier = build_classifier(settings)

        classifier.fit(
            train_embeddings,
            y_train
        )

        predictions = classifier.predict(
            validation_embeddings
        )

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

        results.append({
            "setting": number,
            "C": settings["C"],
            "class_weight": (
                settings["class_weight"]
                if settings["class_weight"] is not None
                else "None"
            ),
            "validation_macro_f1": round(macro_f1, 6),
            "validation_accuracy": round(accuracy, 6),
            "execution_time_seconds": round(elapsed, 3)
        })

        print(
            f"Setting {number}/{len(PARAMETER_OPTIONS)} | "
            f"Macro F1: {macro_f1:.4f} | "
            f"Accuracy: {accuracy:.4f} | "
            f"Time: {elapsed:.2f}s"
        )

        if macro_f1 > best_score:
            best_score = macro_f1
            best_settings = settings.copy()

    if best_settings is None:
        raise RuntimeError("Model tuning did not produce a valid model.")

    tuning_results = pd.DataFrame(results)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    tuning_results.to_csv(
        TUNING_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nBest validation settings:")
    print(best_settings)
    print(f"Best validation Macro F1: {best_score:.4f}")

    return best_settings, best_score, tuning_results


def train_final_model(
    train,
    validation,
    train_embeddings,
    validation_embeddings,
    best_settings
):
    """Train the final classifier using training and validation data."""

    combined_embeddings = np.vstack([
        train_embeddings,
        validation_embeddings
    ])

    combined_labels = pd.concat([
        train[TARGET_COLUMN],
        validation[TARGET_COLUMN]
    ], ignore_index=True).astype(str)

    classifier = build_classifier(best_settings)

    start_time = time.perf_counter()

    classifier.fit(
        combined_embeddings,
        combined_labels
    )

    training_time = time.perf_counter() - start_time

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        classifier,
        CLASSIFIER_FILE
    )

    # Save a local copy of the pretrained encoder for later use.
    encoder_save_time = 0.0

    print("\nSaving Sentence-BERT encoder locally...")

    encoder_start = time.perf_counter()

    return classifier, training_time, encoder_start


def save_encoder(encoder, encoder_start):
    """Save the pretrained encoder in the project."""

    encoder.save(str(ENCODER_DIR))

    elapsed = time.perf_counter() - encoder_start

    print(f"Local encoder saved: {ENCODER_DIR}")
    print(f"Encoder save time: {elapsed:.3f} seconds")

    return elapsed


def evaluate_test_model(
    classifier,
    test,
    test_embeddings
):
    """Generate test predictions and calculate evaluation metrics."""

    y_test = test[TARGET_COLUMN].astype(str)

    start_time = time.perf_counter()

    predictions = classifier.predict(test_embeddings)

    prediction_time = time.perf_counter() - start_time

    accuracy = accuracy_score(y_test, predictions)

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
        "Record_ID": test[ID_COLUMN].astype(str),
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

    metrics = {
        "model": "Sentence-BERT + Logistic Regression",
        "encoder": MODEL_NAME,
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

    print("\n" + "=" * 65)
    print("SENTENCE-BERT TEST RESULTS")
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

    print(f"Prediction time: {prediction_time:.3f} seconds")
    print(f"Predictions saved: {PREDICTION_FILE}")

    return metrics


def save_configuration(
    best_settings,
    best_validation_score,
    training_time,
    encoder_load_time,
    embedding_times,
    encoder_save_time,
    tuning_results,
    metrics,
    device
):
    """Save model and embedding configuration."""

    configuration = {
        "phase": "Phase 6 - Sentence-BERT Proposed Model",
        "model": "Sentence-BERT + Logistic Regression",
        "encoder_name": MODEL_NAME,
        "encoder_local_path": "artifacts/models/sbert/sentence_transformer",
        "embedding_dimension": 384,
        "embedding_normalization": True,
        "embedding_batch_size": BATCH_SIZE,
        "device": device,
        "random_seed": RANDOM_SEED,
        "text_column": TEXT_COLUMN,
        "target_column": TARGET_COLUMN,
        "training_data": "data/splits/train.csv",
        "validation_data": "data/splits/validation.csv",
        "testing_data": "data/splits/test.csv",
        "logistic_regression_settings": {
            "C": best_settings["C"],
            "class_weight": best_settings["class_weight"],
            "max_iter": MAX_ITERATIONS,
            "solver": "lbfgs",
            "random_state": RANDOM_SEED
        },
        "best_validation_macro_f1": float(best_validation_score),
        "number_of_settings_tested": len(tuning_results),
        "encoder_load_time_seconds": float(encoder_load_time),
        "embedding_generation_times_seconds": embedding_times,
        "final_classifier_training_time_seconds": float(training_time),
        "encoder_save_time_seconds": float(encoder_save_time),
        "test_metrics": metrics
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    with open(CONFIG_FILE, "w", encoding="utf-8") as file:
        json.dump(configuration, file, indent=4)

    with open(METRICS_FILE, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print(f"\nModel configuration saved: {CONFIG_FILE}")
    print(f"Test metrics saved: {METRICS_FILE}")
    print(f"Tuning results saved: {TUNING_FILE}")


def main():

    overall_start = time.perf_counter()

    set_random_seeds()

    train, validation, test = load_data()

    encoder, device, encoder_load_time = load_encoder()

    train_embeddings, train_embedding_time = generate_embeddings(
        encoder, train, "train"
    )

    validation_embeddings, validation_embedding_time = generate_embeddings(
        encoder, validation, "validation"
    )

    test_embeddings, test_embedding_time = generate_embeddings(
        encoder, test, "test"
    )

    save_embeddings(train, train_embeddings, "train")
    save_embeddings(validation, validation_embeddings, "validation")
    save_embeddings(test, test_embeddings, "test")

    best_settings, best_validation_score, tuning_results = tune_model(
        train_embeddings,
        train,
        validation_embeddings,
        validation
    )

    classifier, training_time, encoder_start = train_final_model(
        train,
        validation,
        train_embeddings,
        validation_embeddings,
        best_settings
    )

    encoder_save_time = save_encoder(encoder, encoder_start)

    metrics = evaluate_test_model(
        classifier,
        test,
        test_embeddings
    )

    embedding_times = {
        "train": float(train_embedding_time),
        "validation": float(validation_embedding_time),
        "test": float(test_embedding_time),
        "total": float(
            train_embedding_time
            + validation_embedding_time
            + test_embedding_time
        )
    }

    save_configuration(
        best_settings,
        best_validation_score,
        training_time,
        encoder_load_time,
        embedding_times,
        encoder_save_time,
        tuning_results,
        metrics,
        device
    )

    total_time = time.perf_counter() - overall_start

    print("\n" + "=" * 65)
    print("PHASE 6: SENTENCE-BERT COMPLETED")
    print("=" * 65)

    print(f"Best validation Macro F1: {best_validation_score:.4f}")
    print(f"Final test Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Total execution time: {total_time:.3f} seconds")
    print(f"Saved classifier: {CLASSIFIER_FILE}")
    print(f"Saved encoder: {ENCODER_DIR}")
    print(f"Saved predictions: {PREDICTION_FILE}")


if __name__ == "__main__":
    main()
