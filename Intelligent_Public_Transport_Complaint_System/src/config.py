
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

PROCESSED_DATA = DATA_DIR / "processed" / "processed_complaints.csv"

TFIDF_DIR = ARTIFACTS_DIR / "models" / "tfidf"
SBERT_DIR = ARTIFACTS_DIR / "models" / "sbert"

TFIDF_VECTORIZER = TFIDF_DIR / "tfidf_vectorizer.joblib"
TFIDF_CLASSIFIER = TFIDF_DIR / "tfidf_logistic_regression.joblib"

SBERT_CLASSIFIER = SBERT_DIR / "sbert_logistic_regression.joblib"
SBERT_ENCODER = SBERT_DIR / "sentence_transformer"

FIGURES_DIR = ARTIFACTS_DIR / "figures"
METRICS_DIR = ARTIFACTS_DIR / "metrics"

DATABASE_DIR = ROOT_DIR / "database"
DATABASE_FILE = DATABASE_DIR / "complaints.db"
SCHEMA_FILE = DATABASE_DIR / "schema.sql"

SECRET_KEY = "change-this-local-development-key"

HOST = "127.0.0.1"
PORT = 5000
DEBUG = True

RANDOM_SEED = 42
