
"""Generate confusion matrices for both models."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from sklearn.metrics import confusion_matrix as calculate_confusion_matrix

from evaluate import load_predictions

ROOT = Path(__file__).resolve().parents[2]

FIGURE_DIR = ROOT / "artifacts" / "figures"
METRICS_DIR = ROOT / "artifacts" / "metrics"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


def generate_confusion_matrices(predictions):

    all_labels = sorted(
        set(predictions["TF-IDF"]["Actual_Category"].astype(str))
    )

    for model_name, df in predictions.items():

        actual = df["Actual_Category"].astype(str)
        predicted = df["Predicted_Category"].astype(str)

        matrix = calculate_confusion_matrix(
            actual,
            predicted,
            labels=all_labels
        )

        matrix_df = pd.DataFrame(
            matrix,
            index=all_labels,
            columns=all_labels
        )

        safe_name = model_name.lower().replace("-", "").replace(" ", "_")

        matrix_df.to_csv(
            METRICS_DIR / f"{safe_name}_confusion_matrix.csv",
            encoding="utf-8-sig"
        )

        plt.figure(figsize=(13, 10))

        sns.heatmap(
            matrix_df,
            annot=True,
            fmt="d",
            cmap="Blues",
            linewidths=0.5,
            cbar=True
        )

        plt.title(
            f"{model_name} - Confusion Matrix",
            fontsize=15,
            pad=15
        )
        plt.xlabel("Predicted Category")
        plt.ylabel("Actual Category")
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()

        output_file = FIGURE_DIR / f"{safe_name}_confusion_matrix.png"

        plt.savefig(
            output_file,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Saved confusion matrix: {output_file}")


if __name__ == "__main__":
    prediction_data = load_predictions()
    generate_confusion_matrices(prediction_data)
