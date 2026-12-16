
"""Run the complete Phase 7 evaluation and comparison."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from evaluate import load_predictions, save_evaluation_results
from confusion_matrix import generate_confusion_matrices
from failure_analysis import analyze_failures

ROOT = Path(__file__).resolve().parents[2]

FIGURE_DIR = ROOT / "artifacts" / "figures"
METRICS_DIR = ROOT / "artifacts" / "metrics"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


def create_overall_comparison_chart(comparison):
    """Compare the main model evaluation metrics."""

    metrics = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1"
    ]

    chart_data = comparison[metrics].T

    ax = chart_data.plot(
        kind="bar",
        figsize=(12, 7),
        width=0.75
    )

    ax.set_title("TF-IDF vs Sentence-BERT: Overall Performance")
    ax.set_xlabel("Evaluation Metric")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend(title="Model")
    ax.grid(axis="y", alpha=0.3)

    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()

    output = FIGURE_DIR / "model_performance_comparison.png"

    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output}")


def create_category_f1_chart(category_comparison):
    """Compare F1-scores for each category."""

    chart_data = category_comparison.pivot(
        index="Category",
        columns="Model",
        values="F1-score"
    )

    chart_data = chart_data.sort_index()

    ax = chart_data.plot(
        kind="bar",
        figsize=(14, 8),
        width=0.8
    )

    ax.set_title("Category-Level F1-Score Comparison")
    ax.set_xlabel("Complaint Category")
    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 1)
    ax.legend(title="Model")
    ax.grid(axis="y", alpha=0.3)

    plt.xticks(rotation=40, ha="right")
    plt.tight_layout()

    output = FIGURE_DIR / "category_f1_comparison.png"

    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output}")


def create_category_metric_chart(category_comparison):
    """Compare category precision, recall and F1 for both models."""

    metrics = ["Precision", "Recall", "F1-score"]

    for metric in metrics:

        chart_data = category_comparison.pivot(
            index="Category",
            columns="Model",
            values=metric
        )

        ax = chart_data.plot(
            kind="bar",
            figsize=(14, 8),
            width=0.8
        )

        ax.set_title(f"Category-Level {metric} Comparison")
        ax.set_xlabel("Complaint Category")
        ax.set_ylabel(metric)
        ax.set_ylim(0, 1)
        ax.legend(title="Model")
        ax.grid(axis="y", alpha=0.3)

        plt.xticks(rotation=40, ha="right")
        plt.tight_layout()

        output = FIGURE_DIR / f"category_{metric.lower()}_comparison.png"

        plt.savefig(output, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"Saved: {output}")


def create_prediction_error_chart(failures):
    """Show the number of incorrect predictions for each model."""

    values = {
        "TF-IDF": int((~failures["TFIDF_Correct"]).sum()),
        "Sentence-BERT": int((~failures["SBERT_Correct"]).sum())
    }

    plt.figure(figsize=(8, 6))

    ax = sns.barplot(
        x=list(values.keys()),
        y=list(values.values())
    )

    ax.set_title("Incorrect Predictions by Model")
    ax.set_xlabel("Model")
    ax.set_ylabel("Number of Incorrect Predictions")
    ax.grid(axis="y", alpha=0.3)

    for container in ax.containers:
        ax.bar_label(container)

    plt.tight_layout()

    output = FIGURE_DIR / "incorrect_predictions_comparison.png"

    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output}")


def create_correct_prediction_chart(failures):
    """Compare the number of correct predictions."""

    values = {
        "TF-IDF": int(failures["TFIDF_Correct"].sum()),
        "Sentence-BERT": int(failures["SBERT_Correct"].sum())
    }

    plt.figure(figsize=(8, 6))

    ax = sns.barplot(
        x=list(values.keys()),
        y=list(values.values())
    )

    ax.set_title("Correct Predictions by Model")
    ax.set_xlabel("Model")
    ax.set_ylabel("Number of Correct Predictions")
    ax.grid(axis="y", alpha=0.3)

    for container in ax.containers:
        ax.bar_label(container)

    plt.tight_layout()

    output = FIGURE_DIR / "correct_predictions_comparison.png"

    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output}")


def create_class_distribution_chart(predictions):
    """Show the actual category distribution in the test dataset."""

    counts = (
        predictions["TF-IDF"]["Actual_Category"]
        .value_counts()
        .sort_values(ascending=False)
    )

    plt.figure(figsize=(12, 7))

    ax = sns.barplot(
        x=counts.index,
        y=counts.values
    )

    ax.set_title("Test Dataset Category Distribution")
    ax.set_xlabel("Category")
    ax.set_ylabel("Number of Records")

    plt.xticks(rotation=40, ha="right")
    plt.tight_layout()

    output = FIGURE_DIR / "test_category_distribution.png"

    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output}")


def print_final_comparison(overall_results):

    comparison = pd.DataFrame(overall_results).T

    print("\n" + "=" * 65)
    print("FINAL MODEL COMPARISON")
    print("=" * 65)

    print(
        comparison[
            [
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "weighted_f1"
            ]
        ].round(4)
    )

    tfidf_f1 = overall_results["TF-IDF"]["macro_f1"]
    sbert_f1 = overall_results["Sentence-BERT"]["macro_f1"]

    print("\nMacro F1 comparison:")

    if sbert_f1 > tfidf_f1:
        print("Sentence-BERT achieved the higher test Macro F1.")
    elif tfidf_f1 > sbert_f1:
        print("TF-IDF achieved the higher test Macro F1.")
    else:
        print("Both models achieved the same test Macro F1.")

    print(f"TF-IDF Macro F1: {tfidf_f1:.4f}")
    print(f"Sentence-BERT Macro F1: {sbert_f1:.4f}")
    print(f"Difference: {abs(sbert_f1 - tfidf_f1):.4f}")


def main():

    print("=" * 65)
    print("PHASE 7: MODEL EVALUATION AND COMPARISON")
    print("=" * 65)

    # Load and verify the two prediction files.
    predictions = load_predictions()

    # Calculate overall and category-level metrics.
    overall_results, category_results = save_evaluation_results(
        predictions
    )

    # Generate both confusion matrices.
    generate_confusion_matrices(predictions)

    # Analyze incorrect predictions and model disagreements.
    failures = analyze_failures(predictions)

    # Generate comparison charts.
    comparison = pd.DataFrame(overall_results).T

    create_overall_comparison_chart(comparison)

    category_comparison = pd.concat(
        [
            df.assign(Model=model_name)
            for model_name, df in category_results.items()
        ],
        ignore_index=True
    )

    create_category_f1_chart(category_comparison)
    create_category_metric_chart(category_comparison)
    create_prediction_error_chart(failures)
    create_correct_prediction_chart(failures)
    create_class_distribution_chart(predictions)

    print_final_comparison(overall_results)

    print("\n" + "=" * 65)
    print("PHASE 7: EVALUATION COMPLETED")
    print("=" * 65)

    print(f"Evaluation results: {METRICS_DIR}")
    print(f"Charts and figures: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
