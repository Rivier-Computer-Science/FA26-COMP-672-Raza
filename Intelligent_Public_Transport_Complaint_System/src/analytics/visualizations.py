
"""Create and save complaint analytics charts."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from category_analysis import run_analysis
from trends import check_temporal_information

ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = ROOT / "artifacts" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def save_chart(filename):
    """Save the current chart as a high-resolution PNG."""

    output = FIGURE_DIR / filename

    plt.tight_layout()
    plt.savefig(
        output,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    print(f"Saved chart: {output}")


def plot_binary_distribution(binary_counts):
    plt.figure(figsize=(8, 6))

    ax = sns.barplot(
        data=binary_counts,
        x="Label",
        y="Record_Count"
    )

    ax.set_title("Complaint and Non-Complaint Distribution")
    ax.set_xlabel("Message Type")
    ax.set_ylabel("Number of Records")

    for container in ax.containers:
        ax.bar_label(container)

    save_chart("complaint_vs_non_complaint.png")


def plot_all_categories(all_categories):
    plt.figure(figsize=(12, 7))

    data = all_categories.sort_values(
        "Record_Count",
        ascending=False
    )

    ax = sns.barplot(
        data=data,
        x="Category",
        y="Record_Count"
    )

    ax.set_title("Distribution of All Complaint Categories")
    ax.set_xlabel("Category")
    ax.set_ylabel("Number of Records")
    plt.xticks(rotation=40, ha="right")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f")

    save_chart("all_category_distribution.png")


def plot_complaint_categories(complaint_categories):
    plt.figure(figsize=(12, 7))

    data = complaint_categories.sort_values(
        "Complaint_Count",
        ascending=False
    )

    ax = sns.barplot(
        data=data,
        x="Category",
        y="Complaint_Count"
    )

    ax.set_title("Distribution of Complaint Types")
    ax.set_xlabel("Complaint Category")
    ax.set_ylabel("Number of Complaints")
    plt.xticks(rotation=40, ha="right")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f")

    save_chart("complaint_category_distribution.png")


def plot_complaint_percentages(complaint_categories):
    plt.figure(figsize=(12, 7))

    data = complaint_categories.sort_values(
        "Percentage",
        ascending=False
    )

    ax = sns.barplot(
        data=data,
        x="Category",
        y="Percentage"
    )

    ax.set_title("Percentage of Each Complaint Category")
    ax.set_xlabel("Complaint Category")
    ax.set_ylabel("Percentage of Complaints")
    ax.set_ylim(0, max(100, data["Percentage"].max() + 5))
    plt.xticks(rotation=40, ha="right")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%")

    save_chart("complaint_category_percentages.png")


def plot_original_types(original_types):
    if original_types.empty:
        print("Original type chart skipped: Original_Type unavailable.")
        return

    data = original_types.head(15).sort_values(
        "Complaint_Count",
        ascending=True
    )

    plt.figure(figsize=(12, 8))

    ax = sns.barplot(
        data=data,
        x="Complaint_Count",
        y="Original_Type"
    )

    ax.set_title("Top 15 Original Complaint Types")
    ax.set_xlabel("Number of Complaints")
    ax.set_ylabel("Original Dataset Type")

    save_chart("top_15_original_complaint_types.png")


def plot_top_categories(complaint_categories):
    data = complaint_categories.head(5).copy()

    plt.figure(figsize=(8, 8))

    plt.pie(
        data["Complaint_Count"],
        labels=data["Category"],
        autopct="%1.1f%%",
        startangle=90
    )

    plt.title("Five Most Frequent Complaint Categories")
    plt.axis("equal")

    save_chart("top_5_complaint_categories.png")


def main():
    print("=" * 65)
    print("PHASE 8: COMPLAINT ANALYTICS AND VISUALIZATIONS")
    print("=" * 65)

    results = run_analysis()

    # Check dates and document whether temporal analysis is possible.
    temporal_report = check_temporal_information()

    plot_binary_distribution(results["binary_counts"])
    plot_all_categories(results["all_categories"])
    plot_complaint_categories(results["complaint_categories"])
    plot_complaint_percentages(results["complaint_categories"])
    plot_original_types(results["original_types"])
    plot_top_categories(results["complaint_categories"])

    print("\n" + "=" * 65)
    print("PHASE 8: ANALYTICS COMPLETED")
    print("=" * 65)

    print(f"Metrics saved in: {ROOT / 'artifacts' / 'metrics'}")
    print(f"Figures saved in: {FIGURE_DIR}")

    if not temporal_report["temporal_analysis_available"]:
        print("Temporal trends: unavailable because reliable dates are missing.")

    print("All available category analytics and charts were generated.")


if __name__ == "__main__":
    main()
