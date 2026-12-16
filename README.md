# FA26-COMP-672-Raza
# Intelligent Public Transport Complaint Classification and Trend Analysis

## Zainab Ali Raza   


## Project Overview

Public transport passengers frequently use social media to report late services, ticketing problems, poor facilities, cleanliness issues and other concerns. Reviewing these messages manually takes time, especially when similar problems are described using different words.

This project uses natural language processing (NLP) to classify railway-related messages into meaningful complaint categories and analyse the distribution of those categories. Two supervised classification approaches are compared: TF-IDF with Logistic Regression and Sentence-BERT sentence embeddings with Logistic Regression.

Indian Railways tweets provide the case study. The results therefore describe this railway dataset, not all public transport operators or all passengers. The research implementation runs through Python scripts in Visual Studio Code. Flask, a database and a web interface are not needed to reproduce the experiments.

**Assigned repository:** [FA26-COMP-672-Raza](https://github.com/Rivier-Computer-Science/FA26-COMP-672-Raza)

**Project source:** [Intelligent_Public_Transport_Complaint_System](./Intelligent_Public_Transport_Complaint_System)

**Saved experimental results:** [View all artifacts on GitHub](https://github.com/Rivier-Computer-Science/FA26-COMP-672-Raza/tree/main/Intelligent_Public_Transport_Complaint_System/artifacts)

## 1. Research Question and Objectives

**Research question:** Does replacing TF-IDF features with pretrained Sentence-BERT embeddings improve the macro-F1 score of a Logistic Regression classifier on the same public transport complaint dataset?

The primary metric is macro-F1 because the dataset contains both frequent and infrequent classes. The directional success criterion is a higher held-out macro-F1 for Sentence-BERT. Accuracy, precision, recall, uncertainty and processing cost are also considered; a higher point estimate alone does not establish a reliable improvement.

The objectives are to:

- Clean and prepare real railway-related text.
- Preserve original labels and organise complaint messages into ten service categories, with a separate non-complaint class.
- Train a lexical baseline and a semantic representation-based classifier.
- Use shared stratified training, validation and test partitions.
- Compare class-level and overall performance, including paired uncertainty and error analysis.
- Identify common complaint categories and determine whether the data supports time-based analysis.
- Provide a reproducible Python workflow and saved experimental outputs.

The intended application is assisted categorisation and exploratory service-quality analysis, not fully automated complaint resolution.

## 2. Technology Stack

| Technology | Purpose |
| --- | --- |
| Python 3.13.0 | Programming language used in the original experiments |
| Visual Studio Code | Development environment and terminal execution |
| pandas | CSV loading, cleaning, category counts and result tables |
| NumPy | Numerical arrays, embeddings and resampling |
| scikit-learn | TF-IDF, stratified splitting, Logistic Regression and evaluation metrics |
| Sentence Transformers | Pretrained sentence encoding |
| PyTorch and Transformers | Backend for the pretrained encoder |
| Hugging Face Hub | Downloading the source dataset and pretrained model |
| joblib | Saving and loading fitted scikit-learn components |
| Matplotlib and seaborn | Confusion matrices and analytics figures |
| Git and GitHub | Version control, development history and final submission |

The original experiments were run on Windows using a Python virtual environment and CPU processing. No paid API or GPU was required. The recorded environment included pandas 3.1.1, NumPy 2.5.5, scikit-learn 1.9.1, sentence-transformers 6.3.0, torch 2.15.0, transformers 5.24.1, joblib 1.6.0, matplotlib 3.11.2, seaborn 0.13.2 and huggingface_hub 2.5.0. Use the repository's `requirements.txt` to install dependencies. These versions are from the recorded local package listing; verify the exact environment with the commands below. The original CPU model and RAM specification were not recorded in the supplied experiment outputs.

## 3. Dataset and Preparation

### Data source

- Dataset: [Indian Railways Complaint Tweets](https://huggingface.co/datasets/faizmubeen/indian_railways_complaint_tweets)
- Provider: Hugging Face, uploaded by `faizmubeen`.
- Original CSV: `inidian_railway_complaint_tweets.csv` (original filename spelling).
- Original fields: `Tweet`, `Label` and `Type`.
- Original size: 4,535 records, including 2,615 complaints and 1,920 non-complaints.
- Original `Type` field: 317 distinct values.

The dataset card listed an MIT licence when reviewed. Check its current usage and redistribution conditions, including applicable social-media terms, before redistributing text. Public availability does not establish consent to expose passenger identifiers. Do not enter booking references, phone numbers, names or other personal identifiers when demonstrating inference.

The exact historical dataset revision was not recorded in the experiment files available for this README. Use the original saved CSV and saved splits when reproducing the reported run. A new download may differ if the upstream dataset is updated.

### Cleaning and category preparation

The preparation scripts remove invalid records, decode HTML entities, normalise Unicode and whitespace, remove URLs and user mentions, remove hashtag markers, lowercase the text, and handle duplicate and conflicting records. Normalised text is stored as `Cleaned_Tweet` and the supervised target as `Category`.

| Preparation step | Records |
| --- | ---: |
| Original dataset | 4,535 |
| Invalid records excluded | 1 |
| Exact duplicate rows removed | 31 |
| Rows with conflicting binary labels excluded | 9 |
| Repeated normalised texts with the same label removed | 159 |
| Final processed dataset | 4,335 |
| Complaints | 2,549 |
| Non-complaints | 1,786 |

Original labels are retained for traceability. The ten consolidated complaint categories were produced by rule-based annotation. All 2,549 complaint labels were marked `auto_suggested`; they were not independently human-reviewed. The experiment evaluates agreement with these prepared labels rather than with an independently adjudicated ground truth.

### Class counts and saved partitions

| Category | Total | Train | Validation | Test |
| --- | ---: | ---: | ---: | ---: |
| Non-complaint | 1,786 | 1,250 | 268 | 268 |
| Punctuality | 709 | 496 | 107 | 106 |
| Facilities/service | 465 | 325 | 70 | 70 |
| Ticketing | 441 | 309 | 66 | 66 |
| Cleanliness | 287 | 201 | 43 | 43 |
| Other | 250 | 175 | 37 | 38 |
| Safety/security | 183 | 128 | 28 | 27 |
| Food/catering | 97 | 68 | 14 | 15 |
| Refunds/payments | 52 | 36 | 8 | 8 |
| Staff behaviour | 46 | 32 | 7 | 7 |
| Medical assistance | 19 | 13 | 3 | 3 |
| **Total** | **4,335** | **3,033** | **651** | **651** |

Both models use the same approximately 70/15/15 stratified split, with stratification by `Category` and random seed **42**. The scripts checked record coverage, non-overlapping record IDs and representation of all 11 classes in each split. Duplicate removal reduces leakage from repeated text, although related messages from the same conversation may still remain.

## 4. Models and Experimental Design

### TF-IDF baseline

TF-IDF converts cleaned text into a sparse numerical representation based on term frequency and inverse document frequency. Logistic Regression learns a multiclass prediction from these features.

The validation search evaluated 12 configurations, including unigrams, bigrams, minimum document frequency, regularisation strength and class weights. The fitted vectorizer and classifier are saved together in one joblib dictionary.

### Sentence-BERT proposed model

The proposed approach uses [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) to convert each message into a dense 384-dimensional sentence embedding.

The encoder remains frozen. Only Logistic Regression is trained on the embeddings. The encoder performs its own tokenisation, contextual encoding and pooling. Its model card specifies truncation beyond 256 wordpieces. Local saved encoder files should be used for inference when available.

| Setting | TF-IDF | Sentence-BERT |
| --- | --- | --- |
| Classifier | Logistic Regression | Logistic Regression |
| Feature representation | Sparse unigrams | Dense 384-dimensional embeddings |
| ngram_range | (1, 1) | Not applicable |
| min_df | 1 | Not applicable |
| C | 0.5 | 2.0 |
| Class weights | balanced | balanced |
| Solver | lbfgs | lbfgs |
| Max iterations | 2,000 | 2,000 |
| Random seed | 42 | 42 |
| Embedding normalisation | Not applicable | True |
| Embedding batch size | Not applicable | 32 |
| Encoder device | Not applicable | CPU |
| Validation configurations | 12 | 8 |
| Best validation macro-F1 | 0.5546 | 0.5284 |

Model settings were selected using validation macro-F1. Each selected model was refitted on the combined training and validation records (3,684 rows) before evaluation on the same 651 held-out test records. The original encoder's exact Hub revision was not recorded in the saved configuration available here; the local encoder directory, when present, is the preferred reproduction source.

### Controlled diagnostic

The shared Logistic Regression classifier and shared splits allow comparison of text representations. The final selected regularisation values differ, so the final test difference cannot be attributed solely to the representation. The validation search provides an additional matched-setting diagnostic:

| Configuration (C = 0.5) | TF-IDF macro-F1 | Sentence-BERT macro-F1 |
| --- | ---: | ---: |
| Unweighted Logistic Regression | 0.2703 | 0.4010 |
| Balanced Logistic Regression | 0.5546 | 0.5013 |

Class balancing improved validation macro-F1 for both models at this setting. TF-IDF performed better on validation at the matched balanced setting. The diagnostic uses validation data only.

### Connection to course material

| Textbook chapter | Application in the project |
| --- | --- |
| Chapter 2 — Words and Tokens | Text normalisation, tokenisation and handling noisy social-media messages |
| Chapter 4 — Logistic Regression and Text Classification | Multiclass supervised learning, regularisation and class weighting |
| Chapter 5 — Embeddings | Dense numerical representations of sentence meaning |
| Chapter 7 — Transformers and Pretraining | Reusing a frozen pretrained transformer encoder rather than training a large model from scratch |

The comparison links traditional lexical representations with modern contextual sentence representations while keeping the downstream classifier family consistent.

## 5. Source Code and Output Structure

The following is the intended layout of the research submission. The project is inside the assigned repository, not a separate Git repository.

```text
FA26-COMP-672-Raza/
├── README.md
├── .gitignore
├── LICENSE
└── Intelligent_Public_Transport_Complaint_System/
    ├── requirements.txt
    ├── data/
    │   ├── raw/
    │   ├── annotated/
    │   ├── processed/
    │   └── splits/
    ├── src/
    │   ├── data/
    │   │   ├── download_dataset.py
    │   │   ├── inspect_dataset.py
    │   │   ├── validate_dataset.py
    │   │   ├── prepare.py
    │   │   ├── annotate.py
    │   │   ├── label_mapping.py
    │   │   └── split_dataset.py
    │   ├── models/
    │   │   ├── tfidf_model.py
    │   │   └── sbert_model.py
    │   ├── evaluation/
    │   │   ├── evaluate.py
    │   │   ├── confusion_matrix.py
    │   │   ├── compare_models.py
    │   │   └── failure_analysis.py
    │   └── analytics/
    │       ├── category_analysis.py
    │       ├── trends.py
    │       └── visualizations.py
    └── artifacts/
        ├── models/
        │   ├── tfidf/
        │   └── sbert/
        ├── predictions/
        ├── metrics/
        └── figures/
```

Data and artifact subdirectories are created or populated by the workflow. Raw data or large encoder files may need to be regenerated rather than tracked in Git. Auxiliary configuration or utility files can remain if imported by the scripts.

| Entry point | Function |
| --- | --- |
| `download_dataset.py` | Retrieves the original dataset |
| `inspect_dataset.py`, `validate_dataset.py` | Inspect records, source labels, quality and date availability |
| `prepare.py`, `annotate.py`, `label_mapping.py` | Prepare cleaned text and consolidated categories |
| `split_dataset.py` | Creates reproducible stratified partitions |
| `tfidf_model.py` | Tunes, trains and tests the lexical baseline |
| `sbert_model.py` | Encodes text, tunes the classifier, trains and tests the proposed model |
| `compare_models.py` | Runs evaluation, confusion matrices and failure analysis using saved test predictions |
| `visualizations.py` | Runs category analysis, date availability checks and analytics visualisation |

The last two scripts are the top-level evaluation and analytics entry points; their related modules support these operations.

## 6. Installation and Execution in Visual Studio Code

### Step 1 — Clone the assigned repository and open the project

Install Python, Git and Visual Studio Code. Enable the Python extension in Visual Studio Code. Open a PowerShell terminal in the directory where the repository should be downloaded.

```powershell
git clone https://github.com/Rivier-Computer-Science/FA26-COMP-672-Raza.git
cd FA26-COMP-672-Raza\Intelligent_Public_Transport_Complaint_System
code .
```

If the repository is already cloned, open the existing project folder in Visual Studio Code instead. Select **Terminal > New Terminal** and confirm that the terminal's working directory is the project directory containing `src` and `artifacts`.

```powershell
Get-Location
Get-ChildItem
```

For all commands below, stay inside `Intelligent_Public_Transport_Complaint_System`, rather than the outer repository directory.

### Step 2 — Set up the Python environment

```powershell
python --version
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

Select `venv\Scripts\python.exe` as the Python interpreter in Visual Studio Code. If PowerShell prevents virtual environment activation, there is no need to change system security settings: use ` .\venv\Scripts\python.exe ` instead of `python` in the commands.

If the dependency file appears as `requirements.txt.txt` due to hidden Windows file extensions, rename it to `requirements.txt` before installation. Use the repository dependency specification rather than indiscriminately upgrading model libraries. Saved joblib models may require the scikit-learn version used to train them.

The original package listing can be checked against the current environment:

```powershell
python --version
python -m pip list
python -m pip freeze
Get-CimInstance Win32_Processor | Select-Object Name
Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory
```

Internet access is needed for the initial dataset and pretrained encoder download unless copies are already available locally.

### Step 3 — Download and verify the dataset

```powershell
python src/data/download_dataset.py
python src/data/inspect_dataset.py
python src/data/validate_dataset.py
Get-ChildItem data/raw
```

The original run downloaded the CSV from Hugging Face into `data/raw/`. Inspect the source columns, label distributions, missing values, duplicates and available date fields.

If the exact original CSV is already present, do not replace it unnecessarily. If a new download differs from the original dataset, retain the original for comparison and report the difference.

### Step 4 — Clean data and generate category labels

```powershell
python src/data/prepare.py
python src/data/annotate.py
python src/data/prepare.py
```

The first preparation run creates the annotation template when required. The annotation script generates automatic category labels. The second preparation run joins the labels and saves the final processed data.

Expected output from the original run:

- `data/annotated/complaint_annotations.csv`
- `data/processed/processed_complaints.csv`
- 4,335 processed records, no duplicate record IDs, and 11 target classes.
- 2,549 complaint records marked `auto_suggested`, plus 1,786 non-complaint records.

Do not change annotation statuses to `reviewed` unless actual human review has taken place.

### Step 5 — Create or verify the common splits

```powershell
python src/data/split_dataset.py
Get-ChildItem data/splits
```

Expected output:

- `train.csv` — 3,033 records
- `validation.csv` — 651 records
- `test.csv` — 651 records
- `split_distribution.csv`
- `split_config.json`

Keep the saved original partitions unchanged when checking the submitted experiments. Both models must use identical record IDs and labels.

### Step 6 — Train the TF-IDF baseline

```powershell
python src/models/tfidf_model.py
```

The script evaluates candidate settings on validation data, refits the selected model and produces held-out predictions. The original run saved:

- `artifacts/models/tfidf/tfidf_logistic_regression.joblib`
- `artifacts/models/tfidf/tfidf_config.json`
- `artifacts/predictions/tfidf_test_predictions.csv`
- `artifacts/metrics/tfidf_metrics.json`
- `artifacts/metrics/tfidf_validation_results.csv`

The joblib file contains both the fitted vectorizer and the classifier; no separate `tfidf_vectorizer.joblib` is needed.

### Step 7 — Train the Sentence-BERT model

```powershell
python src/models/sbert_model.py
```

The script loads the pretrained encoder, generates sentence embeddings, selects Logistic Regression settings using validation data and saves the final classifier and test predictions.

The original run saved:

- `artifacts/models/sbert/sbert_logistic_regression.joblib`
- `artifacts/models/sbert/sbert_config.json`
- `artifacts/models/sbert/sentence_transformer/`
- `artifacts/models/sbert/embeddings/` (cached embeddings)
- `artifacts/predictions/sbert_test_predictions.csv`
- `artifacts/metrics/sbert_metrics.json`
- `artifacts/metrics/sbert_validation_results.csv`

If the large encoder or cached embeddings were not uploaded to GitHub, this training step recreates them. Model download and embedding generation may take several minutes on a CPU. Exact timings differ across machines.

### Step 8 — Evaluate and compare the models

```powershell
python src/evaluation/compare_models.py
```

This command reads both saved prediction files, checks their record IDs and actual labels, calculates classification metrics, creates confusion matrices and generates the failure analysis and comparison figures.

### Step 9 — Generate complaint analytics

```powershell
python src/analytics/visualizations.py
```

This command produces complaint and non-complaint distributions, category frequencies, percentages, original category summaries, date-availability information and PNG charts. The original data does not support monthly or yearly trend analysis.

### Quick review without retraining

If the saved predictions, processed data and result files are already available, a reviewer can view the results directly on GitHub or run Steps 8 and 9 without retraining either model. These scripts overwrite their generated outputs when rerun. Preserve a copy of the submitted artifacts when comparing reproduction runs.

```powershell
Get-Content artifacts/metrics/evaluation_results.json
Import-Csv artifacts/metrics/model_comparison.csv | Format-Table -AutoSize
Get-ChildItem artifacts/figures
Get-ChildItem artifacts/metrics
```

Open the PNG files in the Visual Studio Code Explorer or Windows File Explorer:

```powershell
explorer .\artifacts\figures
explorer .\artifacts\metrics
```

### Step 10 — Demonstrate inference on new text (no web interface required)

The following PowerShell block is a standalone demonstration using the saved model formats. It does not require Flask or a database and does not retrain either classifier. The normalisation below follows the earlier inference workflow; compare it to `prepare.py` if the training cleaning rules have changed. Only load joblib files generated by this project or obtained from a trusted source.

Run the entire block in the activated PowerShell terminal. If activation was skipped, replace the final `python -` with `.\venv\Scripts\python.exe -`.

```powershell
@'
from pathlib import Path
import html
import re
import unicodedata

import joblib
from sentence_transformers import SentenceTransformer

root = Path("artifacts/models")
tfidf = joblib.load(root / "tfidf/tfidf_logistic_regression.joblib")
sbert = joblib.load(root / "sbert/sbert_logistic_regression.joblib")
encoder_path = root / "sbert/sentence_transformer"

if not encoder_path.is_dir():
    raise FileNotFoundError("Run sbert_model.py to recreate the saved encoder.")

encoder = SentenceTransformer(str(encoder_path), device="cpu")

def clean(text):
    text = html.unescape(str(text))
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = text.replace("#", "")
    return re.sub(r"\s+", " ", text).strip().lower()

def classify(text):
    cleaned = clean(text)
    if len(cleaned) < 5 or not any(ch.isalnum() for ch in cleaned):
        print("Invalid input: enter a meaningful message of at least 5 characters.")
        return

    sparse = tfidf["vectorizer"].transform([cleaned])
    if sparse.nnz == 0:
        print("TF-IDF: no recognised vocabulary; human review recommended.")
    else:
        classifier = tfidf["classifier"]
        label = classifier.predict(sparse)[0]
        score = classifier.predict_proba(sparse)[0].max()
        print(f"TF-IDF: {label} (score {score:.3f})")

    embedding = encoder.encode(
        [cleaned], normalize_embeddings=True, convert_to_numpy=True,
        show_progress_bar=False
    )
    label = sbert.predict(embedding)[0]
    score = sbert.predict_proba(embedding)[0].max()
    print(f"Sentence-BERT: {label} (score {score:.3f})")

examples = [
    "My train has been delayed by three hours.",
    "The toilet in the coach is dirty and has no water.",
    "The booking website failed to confirm my ticket.",
    "Thank you for the comfortable journey.",
    "",
    "https://example.org",
    "zzzxxyyqqq",
]

for message in examples:
    print("\nInput:", repr(message))
    classify(message)
'@ | python -
```

These are illustrative new inputs, not additional test-set results. The printed model predictions must be observed rather than assumed to match the examples' intended categories. Empty and URL-only messages should be rejected; a message with no recognised TF-IDF features should trigger the vocabulary warning. Prediction probabilities are not calibrated confidence guarantees, and safety or medical complaints must receive human review.

## 7. Saved Experimental Results

All available results from the submitted experiments are organised in the [artifacts directory](https://github.com/Rivier-Computer-Science/FA26-COMP-672-Raza/tree/main/Intelligent_Public_Transport_Complaint_System/artifacts).

| Directory | Contents |
| --- | --- |
| [models](./Intelligent_Public_Transport_Complaint_System/artifacts/models) | Classifiers, vectorizer, model configurations and saved encoder where included |
| [predictions](./Intelligent_Public_Transport_Complaint_System/artifacts/predictions) | Held-out predictions from both models |
| [metrics](./Intelligent_Public_Transport_Complaint_System/artifacts/metrics) | Metrics, tuning results, confusion matrices, failure analysis and complaint statistics |
| [figures](./Intelligent_Public_Transport_Complaint_System/artifacts/figures) | Saved PNG visualisations |

Important result files in `artifacts/metrics/`:

| File | Purpose |
| --- | --- |
| `tfidf_metrics.json`, `sbert_metrics.json` | Individual test results |
| `tfidf_validation_results.csv`, `sbert_validation_results.csv` | Validation search settings and scores |
| `model_comparison.csv` | Overall model comparison |
| `category_metrics_comparison.csv` | Per-category precision, recall and F1 |
| `evaluation_results.json` | Combined evaluation results |
| `tfidf_confusion_matrix.csv`, `sentencebert_confusion_matrix.csv` | Actual versus predicted class counts |
| `failure_analysis.csv` | Paired predictions and outcomes for all test records |
| `incorrect_predictions.csv`, `model_disagreements.csv` | Error and disagreement records |
| `complaint_analytics_summary.json` | Final dataset summary |
| `binary_label_distribution.csv`, `all_category_distribution.csv` | Binary and multiclass distributions |
| `complaint_category_distribution.csv`, `original_type_distribution.csv` | Complaint-only category and source-type distributions |
| `temporal_analysis_report.json`, `temporal_analysis_limitation.txt` | Evidence for unavailable time-based analysis |

### Overall held-out performance

| Metric | TF-IDF + LR | Sentence-BERT + LR |
| --- | ---: | ---: |
| Accuracy | **0.6697** | 0.6482 |
| Macro precision | **0.4870** | 0.4837 |
| Macro recall | 0.4895 | **0.6243** |
| Macro-F1 | 0.4820 | **0.5188** |
| Weighted F1 | **0.6696** | 0.6641 |
| Correct classifications | 436 | 422 |
| Incorrect classifications | 215 | 229 |
| Test records | 651 | 651 |

Precision measures how many assigned labels are correct; recall measures how many reference-class examples are recovered. F1 is their harmonic mean. Macro averaging gives every class equal weight, while weighted averaging uses the number of examples in each class.

![Overall model performance](./Intelligent_Public_Transport_Complaint_System/artifacts/figures/model_performance_comparison.png)

*Figure 1. Overall experimental comparison on the same 651 held-out records.*

Sentence-BERT achieved a 0.0369 higher macro-F1, or approximately 3.69 percentage points, and a 0.1348 higher macro recall. TF-IDF correctly classified 14 more test examples and achieved approximately 2.15 percentage points higher accuracy. Neither model is consistently better on every metric.

### Category-level F1 scores

| Category | TF-IDF | Sentence-BERT | Test count |
| --- | ---: | ---: | ---: |
| Cleanliness | 0.563 | 0.617 | 43 |
| Facilities/service | 0.547 | 0.425 | 70 |
| Food/catering | 0.378 | 0.426 | 15 |
| Medical assistance | 0.400 | 0.545 | 3 |
| Non-complaint | 0.833 | 0.825 | 268 |
| Other | 0.152 | 0.279 | 38 |
| Punctuality | 0.730 | 0.707 | 106 |
| Refunds/payments | 0.429 | 0.571 | 8 |
| Safety/security | 0.492 | 0.545 | 27 |
| Staff behaviour | 0.133 | 0.143 | 7 |
| Ticketing | 0.647 | 0.624 | 66 |

![Category-level F1 comparison](./Intelligent_Public_Transport_Complaint_System/artifacts/figures/category_f1_comparison.png)

*Figure 2. Category-level test F1 scores. Low support makes some class estimates unstable.*

Sentence-BERT improved F1 for seven categories, including cleanliness, refunds/payments and safety/security. TF-IDF retained stronger F1 for punctuality, ticketing, facilities/service and non-complaint. Staff behaviour was difficult for both models. The perfect recall of Sentence-BERT for medical assistance refers to only three test examples and does not establish dependable emergency detection.

### Confusion matrices

![TF-IDF confusion matrix](./Intelligent_Public_Transport_Complaint_System/artifacts/figures/tfidf_confusion_matrix.png)

*Figure 3. TF-IDF confusion matrix.*

![Sentence-BERT confusion matrix](./Intelligent_Public_Transport_Complaint_System/artifacts/figures/sentencebert_confusion_matrix.png)

*Figure 4. Sentence-BERT confusion matrix.*

The matrices show disagreements between related categories. For example, 11 reference facilities/service messages were classified as cleanliness by TF-IDF, compared with 10 by Sentence-BERT.

### Runtime and computational cost

| Observed measurement | TF-IDF | Sentence-BERT |
| --- | ---: | ---: |
| Complete training script duration | 47.520 s | 204.824 s |
| Final classifier or pipeline fitting | 1.659 s | 4.002 s |
| Embedding generation across all splits | Not applicable | 126.135 s |
| Test embedding generation | Not applicable | 19.969 s |
| Reported test prediction stage | 0.089 s | 0.002 s |

The Sentence-BERT prediction stage uses already computed embeddings. Including test embedding generation, its test processing took approximately 19.972 seconds. TF-IDF's recorded test stage included feature transformation. Therefore, the small classifier-only Sentence-BERT time should not be interpreted as faster end-to-end inference. These measurements describe individual original runs, not repeated speed benchmarks.

## 8. Paired Uncertainty and Failure Analysis

Paired test outcomes were calculated by aligning both predictions on the same record IDs.

| Outcome | Records |
| --- | ---: |
| Both models correct | 361 |
| Only TF-IDF correct | 75 |
| Only Sentence-BERT correct | 61 |
| Both models incorrect | 154 |
| Total | 651 |

The two models predicted different labels for 194 records.

A paired bootstrap over the 651 test records used 10,000 resamples with replacement and random seed 42. Each draw used the same indices for both models. Macro-F1 was calculated over the fixed set of 11 classes, with missing-class F1 treated as zero. The 95% percentile interval describes test-sample uncertainty for these fitted models and prepared labels, not training variability or annotation uncertainty.

| Difference (Sentence-BERT minus TF-IDF) | Observed | 95% bootstrap interval |
| --- | ---: | --- |
| Macro-F1 | +0.0369 | [-0.0361, 0.1127] |
| Accuracy | -0.0215 | [-0.0568, 0.0138] |

Both intervals include zero. The observed macro-F1 improvement supports the directional hypothesis, but the comparison does not establish a statistically reliable advantage.

### Reproduce the paired bootstrap from saved results

The uncertainty calculation was performed from the paired CSV during report preparation. This standalone block makes the calculation reproducible even if the original evaluation script does not implement resampling. Run it from the project folder in PowerShell, with the environment active. It does not change any model files.

```powershell
@'
from pathlib import Path
import json
import numpy as np
import pandas as pd

path = Path("artifacts/metrics/failure_analysis.csv")
df = pd.read_csv(path)
assert len(df) == 651 and df["Record_ID"].is_unique

classes = sorted(df["Actual_Category"].unique())
assert len(classes) == 11
lookup = {label: i for i, label in enumerate(classes)}
y = df["Actual_Category"].map(lookup).to_numpy(dtype=int)
a = df["TFIDF_Prediction"].map(lookup).to_numpy(dtype=int)
b = df["SBERT_Prediction"].map(lookup).to_numpy(dtype=int)
k = len(classes)

def scores(y_true, predicted):
    matrix = np.bincount(k * y_true + predicted, minlength=k*k).reshape(k, k)
    tp = np.diag(matrix)
    denom = matrix.sum(axis=0) + matrix.sum(axis=1)
    f1 = np.divide(2 * tp, denom, out=np.zeros(k), where=denom != 0)
    return np.array([f1.mean(), (y_true == predicted).mean()])

observed = scores(y, b) - scores(y, a)
rng = np.random.default_rng(42)
diff = np.empty((10000, 2))
for i in range(len(diff)):
    idx = rng.integers(0, len(y), size=len(y))
    diff[i] = scores(y[idx], b[idx]) - scores(y[idx], a[idx])

low, high = np.percentile(diff, [2.5, 97.5], axis=0)
result = {
    "seed": 42,
    "test_records": len(y),
    "resamples": len(diff),
    "difference": "Sentence-BERT minus TF-IDF",
    "macro_f1": {"observed": float(observed[0]), "95_percent_ci": [float(low[0]), float(high[0])]},
    "accuracy": {"observed": float(observed[1]), "95_percent_ci": [float(low[1]), float(high[1])]}
}
print(json.dumps(result, indent=2))
path.with_name("paired_bootstrap_results.json").write_text(
    json.dumps(result, indent=2), encoding="utf-8"
)
'@ | python -
```

### Representative failure cases

The following summaries are paraphrases of actual held-out examples from `failure_analysis.csv`, rather than newly invented test results.

| Message summary | Reference category | TF-IDF prediction | Sentence-BERT prediction |
| --- | --- | --- | --- |
| Train rescheduled without announcement | Facilities/service | Punctuality | Punctuality |
| Used blanket with hair | Facilities/service | Facilities/service | Cleanliness |
| Praise for a new coach | Non-complaint | Cleanliness | Non-complaint |
| Question about an early reservation chart | Ticketing | Ticketing | Non-complaint |
| Immediate ticket cancellation without refund | Ticketing | Refunds/payments | Refunds/payments |
| Safety concern about coach separation | Safety/security | Facilities/service | Safety/security |

The errors illustrate overlap between service categories, indirect complaint wording, limited context and possible inaccuracies in rule-based reference labels. A prediction that disagrees with an automatically assigned label may still be a reasonable interpretation of the original message.

## 9. Complaint Analytics and Main Findings

Of the 4,335 processed messages, 58.8% were complaints and 41.2% were non-complaints.

![Complaint category counts](./Intelligent_Public_Transport_Complaint_System/artifacts/figures/complaint_category_distribution.png)

*Figure 5. Distribution among the 2,549 automatically categorised complaint messages.*

| Complaint category | Count | Share of complaints |
| --- | ---: | ---: |
| Punctuality | 709 | 27.81% |
| Facilities/service | 465 | 18.24% |
| Ticketing | 441 | 17.30% |
| Cleanliness | 287 | 11.26% |
| Other | 250 | 9.81% |
| Safety/security | 183 | 7.18% |
| Food/catering | 97 | 3.81% |
| Refunds/payments | 52 | 2.04% |
| Staff behaviour | 46 | 1.80% |
| Medical assistance | 19 | 0.75% |

Punctuality was the largest complaint category, followed by facilities/service and ticketing. These three account for approximately 63.35% of the complaint subset. The original source types also placed punctuality first.

No reliable submission date or timestamp was found. Monthly and yearly temporal trends are therefore unavailable. Dates mentioned inside tweet text are not treated as submission dates, and no artificial dates were generated. The analytics describe category frequency within the dataset, not trends over time, network-wide incident rates or complaint severity.

## 10. Limitations and Responsible Use

- Ten complaint categories were assigned using rules without independent human validation. The evaluation measures agreement with these weak labels.
- The dataset is imbalanced, with only 19 medical-assistance records and 46 staff-behaviour records in total.
- Short messages, indirect complaints, spelling variation, code-switching and overlapping issues can produce ambiguous categories.
- The English-oriented pretrained encoder was not separately evaluated across languages, dialects, demographic groups or different public transport systems.
- The original source does not provide reliable submission dates.
- The bootstrap interval is compatible with no improvement, and the runtime measurements are from single runs.
- The system was not evaluated as an emergency response tool or a live complaint-management service.
- Automated test coverage has not been established. Check representative predictions and invalid input handling before relying on the system.

Use the model to assist human reviewers, not to approve or dismiss complaints automatically. Medical and safety-related messages must be reviewed by a responsible person. Avoid exposing passenger identifiers or raw sensitive text in a public repository. Where redistribution is not permitted, retain the download instructions, preprocessing code, split identifiers, anonymised prediction labels and aggregate results instead of publishing the original messages.

## 11. Conclusion

The experiment demonstrates a complete complaint classification and category analysis workflow using conventional and pretrained language representations. Sentence-BERT achieved a higher test macro-F1 and recall, while TF-IDF achieved higher test accuracy, stronger validation macro-F1 and lower end-to-end processing cost. The paired bootstrap interval does not establish a statistically reliable improvement.

Punctuality, facilities/service and ticketing were the most frequent categories within the collected complaint subset. Missing submission dates prevented temporal analysis. Future work should focus on independent category annotation, additional rare-class examples, dated multilingual data, improved privacy protection and evaluation across different transport services.

## 12. Reproducibility and Submission

The final version is identified by the Git commit recorded in Canvas. The assigned repository preserves development history and the committed code, configuration files and experimental evidence.

To identify the submitted revision after completing the README and all final commits, run from the cloned repository:

```powershell
git remote -v
git status
git log -1 --oneline
git rev-parse HEAD
```

Ensure the working tree is clean and the intended commit has been pushed to the assigned GitHub repository. Copy the full commit hash into the Canvas submission or the final report, alongside the repository URL. Do not add the hash of a pre-README commit as the final submission identifier.

Do not commit virtual environments, package caches, authentication tokens, local runtime databases or sensitive passenger data. The repository licence is identified by the root `LICENSE` file (shown as AGPL-3.0 in GitHub). Dataset and pretrained-model terms remain separate from the repository's source-code licence.

## 13. References and Acknowledgments

- Jurafsky, D., & Martin, J. H. (2026). *Speech and language processing* (3rd ed. draft). [Textbook](https://web.stanford.edu/~jurafsky/slp3/)
- faizmubeen. (n.d.). *Indian Railways Complaint Tweets* [Data set]. [Dataset card](https://huggingface.co/datasets/faizmubeen/indian_railways_complaint_tweets)
- Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. *Information Processing & Management, 24*(5), 513–523. [DOI](https://doi.org/10.1016/0306-4573(88)90021-0)
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. [ACL Anthology](https://doi.org/10.18653/v1/D19-1410)
- Sentence Transformers. (n.d.). *all-MiniLM-L6-v2* [Pretrained model]. [Model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. [Article](https://www.jmlr.org/papers/v12/pedregosa11a.html)
- McKinney, W. (2010). Data structures for statistical computing in Python. [DOI](https://doi.org/10.25080/Majora-92bf1922-00a)
- Sokolova, M., & Lapalme, G. (2009). A systematic analysis of performance measures for classification tasks. *Information Processing & Management, 45*(4), 427–437. [DOI](https://doi.org/10.1016/j.ipm.2009.03.002)
- Koehn, P. (2004). Statistical significance tests for machine translation evaluation. [ACL Anthology](https://aclanthology.org/W04-3250/)
- Ratner, A., et al. (2020). Snorkel: Rapid training data creation with weak supervision. *The VLDB Journal, 29*, 709–730. [DOI](https://doi.org/10.1007/s00778-019-00552-1)

The public dataset, pretrained encoder and software libraries are external resources. The individual project work includes organising the project, preparing and running the data pipeline, running the model experiments, examining results and maintaining the assigned repository. Generative-tool assistance was used for code suggestions, debugging, documentation and report preparation. The numerical results are based on the saved experimental outputs and the stated paired resampling analysis, not generated estimates. The pretrained encoder was reused rather than trained from scratch.
