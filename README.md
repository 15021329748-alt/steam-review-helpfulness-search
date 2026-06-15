# Steam Review Helpfulness Prediction and Quality-Aware Semantic Search

This project develops an end-to-end NLP pipeline for predicting whether a Steam review will receive high helpfulness and for retrieving semantically relevant, high-quality reviews.

The system combines traditional sparse text features, behavioral metadata, MiniLM sentence embeddings, and FAISS-based semantic retrieval.

## Project Overview

The project contains two connected tasks:

1. **Helpfulness prediction**  
   Classify whether a review is a high-helpfulness review.

2. **Quality-aware semantic search**  
   Retrieve reviews that are semantically relevant to a user query and rerank them using predicted helpfulness.

## Dataset

The original dataset contains:

- **416,204 reviews**
- **1,795 games**

After applying the exposure-window rule, minimum eligible-review requirement, and duplicate-text removal, the modeling sample contains:

- **289,167 reviews**
- **381 games**

The original review data are not included in this repository because of file size and redistribution considerations.

## Target Definition

A review is labeled as high helpfulness when:

- its `votes_up` value is at or above the within-game 80th percentile; and
- it has at least two helpful votes.

Using a within-game threshold reduces distortion caused by large differences in game popularity and review exposure.

## Leakage-Safe Data Split

Reviews are split by `gameid`, so reviews from the same game cannot appear in more than one subset.

| Split | Reviews | Games | Positive rate |
|---|---:|---:|---:|
| Train | 201,071 | 266 | 15.72% |
| Validation | 45,619 | 57 | 13.46% |
| Test | 42,477 | 58 | 17.29% |

Checks confirmed:

- no game overlap across splits;
- no duplicate review-text overlap across splits.

## Models

The project evaluates:

- TF-IDF + Logistic Regression
- Metadata-only Logistic Regression
- TF-IDF + Metadata Logistic Regression
- MiniLM embeddings + Logistic Regression
- MiniLM embeddings + length and recommendation metadata
- Metadata ablation models

## Test-Set Results

| Model | ROC-AUC | PR-AUC | F1 |
|---|---:|---:|---:|
| TF-IDF only | 0.6634 | 0.3148 | 0.3528 |
| Metadata only | 0.7157 | 0.3504 | 0.3983 |
| **TF-IDF + Metadata** | **0.7217** | **0.3581** | 0.4045 |
| MiniLM only | 0.6892 | 0.3054 | 0.3820 |
| MiniLM + Length + voted-up | 0.7214 | 0.3553 | **0.4051** |

![Model comparison](figures/model_comparison_pr_auc.png)

The strongest PR-AUC is achieved by the combined TF-IDF and metadata model. MiniLM embeddings improve semantic representation but do not outperform TF-IDF by themselves. Length-related variables and recommendation direction provide particularly strong predictive information.

## Ablation Study

![Ablation study](figures/ablation_study_pr_auc.png)

The ablation study shows that review length features account for a substantial share of predictive performance. Adding recommendation direction further improves the model. Stylistic variables alone are less informative.

## Quality-Aware Semantic Search

The retrieval pipeline is:

```text
User query
    ↓
MiniLM query embedding
    ↓
FAISS semantic retrieval
    ↓
Predicted helpfulness probability
    ↓
Quality-aware reranking
    ↓
Top relevant reviews
```

The final ranking score combines normalized semantic similarity and predicted helpfulness:

```text
final_score =
    (1 - quality_weight) × semantic_score
    + quality_weight × helpfulness_probability
```

By default, semantic relevance receives 75% of the weight and predicted review quality receives 25%.

## Repository Structure

```text
.
├── python/
│   ├── 01.py
│   ├── 02_build_dataset.py
│   ├── 03_build_model_dataset.py
│   ├── 04.py
│   ├── 05_revised.py
│   ├── 06.py
│   ├── 07_minilm_model.py
│   └── 08_build_semantic_search.py
├── results/
│   ├── ablation_test_comparison.csv
│   ├── column_summary.csv
│   ├── metadata_coefficients.csv
│   ├── minilm_model_metrics.csv
│   └── numeric_summary.csv
├── figures/
├── demo/
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Data Setup

Place the source review file at:

```text
data/raw/all_valid_reviews_read_from_json.csv
```

Large processed files, embeddings, trained models, and FAISS indices are excluded from version control.

## MiniLM Configuration

The scripts support either a local SentenceTransformer model or the Hugging Face model name.

To use a local model on Windows PowerShell:

```powershell
$env:MINILM_MODEL_PATH = "path\to\all-MiniLM-L6-v2"
```

To use a local model on Linux or macOS:

```bash
export MINILM_MODEL_PATH="/path/to/all-MiniLM-L6-v2"
```

When the environment variable is not supplied, the script can use:

```text
sentence-transformers/all-MiniLM-L6-v2
```

## Running the Pipeline

Run the scripts in numerical order:

```bash
python python/01.py
python python/02_build_dataset.py
python python/03_build_model_dataset.py
python python/04.py
python python/05_revised.py
python python/06.py
python python/07_minilm_model.py
python python/08_build_semantic_search.py
```

The MiniLM stage benefits substantially from a CUDA-capable GPU. The reported embeddings were generated with an NVIDIA RTX 3090.

## Example Queries

```text
Does the game have performance problems?
Is the combat repetitive?
Are the NPCs intelligent?
Is this game worth buying?
```

A terminal demonstration can be added to `demo/semantic_search_demo.png`.

## Main Findings

- Metadata is highly predictive of review helpfulness.
- Review length is the strongest metadata signal.
- Combining TF-IDF and metadata produces the best test PR-AUC.
- MiniLM alone does not outperform TF-IDF, but MiniLM plus metadata is competitive.
- Helpfulness prediction can be used to improve semantic retrieval through quality-aware reranking.

## Limitations

- Helpful-vote counts depend on review exposure and game popularity.
- The label is a relative within-game definition rather than a universal measure of review quality.
- The evaluation uses historical observational data and does not establish causality.
- Full data and model artifacts are excluded because of repository size.

## Technologies

Python, pandas, NumPy, scikit-learn, TF-IDF, Logistic Regression, SentenceTransformers, MiniLM, PyTorch, and FAISS.
