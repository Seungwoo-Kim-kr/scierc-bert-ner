# Scientific Entity Recognition & Knowledge Graph Construction

> **UTS AI Capstone Project — Assignment 3**  
> Named Entity Recognition on the SciERC corpus using Rule-based, BERT, and SciBERT models, followed by knowledge-graph construction from extracted entities and relations.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Pipeline Architecture](#pipeline-architecture)
3. [Dataset](#dataset)
4. [Models](#models)
5. [Results](#results)
6. [Label-wise Performance](#label-wise-performance)
7. [Error Analysis](#error-analysis)
8. [Knowledge Graph](#knowledge-graph)
9. [Project Structure](#project-structure)
10. [Usage](#usage)

---

## Project Overview

This project builds a **scientific NER prototype** that identifies six entity types in scientific abstracts and constructs a lightweight knowledge graph to support literature exploration.

**Entity types:** `Method` · `Task` · `Material` · `OtherScientificTerm` · `Generic` · `Metric`

Three approaches are compared:
| Model | Description |
|-------|-------------|
| **Rule-based** | Keyword matching baseline |
| **BERT** | `bert-base-uncased` fine-tuned on SciERC |
| **SciBERT** | `allenai/scibert_scivocab_uncased` fine-tuned on SciERC |

---

## Pipeline Architecture

![Pipeline](Sentence-level%20SciBERT%20token%20classification%20workflow.png)

The pipeline follows these stages:
1. **Data Loading** — SciERC JSON split into train / dev / test
2. **Span Detection & Overlap Resolution** — convert span annotations to BIO tags, resolve overlapping spans
3. **Tokenisation** — WordPiece tokenisation with label alignment
4. **Training** — fine-tune BERT / SciBERT with cosine-decay LR schedule
5. **Entity-level Evaluation** — exact span + label matching (Precision / Recall / F1)
6. **Knowledge Graph Construction** — build NetworkX graphs from predicted entities and gold relations

---

## Dataset

**SciERC** — scientific information extraction corpus (Luan et al., 2018)

| Split | Sentences | Entities (after overlap removal) |
|-------|-----------|----------------------------------|
| Train | 1,861 | 5,537 |
| Dev | 275 | 804 |
| Test | 551 | **1,665** |

![Entity Distribution](scierc_outputs/figures/figure_01_entity_distribution.png)

*Figure 1 — Entity type distribution across splits.*

### Overlap Resolution

| Split | Before | After | Removed |
|-------|--------|-------|---------|
| Train | 5,598 | 5,537 | 61 |
| Dev | 811 | 804 | 7 |
| Test | 1,685 | 1,665 | 20 |

---

## Models

### Training Configuration

| Hyperparameter | BERT | SciBERT |
|----------------|------|---------|
| Base checkpoint | `bert-base-uncased` | `allenai/scibert_scivocab_uncased` |
| Learning rate | 3e-5 | 2e-5 |
| Epochs | 5 | 5 |
| Batch size | 32 | 32 |
| LR schedule | Cosine | Cosine |
| Warmup ratio | 0.1 | 0.1 |
| Seed | 42 | 42 |

### Training Curves

| BERT | SciBERT |
|------|---------|
| ![BERT training](scierc_outputs/figures/figure_training_curve_bert.png) | ![SciBERT training](scierc_outputs/figures/figure_training_curve_scibert.png) |

---

## Results

Entity-level evaluation uses **exact span + label matching** (no partial credit).

| Model | Token F1 | Precision | Recall | Entity F1 | Gold | Pred | Correct |
|-------|----------|-----------|--------|-----------|------|------|---------|
| Rule-based | 0.000 | 0.0534 | 0.0210 | 0.0302 | 1,665 | 655 | 35 |
| **BERT** | 0.5421 | 0.5876 | 0.5820 | **0.5848** | 1,665 | 1,649 | 969 |
| **SciBERT** | 0.5260 | 0.5751 | 0.5724 | **0.5738** | 1,665 | 1,657 | 953 |

![Model Comparison](scierc_outputs/figures/figure_02_model_comparison.png)

*Figure 2 — Overall model performance (Token F1, Entity-level P / R / F1).*

**Key findings:**
- Both transformer models far outperform the rule-based baseline, confirming that contextual modelling is essential for scientific NER.
- BERT achieves marginally higher entity F1 (0.5848 vs 0.5738), suggesting that domain-specific pre-training alone does not guarantee improvement under the current prototype conditions.

---

## Label-wise Performance

![Label-wise F1](scierc_outputs/figures/figure_03_labelwise_f1.png)

*Figure 3 — Per-entity-type F1 for SciBERT, BERT, and Rule-based.*

### BERT — Label-wise Detail

| Entity Type | F1 | Precision | Recall | TP | FP | FN |
|-------------|-----|-----------|--------|----|----|----|
| Generic | 0.700 | 0.739 | 0.665 | 147 | 52 | 74 |
| Method | 0.699 | 0.671 | 0.731 | 271 | 133 | 100 |
| Material | 0.517 | 0.561 | 0.480 | 60 | 47 | 65 |
| OtherScientificTerm | 0.508 | 0.504 | 0.512 | 217 | 214 | 207 |
| Task | 0.500 | 0.471 | 0.532 | 115 | 129 | 101 |
| Metric | 0.360 | 0.593 | 0.258 | 16 | 11 | 46 |

### SciBERT — Label-wise Detail

| Entity Type | F1 | Precision | Recall | TP | FP | FN |
|-------------|-----|-----------|--------|----|----|----|
| Generic | 0.663 | 0.712 | 0.619 | 148 | 60 | 91 |
| Method | 0.693 | 0.668 | 0.719 | 277 | 138 | 108 |
| Material | 0.474 | 0.519 | 0.436 | 75 | 70 | 97 |
| OtherScientificTerm | 0.527 | 0.496 | 0.562 | 267 | 271 | 208 |
| Task | 0.526 | 0.499 | 0.557 | 159 | 160 | 126 |
| Metric | 0.341 | 0.474 | 0.268 | 27 | 30 | 74 |

---

## Error Analysis

SciBERT showed a lower overall error burden than BERT, with **532 FN and 524 FP**, compared with **696 FN and 680 FP** for BERT.

![Error Analysis](scierc_outputs/figures/figure_04_error_analysis.png)

*Figure 4 — False negatives and false positives by entity type.*

| Model | FN | FP | Wrong-type | Gold Total |
|-------|----|----|------------|------------|
| BERT | 696 | 680 | — | 1,665 |
| SciBERT | 532 | 524 | 180 | 1,665 |

![Confusion Matrix](scierc_outputs/figures/figure_05_confusion_matrix.png)

*Figure 5 — Span-level and normalised confusion matrices (BERT top, SciBERT bottom).*

---

## Knowledge Graph

Entities and gold relations are assembled into a **NetworkX** graph for each split.

| Split | Nodes | Edges |
|-------|-------|-------|
| Train | 3,997 | 3,171 |
| Test | 1,665 | 974 |
| Communities (test) | 1,367 | — |

**Relation type distribution (combined):**

| Relation | Count |
|----------|-------|
| USED-FOR | 1,690 |
| CONJUNCTION | 400 |
| EVALUATE-FOR | 313 |
| HYPONYM-OF | 298 |
| PART-OF | 179 |
| FEATURE-OF | 173 |
| COMPARE | 166 |

![KG Analysis](scierc_outputs/figures/figure_06_kg_analysis.png)

*Figure 6 — Knowledge graph structure and relation-type distribution.*

### Demo Graphs

Five demo sentences were run through the full pipeline. Below is a sample knowledge graph:

![Sample Knowledge Graph](scierc_outputs/graphs/figure_sample_knowledge_graph.png)

*Figure 7 — Sample knowledge graph extracted from a demo sentence.*

| Demo | Sentence (truncated) | Entities | Edges |
|------|----------------------|----------|-------|
| 01 | *novel neural network architecture for NER…* | 4 | 6 |
| 02 | *BERT fine-tuned with cross-entropy loss…* | 5 | 10 |
| 03 | *transformer encoder with multi-head attention…* | 5 | 10 |
| 04 | *SciBERT on scientific text…* | 6 | 15 |
| 05 | *evaluated using precision, recall, F1…* | 5 | 10 |

---

## Project Structure

```
.
├── FINAL_scierc_ner_EN.ipynb          # Main training & evaluation notebook
├── FINAL_scierc_ner_.ipynb            # Korean-annotated variant
├── FINAL_demo_ner.py                  # Demo inference script
├── Sentence-level SciBERT token classification workflow.png
├── data/
│   └── sciERC_processed/
│       └── processed_data/
│           └── json/
│               ├── train.json
│               ├── dev.json
│               └── test.json
└── scierc_outputs/
    ├── final_summary.json             # Full run summary (config + metrics)
    ├── label2id.json
    ├── figures/                       # All result figures (PNG)
    │   ├── figure_01_entity_distribution.png
    │   ├── figure_02_model_comparison.png
    │   ├── figure_03_labelwise_f1.png
    │   ├── figure_04_error_analysis.png
    │   ├── figure_05_confusion_matrix.png
    │   ├── figure_06_kg_analysis.png
    │   ├── figure_training_curve_bert.png
    │   └── figure_training_curve_scibert.png
    ├── graphs/                        # Demo knowledge graph PNGs
    ├── tables/                        # CSV result tables
    │   ├── table_01_dataset_summary.csv
    │   ├── table_02_overlap_summary.csv
    │   ├── table_03_model_metrics.csv
    │   ├── table_04_labelwise_scibert.csv
    │   ├── table_05_labelwise_bert.csv
    │   ├── table_06_error_summary.csv
    │   ├── table_07_graph_summary.csv
    │   ├── table_08_demo_entities.csv
    │   └── table_09_demo_summary.csv
    └── logs/
        └── run_log.txt
```

---

## Usage

### Requirements

```bash
pip install transformers datasets torch networkx matplotlib seaborn scikit-learn
```

### Run the Full Pipeline

Open `FINAL_scierc_ner_EN.ipynb` in Jupyter or Google Colab and run all cells sequentially. The notebook covers:

1. Data loading and BIO tagging  
2. Rule-based baseline evaluation  
3. Fine-tuning BERT (`bert-base-uncased`)  
4. Fine-tuning SciBERT (`allenai/scibert_scivocab_uncased`)  
5. Entity-level evaluation (exact match)  
6. Label-wise analysis and error analysis  
7. Knowledge graph construction and visualisation  

### Demo Inference

```bash
python FINAL_demo_ner.py
```

Runs five example sentences through the trained SciBERT model and outputs extracted entities + a knowledge graph PNG for each.

---

## References

- Luan et al. (2018). *Multi-Task Identification of Entities, Relations, and Coreference for Scientific Knowledge Graph Construction.* EMNLP.
- Devlin et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers.* NAACL.
- Beltagy et al. (2019). *SciBERT: A Pretrained Language Model for Scientific Text.* EMNLP.
