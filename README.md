# Skin Cancer Classification with CNN & PSO (HAM10000)

Multi-class skin lesion classification on the **HAM10000** dataset (`hmnist_28_28_RGB.csv.zip` & `HAM10000_metadata.csv`) comparing a **Baseline CNN** against a **Particle Swarm Optimization (PSO) tuned CNN**.

## Overview

Skin cancer is one of the most common malignancies worldwide, and early automated screening from dermoscopic images can assist clinical decision-making. This repository classifies 7 diagnostic categories from the HAM10000 dataset:

| Label | Code | Description |
| :---: | :--- | :--- |
| 0 | `akiec` | Actinic keratoses and intraepithelial carcinoma |
| 1 | `bcc` | Basal cell carcinoma |
| 2 | `bkl` | Benign keratosis-like lesions |
| 3 | `df` | Dermatofibroma |
| 4 | `nv` | Melanocytic nevi |
| 5 | `vasc` | Vascular lesions |
| 6 | `mel` | Melanoma |

## Key Pipeline Highlights

- **Exploratory Data Analysis (EDA):** Class distribution, patient gender, age histogram, and lesion localization breakdown.
- **Leakage-Free Preprocessing:** Stratified `train / validation / test` split is performed *before* `RandomOverSampler` and Z-score normalization (`train_mean`, `train_std` computed strictly from `X_train`).
- **Baseline CNN:** 4-layer Conv2D + BatchNormalization + MaxPooling + Dropout architecture trained with `ModelCheckpoint` (`val_accuracy`) and `EarlyStopping`.
- **PSO Hyperparameter Optimization (`PySwarms`):** Searches optimal `(learning_rate, batch_size)` on the validation set (`X_val, y_val`) without touching `X_test`.
- **Evaluation:** Training/validation curves, Confusion Matrix, Accuracy, Macro F1-score, and per-class Precision/Recall/F1 (`classification_report`).

## Results

Evaluated on the held-out stratified test set (`n = 2,003` samples):

| Model | Hyperparameters | Test Accuracy | Macro F1 |
| :--- | :--- | :---: | :---: |
| **Baseline CNN** | `lr=0.001`, `batch_size=128` | 0.7209 | 0.5136 |
| **PSO-CNN** | `lr=0.000744`, `batch_size=123` (PSO best) | **0.7299** | **0.5761** |

PSO hyperparameter tuning improved Macro F1 by **+6.25 percentage points**, with notable gains on minority/high-risk classes such as `df` (F1: `0.19 → 0.48`), `bkl` (F1: `0.43 → 0.52`), and `mel` (Recall: `0.42 → 0.55`).

## Project Structure

```text
.
├── CNN_PSO_Skin_Cancer_Classification.ipynb   # Main cleaned & reproducible notebook
├── HAM10000_metadata.csv                      # Lesion & patient metadata
├── hmnist_28_28_RGB.csv.zip                   # 28x28x3 RGB pixel dataset
├── bakalimnolcak/                             # Sample images for inference testing
├── requirements.txt                           # Python dependencies
├── .gitignore
└── README.md
```

## Setup & Usage

1. **Clone the repository and create a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the notebook:**
   Open `CNN_PSO_Skin_Cancer_Classification.ipynb` in Jupyter / VS Code and run all cells sequentially.

> **Note:** If you prefer not to commit large dataset archives to GitHub, add `*.csv.zip` to `.gitignore` and download the dataset from [Kaggle — Skin Cancer MNIST: HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000).
