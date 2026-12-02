# Sepsis Early Warning in ICUs

> We hybridize a clinical warning score with an XGBoost/LSTM stacked ensemble and fine-tune it using Optuna to predict sepsis 6 hours early in ICU patients.

**Research prototype — not for clinical use.**

## Overview

Sepsis kills fast, and rule-based scores such as SIRS often alert late. This project watches ICU patients' vitals and labs hour by hour and predicts sepsis about 6 hours before onset.

- **Hybrid 1 (feature hybrid):** SIRS and qSOFA scores fed into XGBoost alongside the engineered vitals.
- **Hybrid 2 (stacking ensemble):** XGBoost, Random Forest and an LSTM each predict a probability; a Logistic Regression meta-model combines them (trained on out-of-fold predictions).
- **Fine-tuning:** Optuna hyperparameter search (optimising validation AUPRC), then decision-threshold tuning on the validation set.
- **Big data:** PySpark for loading and feature engineering on 1.5M hourly rows.
- **Explainability:** SHAP. **Demo:** Streamlit app.

## Dataset

[PhysioNet/Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/) — 40,302 ICU patients from two hospital systems, 1,550,940 hourly rows, about 1.8% positive. Raw data is **not** included in this repo; download `training_setA` and `training_setB` from PhysioNet.

## Repository structure

```
app/            Streamlit demo (app.py) and demo data
data/           Raw and processed data (git-ignored)
docs/           Data dictionary
hardware/wokwi/ Optional ESP32 bedside-monitor simulation
models/         Saved models
notebooks/      EDA, preprocessing, modelling, tuning, evaluation
outputs/        Predictions
reports/        Figures, results tables, final report and slides
src/            Training, evaluation and data-preparation code
```

## Team

| Person | Stage | Steps |
|---|---|---|
| Person 1 | Data and features: Spark preprocessing, SIRS/qSOFA, patient split | 1–5 |
| Person 2 | Modelling and hybridization: baselines, LSTM, stacking | 6–11 |
| Person 3 | Optuna tuning, evaluation, SHAP, Streamlit demo, report | 12–16 |

## Setup

```bash
pip install -r requirements.txt
```

Seed 42 is used everywhere. The train/validation/test split (70/15/15, by patient) is fixed in `split.csv`.

## Running the demo

Locally, from the repository root:

```bash
python -m src.prepare_demo_data
streamlit run app/app.py
```

In Google Colab, run the "Demo app" cell of the notebook. It starts Streamlit and prints a public `https://….trycloudflare.com` link.

## Results (test set)

<!-- Fill in from the final evaluation -->

| Model | AUROC | AUPRC | Recall | Precision | F1 |
|---|---|---|---|---|---|
| Clinical score (SIRS ≥ 2) | | | | | |
| Logistic Regression | | | | | |
| Random Forest | | | | | |
| XGBoost | | | | | |
| LSTM/GRU | | | | | |
| Hybrid 1: XGBoost + clinical features | | | | | |
| Hybrid 2: Stacking ensemble | | | | | |
| Hybrid 2 + Optuna fine-tuned | | | | | |

Alert threshold: `____` (tuned on the validation set).
Average early-detection time vs SIRS: `____` hours.

## Limitations

- Data comes from only two hospital systems, so results may not generalize.
- Missing values were forward-filled and median-imputed, which adds uncertainty.
- qSOFA uses only respiratory rate and systolic BP; mental status is not in the dataset.
- Research prototype, not approved for clinical use.

## Optional: hardware demo

`hardware/wokwi/` contains an ESP32 bedside-monitor simulation for [Wokwi](https://wokwi.com). It uses a simplified hand-tuned risk score, not the trained model.
