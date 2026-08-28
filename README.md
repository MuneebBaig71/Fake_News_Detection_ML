# Fake News Detection — ML

Classical ML pipeline for fake news detection: linguistic + TF-IDF feature engineering, five base models, and a stacked meta-learning ensemble (Custom Advanced Hybrid) plus Dempster-Shafer probability fusion, benchmarked against the TI-CNN baseline (Yang et al., 2018, arXiv:1806.00749).

## Notebooks

- `notebooks/01_dataset_creation.ipynb` — builds `ticnn_dataset.csv` from the raw TI-CNN text data.
- `notebooks/02_pipeline_and_models.ipynb` — full pipeline: linguistic + TF-IDF feature extraction, five base models (Logistic Regression, KNN, Decision Tree, Random Forest, XGBoost), Voting Ensemble, Dempster-Shafer Hybrid, and the Custom Advanced Hybrid (7 base learners + 23 meta-features + XGBoost meta-learner, trained with out-of-fold predictions).

Both notebooks expect `train.csv` / `val.csv` / `test.csv` (or the equivalent split of `ticnn_dataset.csv`) in the working directory; raw data isn't included in this repo (see `.gitignore`).

## Setup

```bash
pip install -r requirements.txt
```

## Known issue

`01_dataset_creation.ipynb` calls `df.drop_duplicates()` without reassigning the result, so the deduplication step is a no-op. This produced duplicate rows within the training set and some overlap between train/val/test after splitting. Not yet fixed — flagging here so it isn't missed if this pipeline is reused or extended.
