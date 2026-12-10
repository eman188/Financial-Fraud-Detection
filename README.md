# Financial Fraud Detection — Decision Support System

Course project for **Data Mining & Machine Learning**. This repository contains a reproducible, leakage-aware binary classifier and a Streamlit interface that flags transactions for human review.

## Dataset and source terms — read before pushing

The project uses the Xente Fraud Detection Challenge data. Official source: [Zindi challenge data page](https://zindi.africa/competitions/xente-fraud-detection-challenge/data). See [`data/data_dictionary.md`](data/data_dictionary.md) for field definitions, the observed local snapshot, and the feature/exclusion decisions.

**The original competition rules prohibit publishing or redistributing the data, including on public GitHub.** `data/training.csv` is ignored for future commits. It was already tracked in earlier repository history; removing it from the current tree does **not** erase the historical copy. Do not push this branch until the repository is private and its old Git history has been purged or otherwise handled under Zindi's terms. The raw dataset and locally trained model are intentionally excluded from new commits. Obtain/retain the data privately and only under the source terms.

## Local setup

Place the permitted training file at `data/training.csv` locally, then from the repository root:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m src.run_experiments --data data/training.csv
.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

On macOS/Linux, replace `.venv\Scripts\python.exe` with `.venv/bin/python`.

The experiment runner writes aggregate tables/plots and `reports/experiment_results.json`. It saves the fitted model only under the ignored `models/` directory. The app will ask for a local training run if that artifact is absent. Do not upload the CSV or serialized model.

## Reproducibility and validation

- Fixed seed: `42`.
- Split: stratified 64% fit / 16% validation / 20% final holdout. Preprocessing is in each scikit-learn Pipeline, so imputers, scalers, and encoders are fit on each training fold only.
- Model selection and threshold selection use only fit/validation partitions. The final holdout is evaluated once after refitting on fit + validation.
- Six baselines are reported: prior-only DummyClassifier and five course-listed classifiers (Logistic Regression, Decision Tree, Random Forest, KNN, Gaussian Naive Bayes).
- KNN scratch implementation is in `src/fraud_detection.py`; its predictions are compared with scikit-learn on identical preprocessed inputs.
- Test suite (standard library `unittest`, no extra test runner needed):

```bash
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The model score is **not calibrated** and is not a reliable probability. The app is a classroom human-review aid, not an automated block/decline system.

## Deliverables

- `src/`: shared feature engineering, preprocessing and experiments.
- `notebooks/01_data_understanding.ipynb`: exploratory notebook (historical experimentation; use the reproducible runner/report for final metrics).
- `app/streamlit_app.py`: unseen-input decision support interface.
- `reports/technical_report.docx` and `reports/technical_report.md`: final report and source.
- `reports/experiment_log.md`, aggregate results, CSV tables, and figures.
- `reports/ai_assistance_and_contributions.md`: disclosure and contribution template to complete before submission.
