# Financial Fraud Detection — Decision Support System

Course project for **Data Mining & Machine Learning**. This repository contains a reproducible binary classifier and a Streamlit app for scoring one transaction or a user-supplied CSV.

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

The experiment runner writes `reports/experiment_results.json` and report figures. It saves the fitted model only under the ignored `models/` directory. The app asks for a local training run if the model artifact is absent. Do not upload the CSV or serialized model.

## Reproducibility and validation

- Fixed seed: `42`.
- Split: stratified 64% fit / 16% validation / 20% final holdout. Preprocessing is in each scikit-learn Pipeline, so imputers, scalers, and encoders are fit on each training fold only.
- Model selection and threshold selection use fit/validation partitions. The 12-feature finalist is refit on fit + validation; the 20% holdout was previously reported for the 8-feature candidate, so the revised holdout score is not a pristine independent test.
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
- `app/streamlit_app.py`: single-entry and batch-CSV prediction interface.
- `reports/technical_report.docx` (submission copy) and `reports/technical_report.md` (editable text).
- `reports/experiment_log.md`, `reports/experiment_results.json`, audit notes, and figures. The report includes the AI-use disclosure and student contribution statement.
