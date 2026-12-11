# Financial Fraud Detection — Technical Report

**Course:** Data Mining & Machine Learning · **Institution:** An-Najah National University, Computer Engineering  
**Students:** Eman Thaher (12326019); Thekra Khlaif (12324526) · **Date:** 11 December 2026

## 1. Problem and decision

The intended user is a fraud analyst. The system ranks transactions for human review; it does not automatically block or decline them. A false negative can leave a fraudulent transaction undetected, while a false positive creates an unnecessary review and may burden a legitimate customer. Threshold selection assumes one missed fraud costs ten manual reviews (FN:FP = 10:1); this is a stated design assumption, not a measured financial valuation.

## 2. Dataset and audit

The official [Zindi Xente Fraud Detection Challenge](https://zindi.africa/competitions/xente-fraud-detection-challenge/data) describes historical transactions from an e-commerce and financial-services platform in Uganda. The local snapshot contains **95,662 rows and 16 columns**, with **193 frauds (0.202%)**. Its observed dates are 15 Nov 2018–13 Feb 2019. Zindi's rules prohibit publishing or redistributing competition data; the original file must remain private. Field definitions and the local snapshot caveat are in [`data/data_dictionary.md`](../data/data_dictionary.md).

Audit: no missing values, duplicate rows, or duplicate TransactionId values; CurrencyCode and CountryCode are constant. IQR flags identify 24,441 Amount values (25.55%) and 9,021 Value values (9.43%). They were retained because large monetary values may be legitimate and RobustScaler was evaluated. Amount and Value correlate at about 0.9897, with 2.681% not equal to the absolute-amount relation. The derived mismatch feature in the exploratory notebook was omitted from final predictors to avoid a source-specific artifact.

## 3. Features and leakage controls

The target is `FraudResult` (1 fraud, 0 non-fraud). Twelve inputs are used: numeric `Amount`, `Value`, `Hour`, `DayOfWeek`, `DayOfMonth`, `Month`, `IsWeekend`; categorical `ProviderId`, `ProductId`, `ProductCategory`, `ChannelId`, `PricingStrategy`. Time is derived from transaction start time in UTC. Transaction, batch, account, subscription, and customer identifiers, the target, and constant location/currency columns are excluded.

A fixed seed (42) creates stratified 64% fit / 16% validation / 20% holdout partitions: fit 61,223 records (123 fraud), validation 15,306 (31), holdout 19,133 (39). Imputation, scaling, and one-hot encoding are inside each scikit-learn Pipeline and fit within training data/folds only. Four randomized RF settings use three-fold stratified CV on fit data only. Feature ranking is fit-only. Model/threshold decisions use validation; the 12-feature model is refit on fit+validation. The holdout was previously examined for the 8-feature finalist, so its new score is a repeat estimate rather than a pristine independent test. The split is random, not future-time based.

## 4. Models and validation results

A prior-only DummyClassifier is the baseline; it predicts no fraud at threshold 0.50 and has AP ≈ 0.002. Five course-listed classifiers were compared. KNN was fit on a stratified 12,000-row fit sample to keep distance computation tractable; remaining models used the full fit partition. Hard-label metrics below use threshold 0.50, while AP and ROC-AUC use continuous scores.

| Model                  | Precision | Recall |    F1 |    AP | ROC-AUC |     TN / FP / FN / TP |
| ---------------------- | --------: | -----: | ----: | ----: | ------: | --------------------: |
| Dummy (prior baseline) |     0.000 |  0.000 | 0.000 | 0.002 |   0.500 |   15,275 / 0 / 31 / 0 |
| Logistic Regression    |     0.292 |  1.000 | 0.453 | 0.575 |   0.999 |  15,200 / 75 / 0 / 31 |
| Decision Tree          |     0.857 |  0.968 | 0.909 | 0.922 |   0.984 | 15,270 / 5 / 1 / 30 |
| Random Forest (12)     |     0.964 |  0.871 | 0.915 | 0.974 |   1.000 | 15,274 / 1 / 4 / 27 |
| K-Nearest Neighbors    |     0.885 |  0.742 | 0.807 | 0.892 |   0.984 | 15,272 / 3 / 8 / 23 |
| Gaussian Naive Bayes   |     0.004 |  1.000 | 0.008 | 0.009 |   0.889 | 7,109 / 8,166 / 0 / 31 |

![Validation model comparison](figures/model_comparison.png)

Gaussian Naive Bayes is a poor model here (many false positives); Logistic Regression reaches full validation recall but at materially lower precision. High ROC-AUC under severe imbalance is not sufficient by itself; AP, precision/recall, F1, and error counts are also considered.

## 5. Controlled experiments

### Feature subset

Random Forest impurity importance from fit data ranks the top eight raw predictors. The comparison uses validation at threshold 0.50:

| RF feature set           |    AP |    F1 | FP / FN |
| ------------------------ | ----: | ----: | ------: |
| RF (all 12 features)     | 0.974 | 0.915 |   1 / 4 |
| RF (selected 8 features) | 0.922 | 0.773 |  15 / 2 |

The compact subset uses fewer inputs but performs worse on validation. Since this difference is substantial, the 12-feature model is used for final training; the 8-feature model is retained only for the required comparison. Impurity importance is not causal and may favor some variable types.

### Scaling for KNN

A stratified 8,000-row fit sample and 5,000-row validation sample were used. With all 12 inputs, RobustScaler increased KNN average precision from 0.8523 to 0.8666; F1 remained 0.9000 at threshold 0.50. The validation subsample had ten frauds, so this difference should be interpreted cautiously.

### Underfit/overfit and tuning

Decision tree depth 1 yields train/validation F1 of 0.177/0.182 (underfit); depth 5 yields 0.462/0.444; unrestricted yields 0.984/0.885, showing a clear train–validation gap. The randomized RF CV search on all 12 features selected `{"classifier__n_estimators": 100, "classifier__min_samples_leaf": 1, "classifier__max_features": 0.5, "classifier__max_depth": 30}` with mean 3-fold AP 0.895.

The NumPy KNN implementation matched scikit-learn's predictions on 100/100 validation examples using identical preprocessed arrays and k=5.

## 6. Threshold and final holdout

Validation threshold grid minimizes FP + 10×FN and selected **0.30**. On validation, precision=0.938, recall=0.968, F1=0.952, with 2 FP and 1 FN. The score is not calibrated. On the 12-feature model's holdout pass, precision=0.818, recall=0.923, F1=0.867, average precision=0.941, and ROC-AUC=0.987. Confusion matrix (TN, FP, FN, TP): 19,086, 8, 3, 36. The holdout contains 39 frauds. It was previously scored for the 8-feature candidate, so this second result is not a pristine independent test estimate.

![12-feature model holdout confusion matrix](figures/holdout_confusion_matrix.png)

The 3 false negatives represent missed fraud cases; 8 false positives consume review capacity. One threshold error can have real cost; the assumed 10:1 ratio should be checked with analysts. A newer time-separated test is needed for an unbiased generalization estimate. No individual transaction details are reproduced.

## 7. Robustness and application

The fixed tuned model and threshold were tested on altered copies of validation data; they were not used to refit or tune the model.

| Validation condition  | Precision | Recall |    AP | FP / FN |
| --------------------- | --------: | -----: | ----: | ------: |
| Clean validation      |     0.938 |  0.968 | 0.961 |   2 / 1 |
| 10% missing values    |     0.929 |  0.839 | 0.908 |   2 / 5 |
| 10%-SD numeric noise  |     0.903 |  0.903 | 0.949 |   3 / 3 |
| Amount and Value ×1.5 |     0.636 |  0.903 | 0.745 |  16 / 3 |

![Validation robustness comparisons](figures/robustness.png)

The Streamlit app accepts a single transaction with free-text categories or a CSV of up to 100,000 rows. It scores each row, preserves extra columns in the download, and ignores them for modeling. Scores are uncalibrated; flagged rows are for human review only. Missingness, noise, and amount/value shifts are diagnostic perturbations, not proof of production robustness.

## 8. Limitations, reproducibility, and disclosure

This is a historical dataset with 193 positives and a random stratified split. The holdout was examined for both the 8-feature and revised 12-feature candidate, so the latter score is not a pristine independent estimate. Results do not establish current fraud detection, temporal generalization, probability calibration, financial benefit, or fairness across user groups. The transaction context is incomplete and the assumed 10:1 cost ratio is not empirically validated. A newer time-based test, calibration study, drift monitoring, subgroup error review, and human appeal/review safeguards would be needed before operational use.

Reproduce locally (keep the licensed data file private): `python -m src.run_experiments --data data/training.csv`. Tests: `python -m unittest discover -s tests -v`. App: `python -m streamlit run app/streamlit_app.py`. Requirements and the fixed seed are in `requirements.txt` and the runner. Experiment results are in `reports/experiment_results.json`, plots in `reports/figures/`, and unsuccessful trials in `reports/experiment_log.md`.

**AI assistance disclosure:** Generative AI assisted with code organization, debugging, documentation, report drafting, and the interface. The experiments were executed locally; students must inspect, reproduce, explain, and defend the implementation themselves. **Individual contributions:**
Student 1 (eman thaher): Data understanding, preprocessing, application, and report preparation.
Student 2 (thekra khlaif): Experiments, evaluation, preprocessing, and model implementation.

**Dataset reference:** Zindi, Xente Fraud Detection Challenge, https://zindi.africa/competitions/xente-fraud-detection-challenge/data. See the source terms and private-data warning in `data/data_dictionary.md` and `README.md`.
