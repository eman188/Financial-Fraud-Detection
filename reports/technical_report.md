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

A fixed seed (42) creates stratified 64% fit / 16% validation / 20% holdout partitions: fit 61,223 records (123 fraud), validation 15,306 (31), test 19,133 (39). Imputation, robust scaling, and one-hot encoding are in each scikit-learn Pipeline; they are fit within training data/folds only. Four randomized RF settings use three-fold stratified CV on fit data only. Feature ranking is fit-only. Model/threshold decisions use validation, and the final holdout is evaluated once after refitting on fit+validation. The split is random, not future-time based.

## 4. Models and validation results

A prior-only DummyClassifier is the baseline; it predicts no fraud at threshold 0.50 and has AP ≈ 0.002. Five course-listed classifiers were compared. KNN was fit on a stratified 12,000-row fit sample to keep distance computation tractable; remaining models used the full fit partition. Hard-label metrics below use threshold 0.50, while AP and ROC-AUC use continuous scores.

| Model                  | Precision | Recall |    F1 |    AP | ROC-AUC |     TN / FP / FN / TP |
| ---------------------- | --------: | -----: | ----: | ----: | ------: | --------------------: |
| Dummy (prior baseline) |     0.000 |  0.000 | 0.000 | 0.002 |   0.500 |   15,275 / 0 / 31 / 0 |
| Logistic Regression    |     0.279 |  1.000 | 0.437 | 0.579 |   0.999 |  15,195 / 80 / 0 / 31 |
| Decision Tree          |     0.707 |  0.935 | 0.806 | 0.936 |   0.968 |  15,263 / 12 / 2 / 29 |
| Random Forest          |     0.659 |  0.935 | 0.773 | 0.922 |   1.000 |  15,260 / 15 / 2 / 29 |
| K-Nearest Neighbors    |     0.893 |  0.806 | 0.847 | 0.896 |   0.984 |   15,272 / 3 / 6 / 25 |
| Gaussian Naive Bayes   |     0.004 |  1.000 | 0.008 | 0.009 |   0.889 | 7,109 / 8166 / 0 / 31 |

![Validation model comparison](figures/model_comparison.png)

Gaussian Naive Bayes is a poor model here (many false positives); Logistic Regression reaches full validation recall but at materially lower precision. High ROC-AUC under severe imbalance is not sufficient by itself; AP, precision/recall, F1, and error counts are also considered.

## 5. Controlled experiments

### Feature subset

Random Forest impurity importance from fit data ranks the top eight raw predictors. The comparison uses validation at threshold 0.50:

| RF feature set           |    AP |    F1 | FP / FN |
| ------------------------ | ----: | ----: | ------: |
| RF (all 12 features)     | 0.974 | 0.915 |   1 / 4 |
| RF (selected 8 features) | 0.922 | 0.773 |  15 / 2 |

The compact subset reduces inputs but does not improve these observed validation scores. It is a required experiment, not a claimed improvement. Impurity feature importance is not causal and may favor particular variable types.

### Scaling for KNN

A stratified 8,000-row fit sample and 5,000-row validation sample were used. AP was 0.8666 and F1 was 0.9000 both with raw and RobustScaler-transformed numeric features. This sample has only ten frauds; the result provides weak evidence of no material performance change. Amount and Value are strongly correlated and dominate Euclidean distance, which helps explain why scaling did not alter the rounded result here.

### Underfit/overfit and tuning

Decision tree depth 1 yields train/validation F1 of 0.177/0.182 (underfit); depth 5 yields 0.369/0.345; unrestricted yields 0.794/0.778 and shows a larger train–validation gap. The evidence indicates underfitting and a variance tendency, but not severe overfit in this run. The randomized RF CV search selected `{"classifier__n_estimators": 150, "classifier__min_samples_leaf": 4, "classifier__max_features": 0.5, "classifier__max_depth": 30}` with mean 3-fold AP 0.893.

The NumPy KNN implementation matched scikit-learn's predictions on 100/100 validation examples using identical preprocessed arrays and k=5.

## 6. Threshold and final holdout

Validation threshold grid minimizes FP + 10×FN and selected **0.70**. The score itself is not calibrated. On the single untouched holdout, precision=0.761, recall=0.897, F1=0.824, average precision=0.936, ROC-AUC=0.987. Confusion matrix in TN, FP, FN, TP order is 19,083, 11, 4, 35. There are 39 positive cases, so each missed/caught case changes recall by about 2.6 percentage points. The error rates are uncertain.

![Untouched holdout confusion matrix](figures/holdout_confusion_matrix.png)

The 4 false negatives are missed fraud cases; 11 false positives consume review capacity. This tradeoff should be revisited with actual analyst costs and a newer time-separated evaluation. No individual transaction details are reproduced in this report.

## 7. Robustness and application

The fixed tuned model and threshold were tested on altered copies of validation data; they were not used to refit or tune the model.

| Validation condition  | Precision | Recall |    AP | FP / FN |
| --------------------- | --------: | -----: | ----: | ------: |
| Clean validation      |     0.879 |  0.935 | 0.955 |   4 / 2 |
| 10% missing values    |     0.870 |  0.645 | 0.808 |  3 / 11 |
| 10%-SD numeric noise  |     0.923 |  0.774 | 0.867 |   2 / 7 |
| Amount and Value ×1.5 |     0.619 |  0.839 | 0.684 |  16 / 5 |

![Validation robustness comparisons](figures/robustness.png)

The Streamlit app accepts a single transaction with free-text categories or a CSV of up to 100,000 rows. It scores each row, preserves extra columns in the download, and ignores them for modeling. Scores are uncalibrated; flagged rows are for human review only. Missingness, noise, and amount/value shifts are diagnostic perturbations, not proof of production robustness.

## 8. Limitations, reproducibility, and disclosure

This is a historical dataset with 193 positives and a random stratified test split. It does not guarantee current fraud detection, temporal generalization, probability calibration, financial benefit, or fairness across user groups. The transaction context is incomplete and the assumed 10:1 cost ratio is not empirically validated. Operational deployment would require newer time-based data, calibration study, drift monitoring, subgroup error review, and human appeal/review safeguards.

Reproduce locally (keep the licensed data file private): `python -m src.run_experiments --data data/training.csv`. Tests: `python -m unittest discover -s tests -v`. App: `python -m streamlit run app/streamlit_app.py`. Requirements and the fixed seed are in `requirements.txt` and the runner. Experiment results are in `reports/experiment_results.json`, plots in `reports/figures/`, and unsuccessful trials in `reports/experiment_log.md`.

**AI assistance disclosure:** Generative AI assisted with code organization, debugging, documentation, report drafting, and the interface. The experiments were executed locally; students must inspect, reproduce, explain, and defend the implementation themselves. **Individual contributions:**
Student 1 (eman thaher): Data understanding, preprocessing, application, and report preparation.
Student 2 (thekra khlaif): Experiments, evaluation, preprocessing, and model implementation.

**Dataset reference:** Zindi, Xente Fraud Detection Challenge, https://zindi.africa/competitions/xente-fraud-detection-challenge/data. See the source terms and private-data warning in `data/data_dictionary.md` and `README.md`.
