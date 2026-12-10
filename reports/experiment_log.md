# Experiment Log

All reported values come from the reproducible run with seed 42 on the local Xente training snapshot (95,662 rows, 193 frauds). Split: 64% fit / 16% validation / 20% final holdout. The holdout was not used for model/feature/threshold selection and was evaluated once. Detailed outputs are in `experiment_results.json`, `model_comparison.csv`, `threshold_grid.csv`, and `robustness.csv`.

| Trial | Result | Interpretation / unsuccessful outcome |
|---|---|---|
| Prior-only baseline | Validation AP = 0.0020; fraud recall = 0 at threshold 0.50 | Predicts no fraud; unacceptable despite high accuracy under severe imbalance. |
| Logistic Regression | AP = 0.5791; recall = 1.00; precision = 0.2793 | High recall but 87 false positives on the validation partition at 0.50. |
| Decision Tree | AP = 0.9356; F1 = 0.8056 | Stronger precision-recall tradeoff than linear/logistic baseline. |
| Random Forest | AP = 0.9219; F1 = 0.7733 at default threshold | Strong ranking but its default 0.50 operating point was not the cost-selected point. |
| KNN | AP = 0.8965; F1 = 0.8475; trained on a stratified 12,000-row sample | Good result at default threshold; sample size is stated rather than implying a full-data fit. |
| Gaussian Naive Bayes | AP = 0.0091; 8,450 false positives at 0.50 | Poor fit to this feature distribution; retained and reported as an unsuccessful model trial. |
| All 12 vs selected 8 features (RF, validation) | AP 0.9744 vs 0.9219; F1 0.9153 vs 0.7733 at 0.50 | The compact subset reduced model complexity but lowered these validation scores; kept because the assignment requires the controlled comparison, not because it won. |
| KNN raw vs robust-scaled numeric variables | AP 0.8666 vs 0.8666; F1 0.9000 for both | No material change on this 5,000-row validation subsample. The two monetary variables are highly correlated and remain dominant; scaling should not be assumed to help without checking. |
| Tree depth 1 / 5 / unlimited | Validation F1 0.1818 / 0.3448 / 0.7778; training F1 0.1766 / 0.3688 / 0.7935 | Depth 1 underfits. The unrestricted tree has a larger train–validation gap, though the gap is modest rather than catastrophic. |
| RF hyperparameter search | 4 randomized candidates × 3 stratified folds; best CV AP = 0.8928 | Search was run on fit data only; selected 150 trees, max depth 30, min leaf 4, max-features 0.5. |
| Threshold selection | Threshold 0.70; validation FP=4, FN=2 under FP cost=1 and FN cost=10 | Threshold chosen using validation only from a fixed grid. Score remains uncalibrated. |
| Missingness / numeric noise / value shift | AP 0.8076 / 0.8671 / 0.6837, versus clean 0.9551 | Missing values and distribution shifts reduce reliability; large monetary shift notably increases false positives. |
| Scratch KNN vs sklearn | 100/100 test predictions matched (same preprocessing and inputs, k=5) | Correctness check passed on a transparent small sample; this is not a speed comparison. |
| Final holdout (one evaluation) | Precision 0.7609; recall 0.8974; F1 0.8235; AP 0.9358; ROC-AUC 0.9867; TN=19,083, FP=11, FN=4, TP=35 | Only 39 frauds are present in the holdout. Treat the estimate as uncertain and seek chronological external validation. |

## Failed and limited trials

- Naive Bayes and the prior-only baseline performed poorly for the intended fraud-review use; they are retained as comparison evidence, not hidden.
- The all-feature Random Forest scored higher on validation than the selected-eight model. The smaller subset is a controlled comparison, not a claim of improvement.
- Scaling changed the distance geometry but produced equal rounded F1/AP on this sampled comparison; the small validation fraud count (10) limits the strength of that conclusion.
- Stress tests used altered copies of validation data and a fixed model/threshold. They are diagnostic simulations, not proof of production robustness.
