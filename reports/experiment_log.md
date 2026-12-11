# Experiment Log

Results come from seed 42 on the local Xente snapshot (95,662 rows, 193 frauds), split 64% fit / 16% validation / 20% holdout. The holdout was first evaluated for the 8-feature finalist; after validation favored 12 features, the same holdout was scored again. The revised holdout numbers are reported for transparency but are not an independent untouched estimate. Full outputs are in `experiment_results.json`, the comparison CSVs, and figures.

| Trial | Result | Interpretation / unsuccessful outcome |
|---|---|---|
| Prior-only baseline | Validation AP = 0.0020; fraud recall = 0 at threshold 0.50 | Predicts no fraud; unacceptable despite high accuracy under severe imbalance. |
| Logistic Regression | AP = 0.5749; recall = 1.00; precision = 0.2925 | High recall but 75 false positives on validation at 0.50. |
| Decision Tree | AP = 0.9218; F1 = 0.9091 | Strong validation result at threshold 0.50. |
| Random Forest (all 12 inputs) | AP = 0.9744; F1 = 0.9153 at 0.50 | Best validation ranking score; this is the model family/features taken forward. |
| KNN | AP = 0.8925; F1 = 0.8070; trained on a stratified 12,000-row sample | Good comparison; trained on a subset for feasible distance computation. |
| Gaussian Naive Bayes | AP = 0.0091; 8,166 false positives at 0.50 | Poor fit to this feature distribution; retained as an unsuccessful comparison. |
| All 12 vs selected 8 features (RF, validation) | AP 0.9744 vs 0.9219; F1 0.9153 vs 0.7733 at 0.50 | The compact subset reduced model complexity but lowered these validation scores; kept because the assignment requires the controlled comparison, not because it won. |
| KNN raw vs robust-scaled numeric variables | AP 0.8523 vs 0.8666; F1 0.9000 for both | Scaling slightly improved ranking AP on the 5,000-row validation sample; F1 was unchanged. |
| Tree depth 1 / 5 / unlimited | Validation F1 0.1818 / 0.4444 / 0.8852; training F1 0.1766 / 0.4624 / 0.9840 | Depth 1 underfits. The unrestricted tree shows a clear train–validation gap. |
| RF hyperparameter search | 4 randomized candidates × 3 stratified folds; best CV AP = 0.8954 | Fit-only search selected 100 trees, max depth 30, min leaf 1, and max-features 0.5. |
| Threshold selection | Threshold 0.30; validation precision=0.9375, recall=0.9677, F1=0.9524; FP=2, FN=1 | Chosen using validation only with FP cost=1 and FN cost=10; score remains uncalibrated. |
| Missingness / numeric noise / value shift | AP 0.9081 / 0.9491 / 0.7446, versus clean 0.9613 | The 1.5× monetary shift caused the largest drop in ranking performance. |
| Scratch KNN vs sklearn | 100/100 predictions matched (same preprocessing and inputs, k=5) | Correctness check passed on a 100-row validation sample; this is not a speed comparison. |
| Revised 12-feature holdout evaluation | Precision 0.8182; recall 0.9231; F1 0.8675; AP 0.9408; ROC-AUC 0.9870; TN=19,086, FP=8, FN=3, TP=36 | The same holdout was previously evaluated for the 8-feature candidate. Report this as a repeat estimate, not an untouched independent test. |

## Failed and limited trials

- Naive Bayes and the prior-only baseline performed poorly for the intended fraud-review use; they are retained as comparison evidence, not hidden.
- The all-feature Random Forest scored higher on validation than the selected-eight model. The smaller subset is a controlled comparison, not a claim of improvement.
- Scaling kept F1 at 0.9000 and raised AP from 0.8523 to 0.8666 on a validation subsample with only ten frauds; the difference is small and uncertain.
- Stress tests used altered copies of validation data and a fixed model/threshold. They are diagnostic simulations, not proof of production robustness.
