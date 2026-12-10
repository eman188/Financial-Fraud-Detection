# Contributions and AI Assistance — Complete Before Submission

## Individual contributions (student-verified)

Do not submit placeholders. Replace this section with actual names and work split, consistent with the course's team policy.

| Student | Verified contribution | Work independently completed / can explain in defense |
|---|---|---|
| [Student 1 full name and ID] | [e.g., data audit, feature engineering, experiments, app, report; list only work actually completed] | [specific functions, decisions, experiments] |
| [Student 2 full name and ID, if applicable] | [actual contribution or delete this row] | [specific functions, decisions, experiments] |

## AI-assistance disclosure

Generative AI was used to assist with code organization, debugging, documentation, experiment-report drafting, and the Streamlit interface. The experiment runner was executed locally against the supplied dataset, and the metrics in the report were read from its generated output. The student(s) must review every file, rerun the workflow, understand the split/model/threshold decisions, and revise this disclosure if the actual use differs. AI output is not a substitute for individual understanding or the practical defense.

## Defense preparation checklist

- [ ] Explain why accuracy is misleading at a 0.20% fraud rate.
- [ ] Trace `TransactionStartTime` through feature generation and the trained pipeline.
- [ ] Explain why identifier fields and the target are excluded.
- [ ] Change K, tree depth, a feature, or the threshold; rerun and explain the observed change.
- [ ] Explain the 0.70 threshold and the 10:1 false-negative/false-positive cost assumption.
- [ ] Explain the limited evidence from only 39 frauds in the final holdout.
- [ ] Reproduce results with seed 42 and explain the Streamlit score is not calibrated.
- [ ] Ensure repository/data sharing complies with Zindi terms and instructor policy.
