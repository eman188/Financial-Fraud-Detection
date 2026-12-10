"""Build the 8-section course report from the verified experiment JSON."""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "reports" / "experiment_results.json"
DOCX_PATH = ROOT / "reports" / "technical_report.docx"
MARKDOWN_PATH = ROOT / "reports" / "technical_report.md"


def fmt(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def set_cell_shading(cell, fill):
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=55, start=70, bottom=55, end=70):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def add_page_number(paragraph):
    run = paragraph.add_run("Page ")
    run.font.size = Pt(8)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    paragraph._p.append(field)


def format_document(doc):
    section = doc.sections[0]
    section.top_margin = Inches(0.52)
    section.bottom_margin = Inches(0.52)
    section.left_margin = Inches(0.62)
    section.right_margin = Inches(0.62)
    normal = doc.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(8.5)
    normal.paragraph_format.space_after = Pt(3)
    normal.paragraph_format.line_spacing = 1.02
    for name, size, color in [("Title", 25, "153B5B"), ("Heading 1", 15, "153B5B"), ("Heading 2", 10.5, "167D9A")]:
        style = doc.styles[name]
        style.font.name = "Arial"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(4)
        style.paragraph_format.space_after = Pt(4)

    header = section.header.paragraphs[0]
    header.text = "AN-NAJAH NATIONAL UNIVERSITY  |  COMPUTER ENGINEERING  |  DATA MINING & MACHINE LEARNING"
    header.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in header.runs:
        run.font.name = "Arial"
        run.font.size = Pt(7)
        run.font.color.rgb = RGBColor(90, 100, 110)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run("Financial Fraud Decision Support  •  ")
    add_page_number(footer)


def add_text(doc, text, *, bold_prefix=None):
    para = doc.add_paragraph()
    if bold_prefix and text.startswith(bold_prefix):
        para.add_run(bold_prefix).bold = True
        para.add_run(text[len(bold_prefix):])
    else:
        para.add_run(text)
    return para


def add_bullets(doc, items):
    for item in items:
        para = doc.add_paragraph(style="List Bullet")
        para.paragraph_format.space_after = Pt(1)
        para.add_run(item)


def add_table(doc, headers, rows, *, font_size=7.5):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for idx, value in enumerate(headers):
        cell = table.rows[0].cells[idx]
        cell.text = str(value)
        set_cell_shading(cell, "DCEAF2")
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = str(value)
    for row_index, row in enumerate(table.rows):
        for cell in row.cells:
            set_cell_margins(cell)
            for para in cell.paragraphs:
                para.paragraph_format.space_after = Pt(0)
                para.paragraph_format.line_spacing = 1.0
                for run in para.runs:
                    run.font.name = "Arial"
                    run.font.size = Pt(font_size)
                    if row_index == 0:
                        run.bold = True
    return table


def build_docx(d):
    doc = Document()
    format_document(doc)
    dataset = d["dataset"]
    test = d["untouched_test"]

    # 1 — decision and executive summary
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_before = Pt(32)
    title.paragraph_format.space_after = Pt(6)
    run = title.add_run("Financial Fraud Detection\nDecision Support System")
    run.bold = True
    run.font.name = "Arial"
    run.font.size = Pt(25)
    run.font.color.rgb = RGBColor(21, 59, 91)
    subtitle = doc.add_paragraph("Semester Project | Data Mining & Machine Learning")
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.runs[0].font.size = Pt(13)
    subtitle.runs[0].font.color.rgb = RGBColor(22, 125, 154)
    author = doc.add_paragraph("Student(s): [Enter verified name(s) and ID(s)]   |   Report: 11 December 2026")
    author.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_heading("Executive summary", level=1)
    add_text(doc, "This project builds a reproducible transaction-level fraud classifier and a small Streamlit interface that routes high-scoring transactions to human review. It is not designed to block transactions automatically. The primary decision is whether a transaction should be escalated for review, balancing missed fraud against the cost of reviewing a legitimate transaction.")
    add_text(doc, f"The local Xente training snapshot contains {dataset['rows']:,} rows, {dataset['fraud_cases']} fraud labels ({dataset['fraud_rate']*100:.3f}%), and {dataset['input_features']} engineered inputs. Because the event rate is only about 0.20%, accuracy is not a useful headline metric. A fixed threshold of {test['threshold']:.2f}, selected on validation data under a 10:1 false-negative/false-positive cost assumption, produced final holdout precision {test['precision']:.3f}, recall {test['recall']:.3f}, F1 {test['f1']:.3f}, average precision {test['average_precision']:.3f}, and ROC-AUC {test['roc_auc']:.3f}.")
    add_table(doc, ["Holdout result", "Value"], [
        ("Actual fraud caught", f"{test['tp']} / {test['tp'] + test['fn']}"),
        ("Missed fraud / false alarms", f"{test['fn']} / {test['fp']}"),
        ("True negatives", f"{test['tn']:,}"),
        ("Holdout evaluated", "Once, after threshold/model selection"),
    ])
    add_text(doc, "The model score is not calibrated and must not be interpreted as an individual transaction's probability of fraud. The result is a historical, in-sample-domain benchmark—not evidence of current operational performance.")

    # 2 — data and audit
    doc.add_page_break()
    doc.add_heading("1. Problem and data understanding", level=1)
    add_text(doc, "The intended user is a fraud analyst. A positive model decision means ‘review this transaction’, not ‘the customer committed fraud’. The dataset comes from the Xente Fraud Detection Challenge, which describes historical transactions from an e-commerce and financial-services platform in Uganda. The local file covers 15 Nov 2018 to 13 Feb 2019; source terms are described in the data dictionary.")
    rows = [
        ("TransactionId", "Unique transaction key", "Drop"),
        ("BatchId", "Batch/bulk transaction identifier", "Drop"),
        ("AccountId", "Account identifier", "Drop"),
        ("SubscriptionId", "Subscription identifier", "Drop"),
        ("CustomerId", "Customer identifier", "Drop"),
        ("CurrencyCode / CountryCode", "Currency and country codes", "Drop: constant locally"),
        ("ProviderId / ProductId", "Provider and product codes", "Categorical inputs"),
        ("ProductCategory / ChannelId", "Product group and channel", "Categorical inputs"),
        ("Amount", "Signed transaction amount", "Numeric input"),
        ("Value", "Absolute transaction value", "Numeric input"),
        ("TransactionStartTime", "Transaction start timestamp", "Derive calendar features"),
        ("PricingStrategy", "Pricing-plan category", "Categorical input"),
        ("FraudResult", "1 = fraud, 0 = non-fraud", "Target only"),
    ]
    add_table(doc, ["Source field(s)", "Meaning", "Use"], rows, font_size=7.2)
    doc.add_heading("Audit findings", level=2)
    add_bullets(doc, [
        "95,662 records × 16 source columns; 193 fraud cases and 95,469 non-fraud cases (99.798% / 0.202%).",
        "Zero missing values, duplicate rows, or duplicate TransactionId values in the supplied snapshot; CurrencyCode and CountryCode are constant.",
        "Amount has 24,441 IQR outliers (25.55%); Value has 9,021 (9.43%). These are not automatically errors in money data, so observations were retained and robust scaling was tested.",
        "Amount and Value are highly correlated (r ≈ 0.9897); 2.681% do not satisfy Value = |Amount|. The mismatch flag from the exploratory notebook is excluded from the final feature set to avoid relying on a potentially source-specific artifact.",
    ])
    add_text(doc, "The complete field-level dictionary, class counts, and data-use warning are in data/data_dictionary.md.")

    # 3 — methodology
    doc.add_page_break()
    doc.add_heading("2. Preprocessing and leakage control", level=1)
    add_text(doc, "The target is FraudResult. The model uses 12 predictors: seven numeric (Amount, Value, Hour, DayOfWeek, DayOfMonth, Month, IsWeekend) and five categorical (ProviderId, ProductId, ProductCategory, ChannelId, PricingStrategy). The timestamp is parsed in UTC and then removed. Transaction/customer/batch/subscription IDs and the target are not passed to a classifier.")
    add_table(doc, ["Stage", "Implementation / safeguard"], [
        ("Partition", "Fixed seed 42; stratified 64% fit / 16% validation / 20% holdout"),
        ("Preprocessing", "Median imputation; robust scaling where used; one-hot encoding with unknown-category handling"),
        ("Leakage protection", "Preprocessor is inside each estimator Pipeline and is fit only on that model's training partition/fold"),
        ("Feature subset", "Random Forest impurity importance fit on the fit partition only; top 8 ranked raw columns selected"),
        ("Tuning", "4 randomized RF settings × 3-fold StratifiedKFold; fit partition only; optimize average precision"),
        ("Threshold", "Fixed grid evaluated on validation scores; minimize FP + 10×FN; no threshold choice on holdout"),
        ("Final evaluation", "Refit tuned estimator on fit + validation, then evaluate holdout once"),
    ])
    add_table(doc, ["Partition", "Rows", "Frauds"], [
        ("Fit", "61,223", "123"),
        ("Validation", "15,306", "31"),
        ("Untouched test", "19,133", "39"),
    ])
    add_text(doc, "Stratification preserves a usable number of rare positives in each partition. It is a random holdout, not a time-based future-period test; the dataset's three-month time span and historical age are limitations for deployment claims.")

    # 4 — classifier comparison
    doc.add_page_break()
    doc.add_heading("3. Model comparison", level=1)
    add_text(doc, "The prior-only DummyClassifier is the baseline. The five required families compared on validation are Logistic Regression, Decision Tree, Random Forest, KNN, and Gaussian Naive Bayes. The table uses the default 0.50 threshold for hard-label metrics; average precision and ROC-AUC use continuous model scores. KNN uses a stratified 12,000-row fit sample for feasible distance computation; the other classifiers use the full fit partition.")
    model_rows = []
    for row in d["model_comparison"]:
        model_rows.append((
            row["model"], fmt(row["precision"]), fmt(row["recall"]), fmt(row["f1"]),
            fmt(row["average_precision"]), fmt(row["roc_auc"]),
            f"{row['tn']:,} / {row['fp']} / {row['fn']} / {row['tp']}",
        ))
    add_table(doc, ["Model", "Precision", "Recall", "F1", "AP", "ROC-AUC", "TN / FP / FN / TP"], model_rows, font_size=6.6)
    figure = ROOT / "reports" / "figures" / "model_comparison.png"
    if figure.exists():
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.add_run().add_picture(str(figure), width=Inches(6.1))
    add_text(doc, "Naive Bayes generates many false alarms at 0.50 and is a poor candidate despite perfect recall. Logistic Regression also favors recall over precision. The tree ensemble and KNN provide better validation tradeoffs. ROC-AUC alone can look very high under extreme imbalance, so AP, precision, recall, F1, and confusion counts remain central.")

    # 5 — controlled experiments
    doc.add_page_break()
    doc.add_heading("4. Controlled experiments", level=1)
    doc.add_heading("Feature subset and scaling", level=2)
    subset_rows = [(r["model"], fmt(r["average_precision"]), fmt(r["f1"]), f"{r['fp']} / {r['fn']}") for r in d["feature_subset_comparison"]]
    add_table(doc, ["RF feature set", "AP", "F1", "FP / FN"], subset_rows)
    add_text(doc, "The top-8 subset is ranked on fit data and compared with all 12 engineered features on validation. The compact subset does not improve these scores; it is retained as the selected-feature experiment, not described as a win. Impurity importance can favor certain continuous or high-cardinality inputs, so rankings are explanatory rather than causal.")
    scale_rows = [(r["condition"], fmt(r["average_precision"]), fmt(r["f1"]), f"{r['training_rows']:,} / {r['validation_rows']:,}") for r in d["knn_scaling"]]
    add_table(doc, ["KNN numeric treatment", "AP", "F1", "Fit / validation rows"], scale_rows)
    add_text(doc, "Scaling produced no material score change on this sampled comparison (10 fraud cases in validation). Because Amount and Value are correlated and dominate the distance signal, scaling cannot be assumed to improve this KNN; the measured outcome is reported rather than a textbook expectation.")
    doc.add_heading("Complexity and hyperparameter tuning", level=2)
    tree_rows = [(r["model"], fmt(r["train_f1"]), fmt(r["validation_f1"])) for r in d["fit_complexity"]]
    add_table(doc, ["Decision tree", "Train F1", "Validation F1"], tree_rows)
    best = d["tuning"]
    add_text(doc, f"The depth-1 tree underfits. The unrestricted tree has a train–validation gap, illustrating variance/overfit tendency; it is not a catastrophic gap in this run. A 3-fold, 4-candidate randomized search selected {best['best_params']} with mean CV average precision {best['best_cv_average_precision']:.3f}. All tuning used fit data only.")

    # 6 — threshold and final evaluation
    doc.add_page_break()
    doc.add_heading("5. Threshold selection and holdout error analysis", level=1)
    chosen = d["threshold_selection"]
    val = chosen["validation_metrics"]
    add_text(doc, f"The decision threshold was selected from the fixed validation grid by minimizing estimated cost FP + 10×FN. This operational assumption treats a missed fraud as ten times as costly as one manual review; it is a modeling choice, not a measured monetary loss. The selected threshold is {chosen['threshold']:.2f}. On validation, precision={val['precision']:.3f}, recall={val['recall']:.3f}, F1={val['f1']:.3f}, with FP={val['fp']} and FN={val['fn']}.")
    doc.add_heading("Final untouched holdout", level=2)
    add_table(doc, ["Metric / error count", "Result"], [
        ("Threshold", f"{test['threshold']:.2f}"),
        ("Precision / recall / F1", f"{test['precision']:.3f} / {test['recall']:.3f} / {test['f1']:.3f}"),
        ("Average precision / ROC-AUC", f"{test['average_precision']:.3f} / {test['roc_auc']:.3f}"),
        ("Confusion matrix: TN, FP, FN, TP", f"{test['tn']:,}, {test['fp']}, {test['fn']}, {test['tp']}"),
        ("Holdout positive support", f"{test['tp'] + test['fn']} frauds"),
    ])
    figure = ROOT / "reports" / "figures" / "holdout_confusion_matrix.png"
    if figure.exists():
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.add_run().add_picture(str(figure), width=Inches(3.2))
    add_text(doc, "Error costs point in different directions: the 4 false negatives represent missed fraud cases, while the 11 false positives represent extra reviews. Only 39 positive examples are in the holdout, so one transaction changes recall by about 2.6 percentage points. These estimates are consequently uncertain and should not be presented as stable production rates.")

    # 7 — robustness and app
    doc.add_page_break()
    doc.add_heading("6. Robustness and decision-support application", level=1)
    robust_rows = [(r["condition"], fmt(r["precision"]), fmt(r["recall"]), fmt(r["average_precision"]), f"{r['fp']} / {r['fn']}") for r in d["robustness"]]
    add_table(doc, ["Validation condition", "Precision", "Recall", "AP", "FP / FN"], robust_rows, font_size=7.2)
    figure = ROOT / "reports" / "figures" / "robustness.png"
    if figure.exists():
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.add_run().add_picture(str(figure), width=Inches(5.5))
    add_text(doc, "The fitted pipeline imputes missing values and ignores unseen categories. Nonetheless, random 10% missingness, numeric noise, and a 1.5× shift in monetary amounts reduce ranking quality or increase false alarms. These are controlled perturbations of validation copies, not real distribution shifts; they demonstrate failure sensitivity, not robustness certification.")
    doc.add_heading("Application behavior", level=2)
    add_bullets(doc, [
        "Streamlit accepts unseen transaction fields, performs the same timestamp feature engineering, and applies the saved preprocessing/model pipeline.",
        "It displays the raw positive-class model score, threshold, and review suggestion; the score is explicitly labeled uncalibrated.",
        "The threshold is adjustable for a what-if demonstration. The app warns against automatic declines or blocking.",
        "For operational use, collect newer time-separated labels, monitor drift, assess calibration and subgroup error rates, and establish an analyst appeal/review process.",
    ])

    # 8 — conclusion and reproducibility
    doc.add_page_break()
    doc.add_heading("7. Conclusions, reproducibility, and limitations", level=1)
    add_text(doc, "The pipeline meets the core implementation requirements: a documented dataset above the minimum size/feature count; target/identifier leakage exclusions; a stratified fixed holdout; fit-only preprocessing; comparison of five course-listed models against a baseline; a NumPy KNN implementation checked against scikit-learn; CV tuning; threshold selection; model/error metrics; robustness experiments; and a working unseen-input interface.")
    add_text(doc, "The most important limitation is data scope: the snapshot is old, highly imbalanced, and the random stratified holdout is not a future-time test. The reported model can rank historical examples well, but it may fail under new fraud tactics, product/provider changes, missing transaction context, or distribution shift. The model score is not calibrated. Threshold costs are assumed, and the experiment does not estimate financial savings.")
    add_bullets(doc, [
        "Re-run with requirements.txt, seed 42, and the locally obtained data file: `python -m src.run_experiments --data data/training.csv`.",
        "Run unit tests: `python -m unittest discover -s tests -v`; open the local UI with `python -m streamlit run app/streamlit_app.py`.",
        "Aggregated metrics and plots are in reports/experiment_results.json, reports/*.csv, and reports/figures/; model/data binaries are not for public redistribution.",
        "The exploratory notebook includes historical trials; the runner and this report are the authoritative final evaluation. The final evaluation above was re-run after feature-type correction.",
    ])
    doc.add_heading("Student statement", level=2)
    add_text(doc, "Contributions: [Replace with accurate individual names, IDs, and work performed. Do not submit this placeholder.]")
    add_text(doc, "AI assistance disclosure: Generative AI assisted with code organization, debugging, documentation, report drafting, and the interface. The experiment was executed locally; student(s) must review, reproduce, explain, and independently defend all submitted results.")
    doc.add_heading("References", level=2)
    add_text(doc, "Zindi, Xente Fraud Detection Challenge — official information, dataset description, and terms: https://zindi.africa/competitions/xente-fraud-detection-challenge/data")
    add_text(doc, "Project data dictionary and use notice: data/data_dictionary.md. Reproduction commands and implementation notes: README.md.")

    doc.save(DOCX_PATH)


def build_markdown(d):
    ds, test = d["dataset"], d["untouched_test"]
    model_lines = "\n".join(
        f"| {r['model']} | {fmt(r['precision'])} | {fmt(r['recall'])} | {fmt(r['f1'])} | {fmt(r['average_precision'])} | {fmt(r['roc_auc'])} | {r['tn']:,} / {r['fp']} / {r['fn']} / {r['tp']} |"
        for r in d["model_comparison"]
    )
    robust_lines = "\n".join(
        f"| {r['condition']} | {fmt(r['precision'])} | {fmt(r['recall'])} | {fmt(r['average_precision'])} | {r['fp']} / {r['fn']} |"
        for r in d["robustness"]
    )
    subset_lines = "\n".join(
        f"| {r['model']} | {fmt(r['average_precision'])} | {fmt(r['f1'])} | {r['fp']} / {r['fn']} |"
        for r in d["feature_subset_comparison"]
    )
    text = f'''# Financial Fraud Detection — Technical Report

**Course:** Data Mining & Machine Learning · **Institution:** An-Najah National University, Computer Engineering  
**Student(s):** [Fill verified name(s) and ID(s)] · **Date:** 11 December 2026

## 1. Problem and decision

The intended user is a fraud analyst. The system ranks transactions for human review; it does not automatically block or decline them. A false negative can leave a fraudulent transaction undetected, while a false positive creates an unnecessary review and may burden a legitimate customer. Threshold selection assumes one missed fraud costs ten manual reviews (FN:FP = 10:1); this is a stated design assumption, not a measured financial valuation.

## 2. Dataset and audit

The official [Zindi Xente Fraud Detection Challenge](https://zindi.africa/competitions/xente-fraud-detection-challenge/data) describes historical transactions from an e-commerce and financial-services platform in Uganda. The local snapshot contains **{ds['rows']:,} rows and 16 columns**, with **{ds['fraud_cases']} frauds ({ds['fraud_rate']*100:.3f}%)**. Its observed dates are 15 Nov 2018–13 Feb 2019. Zindi's rules prohibit publishing or redistributing competition data; the original file must remain private. Field definitions and the local snapshot caveat are in [`data/data_dictionary.md`](../data/data_dictionary.md).

Audit: no missing values, duplicate rows, or duplicate TransactionId values; CurrencyCode and CountryCode are constant. IQR flags identify 24,441 Amount values (25.55%) and 9,021 Value values (9.43%). They were retained because large monetary values may be legitimate and RobustScaler was evaluated. Amount and Value correlate at about 0.9897, with 2.681% not equal to the absolute-amount relation. The derived mismatch feature in the exploratory notebook was omitted from final predictors to avoid a source-specific artifact.

## 3. Features and leakage controls

The target is `FraudResult` (1 fraud, 0 non-fraud). Twelve inputs are used: numeric `Amount`, `Value`, `Hour`, `DayOfWeek`, `DayOfMonth`, `Month`, `IsWeekend`; categorical `ProviderId`, `ProductId`, `ProductCategory`, `ChannelId`, `PricingStrategy`. Time is derived from transaction start time in UTC. Transaction, batch, account, subscription, and customer identifiers, the target, and constant location/currency columns are excluded.

A fixed seed (42) creates stratified 64% fit / 16% validation / 20% holdout partitions: fit 61,223 records (123 fraud), validation 15,306 (31), test 19,133 (39). Imputation, robust scaling, and one-hot encoding are in each scikit-learn Pipeline; they are fit within training data/folds only. Four randomized RF settings use three-fold stratified CV on fit data only. Feature ranking is fit-only. Model/threshold decisions use validation, and the final holdout is evaluated once after refitting on fit+validation. The split is random, not future-time based.

## 4. Models and validation results

A prior-only DummyClassifier is the baseline; it predicts no fraud at threshold 0.50 and has AP ≈ 0.002. Five course-listed classifiers were compared. KNN was fit on a stratified 12,000-row fit sample to keep distance computation tractable; remaining models used the full fit partition. Hard-label metrics below use threshold 0.50, while AP and ROC-AUC use continuous scores.

| Model | Precision | Recall | F1 | AP | ROC-AUC | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|
{model_lines}

![Validation model comparison](figures/model_comparison.png)

Gaussian Naive Bayes is a poor model here (many false positives); Logistic Regression reaches full validation recall but at materially lower precision. High ROC-AUC under severe imbalance is not sufficient by itself; AP, precision/recall, F1, and error counts are also considered.

## 5. Controlled experiments

### Feature subset

Random Forest impurity importance from fit data ranks the top eight raw predictors. The comparison uses validation at threshold 0.50:

| RF feature set | AP | F1 | FP / FN |
|---|---:|---:|---:|
{subset_lines}

The compact subset reduces inputs but does not improve these observed validation scores. It is a required experiment, not a claimed improvement. Impurity feature importance is not causal and may favor particular variable types.

### Scaling for KNN

A stratified 8,000-row fit sample and 5,000-row validation sample were used. AP was 0.8666 and F1 was 0.9000 both with raw and RobustScaler-transformed numeric features. This sample has only ten frauds; the result provides weak evidence of no material performance change. Amount and Value are strongly correlated and dominate Euclidean distance, which helps explain why scaling did not alter the rounded result here.

### Underfit/overfit and tuning

Decision tree depth 1 yields train/validation F1 of 0.177/0.182 (underfit); depth 5 yields 0.369/0.345; unrestricted yields 0.794/0.778 and shows a larger train–validation gap. The evidence indicates underfitting and a variance tendency, but not severe overfit in this run. The randomized RF CV search selected `{json.dumps(d['tuning']['best_params'])}` with mean 3-fold AP {d['tuning']['best_cv_average_precision']:.3f}.

The NumPy KNN implementation matched scikit-learn's predictions on 100/100 validation examples using identical preprocessed arrays and k=5.

## 6. Threshold and final holdout

Validation threshold grid minimizes FP + 10×FN and selected **{test['threshold']:.2f}**. The score itself is not calibrated. On the single untouched holdout, precision={test['precision']:.3f}, recall={test['recall']:.3f}, F1={test['f1']:.3f}, average precision={test['average_precision']:.3f}, ROC-AUC={test['roc_auc']:.3f}. Confusion matrix in TN, FP, FN, TP order is {test['tn']:,}, {test['fp']}, {test['fn']}, {test['tp']}. There are {test['tp']+test['fn']} positive cases, so each missed/caught case changes recall by about 2.6 percentage points. The error rates are uncertain.

![Untouched holdout confusion matrix](figures/holdout_confusion_matrix.png)

The 4 false negatives are missed fraud cases; 11 false positives consume review capacity. This tradeoff should be revisited with actual analyst costs and a newer time-separated evaluation. No individual transaction details are reproduced in this report.

## 7. Robustness and application

The fixed tuned model and threshold were tested on altered copies of validation data; they were not used to refit or tune the model.

| Validation condition | Precision | Recall | AP | FP / FN |
|---|---:|---:|---:|---:|
{robust_lines}

![Validation robustness comparisons](figures/robustness.png)

Missingness, noise, and amount/value shifts degrade performance or increase false alarms. These controlled perturbations are diagnostic only and are not proof of production robustness. The Streamlit app accepts unseen input fields, uses the saved pipeline, shows an uncalibrated score and adjustable threshold, and recommends human review rather than automated blocking.

## 8. Limitations, reproducibility, and disclosure

This is a historical dataset with 193 positives and a random stratified test split. It does not guarantee current fraud detection, temporal generalization, probability calibration, financial benefit, or fairness across user groups. The transaction context is incomplete and the assumed 10:1 cost ratio is not empirically validated. Operational deployment would require newer time-based data, calibration study, drift monitoring, subgroup error review, and human appeal/review safeguards.

Reproduce locally (the licensed data file must stay private): `python -m src.run_experiments --data data/training.csv`. Tests: `python -m unittest discover -s tests -v`. App: `python -m streamlit run app/streamlit_app.py`. Requirements and fixed seed are documented in `requirements.txt` and the runner. Aggregated outputs are in `experiment_results.json`, CSVs, and figures. The report generator is `build_report.py`.

**AI assistance disclosure:** Generative AI assisted with code organization, debugging, documentation, report drafting, and the interface. The experiments were executed locally; students must inspect, reproduce, explain, and defend the implementation themselves. **Individual contributions:** [Replace this with verified names, IDs, and actual work performed before submission.]

**Dataset reference:** Zindi, Xente Fraud Detection Challenge, https://zindi.africa/competitions/xente-fraud-detection-challenge/data. See the source terms and private-data warning in `data/data_dictionary.md` and `README.md`.
'''
    MARKDOWN_PATH.write_text(text, encoding="utf-8")


def main():
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    build_docx(results)
    build_markdown(results)
    print(f"Created {DOCX_PATH}")
    print(f"Created {MARKDOWN_PATH}")


if __name__ == "__main__":
    main()
