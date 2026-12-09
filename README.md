# credit-risk-dataset-AI-rule-based-
credit risk dataset AI assessment 
# Rule-Based Credit Risk Underwriting

Code for the paper *Symbolic Underwriting Rules versus Gradient Boosted Decision Trees: An Empirical Trade-Off Study on Consumer Credit Risk*.

Compares a four-rule symbolic underwriting engine (System A) with a Histogram-Based Gradient Boosted Decision Tree classifier (System B) on the Credit Risk dataset (32,581 loans, 21.8% default). Both are evaluated on the same stratified 70/30 hold-out set (`random_state=42`: 22,806 train, 9,775 test).

## Files
- `main.py`: full experiment (both systems, metrics, McNemar test, 10x5-fold CV, figures)
- `credit_risk_dataset.csv`: dataset (Lao Tse, 2020, Kaggle)
- `figure1_architecture.png`, `figure2_prediction_breakdown.png`, `figure3_threshold_and_importance.png`: generated figures
- `requirements.txt`: dependencies

## Run
`bash
pip install -r requirements.txt
python main.py
`
Reads the CSV from the same folder, prints all results and saves the figures. Cross-validation takes a few minutes.

## Metrics
Accuracy, macro-F1, class-level precision/recall/F1, ROC-AUC, PR-AUC, exact McNemar test, repeated 10x5-fold stratified CV, rule-by-rule audit trace, threshold sweep and permutation importance.


## Data source
Lao Tse (2020) *Credit Risk Dataset*. Kaggle. https://www.kaggle.com/datasets/laotse/credit-risk-dataset
