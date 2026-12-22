# Student dropout prediction and retention analysis

This Streamlit app uses XGBoost to estimate three outcomes for a student record. It reports probabilities for **Dropout**, **Enrolled** and **Graduate** and uses SHAP to explain individual predictions.

[Sample input](sample_students.csv) · [Example output](dropout_predictions.csv) · [App source](app.py) · [Training script](train_and_save.py)

## Results and interpretation

The project uses 4,424 records from UCI's [Predict Students’ Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) dataset. The reported XGBoost evaluation achieved **77% accuracy**, **0.71 macro F1** and **0.76 weighted F1**.

| Outcome | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Dropout | 0.80 | 0.75 | 0.77 |
| Enrolled | 0.54 | 0.45 | 0.49 |
| Graduate | 0.81 | 0.90 | 0.85 |

The model identified 75% of observed dropouts. Recall fell to 45% for students still enrolled, so overall accuracy alone gives an incomplete picture of performance.

## Try the dashboard

Use a Python 3.11 virtual environment. The full [environment export](requirements.txt) includes Windows-specific packages. The following installation targets the dashboard dependencies.

```bash
git clone https://github.com/Harshhh791/student-dropout-prediction.git
cd student-dropout-prediction
python -m venv .venv
source .venv/bin/activate
python -m pip install pandas numpy matplotlib joblib scikit-learn==1.8.0 xgboost==3.1.3 shap==0.50.0 streamlit==1.52.2
python -m streamlit run app.py
```

On Windows PowerShell, replace the activation command with `.venv\Scripts\Activate.ps1`. Run from the repository root so the app can find the model file. Only load serialized artifacts you trust. To rebuild the model locally, run `python train_and_save.py` before launching Streamlit. This replaces `model_artifact.pkl`.

### Single record

Enter the feature values and inspect the predicted outcome, class probabilities and SHAP contributions. Positive contributions push the model toward the displayed class. They do not establish causation.

### Batch analysis

Upload the sample CSV, inspect the preview and download the predictions. The app assigns the most probable class and separately flags rows where the dropout probability meets a threshold. The default is **0.60**. For example, a record with probabilities 0.52, 0.30 and 0.18 is classified as Dropout but remains unflagged at the default threshold.

## Model workflow

```mermaid
flowchart LR
  A[Student records] --> B[Feature engineering]
  B --> C[XGBoost training]
  C --> D[Saved model and feature order]
  D --> E[Streamlit]
  E --> F[Individual SHAP explanation]
  E --> G[Batch CSV and risk flags]
```

[Baseline](train_baseline.py) · [XGBoost evaluation](train_xgboost.py) · [Feature engineering](feature_engineering.py) · [SHAP analysis](shap_explain.py)

![SHAP feature importance for the dropout class](shap_dropout_importance.png)

## Responsible use

Treat predictions as prompts for human review. Check when each academic feature becomes available before using it for early intervention. Reassess class-level performance and threshold tradeoffs on the intended student population before operational use.
