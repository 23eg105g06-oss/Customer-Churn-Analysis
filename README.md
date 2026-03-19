# Customer Churn Prediction (Telco)

This project preprocesses the Kaggle Telco Customer Churn dataset and trains a churn prediction pipeline.

## Project structure

- `preprocess.py` - full pipeline:
  - load + clean data
  - encode categorical features
  - scale numeric features
  - balance classes using SMOTE
  - variance-based feature selection
  - RandomForest training + evaluation
  - cross-validation results
  - save pipeline (`model/churn_pipeline.joblib`)

- `WA_Fn-UseC_-Telco-Customer-Churn.csv` - dataset file

## Setup

1. Create and activate a virtual environment (recommended):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

## requirements.txt

Create this file with:

```
pandas
numpy
scikit-learn
imbalanced-learn
matplotlib
joblib
```

## Run

From the `CustomerChurn` folder:

```powershell
python preprocess.py --data WA_Fn-UseC_-Telco-Customer-Churn.csv --output model/churn_pipeline.joblib
```

## Expected output

- `model/churn_pipeline.joblib` (trained pipeline)
- `feature_importance.png` (optional plot)
- Console summary:
  - cross-validation metrics (accuracy, precision, recall, F1, ROC AUC)
  - test set metrics (accuracy, precision, recall, F1, ROC AUC)
  - classification report and confusion matrix

## Notes

- Use absolute or correct relative path for dataset if not in current folder.
- If you plan to experiment, add `GridSearchCV` or `RandomizedSearchCV` around `make_model_pipeline`.

## Web app (Flask)

1. Install Flask:
   ```powershell
   pip install flask
   ```

2. Run the app:
   ```powershell
   python app.py
   ```

3. Open browser:
   `http://127.0.0.1:5000`

4. Use the form to enter customer attributes or use sample row mode.

5. View predicted churn probability and class.
