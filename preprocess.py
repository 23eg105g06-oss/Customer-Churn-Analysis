import argparse
import joblib
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import VarianceThreshold


def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(r'D:\DA\CustomerChurn\WA_Fn-UseC_-Telco-Customer-Churn.csv')
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.drop(columns=['customerID'], inplace=True)

    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df.dropna(subset=['TotalCharges'], inplace=True)

    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0}).astype(int)

    for col in ['SeniorCitizen']:
        if df[col].dtype == 'int64':
            df[col] = df[col].astype(str)

    return df


def build_transformer(df: pd.DataFrame):
    numeric_features = df.select_dtypes(include=['int64', 'float64']).drop(columns=['Churn'], errors='ignore').columns.tolist()
    categorical_features = df.select_dtypes(include=['object']).columns.tolist()

    if 'Churn' in categorical_features:
        categorical_features.remove('Churn')

    numeric_transformer = Pipeline([('scaler', StandardScaler())])
    categorical_transformer = Pipeline([('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features),
        ],
        remainder='drop',
        sparse_threshold=0,
    )

    return preprocessor


def make_model_pipeline(preprocessor):
    pipeline = ImbPipeline([
        ('preprocessor', preprocessor),
        ('smote', SMOTE(random_state=42)),
        ('variance', VarianceThreshold(threshold=0.01)),
        ('classifier', RandomForestClassifier(random_state=42, n_estimators=200))
    ])
    return pipeline


def evaluate(y_true, y_pred, y_prob=None):
    print('Accuracy:', accuracy_score(y_true, y_pred))
    print('Precision:', precision_score(y_true, y_pred, zero_division=0))
    print('Recall:', recall_score(y_true, y_pred, zero_division=0))
    print('F1:', f1_score(y_true, y_pred, zero_division=0))
    if y_prob is not None:
        print('ROC AUC:', roc_auc_score(y_true, y_prob))

    print('\nClassification report:\n', classification_report(y_true, y_pred, zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    print('Confusion matrix:\n', cm)


def plot_feature_importance(model, feature_names):
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        importance_series = pd.Series(importances, index=feature_names)
        importance_series.sort_values(ascending=False).head(15).plot(kind='bar', figsize=(12, 6))
        plt.title('Top 15 Feature Importances')
        plt.ylabel('Importance')
        plt.tight_layout()
        plt.savefig('feature_importance.png')
        plt.close()


def main(csv_path: str, output_model_path: str):
    df = load_data(r'D:\DA\CustomerChurn\WA_Fn-UseC_-Telco-Customer-Churn.csv')
    df = clean_data(df)

    X = df.drop(columns=['Churn'])
    y = df['Churn']

    preprocessor = build_transformer(df)
    pipeline = make_model_pipeline(preprocessor)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # cross-validate on training data
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'roc_auc']
    cv_results = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)

    print('Cross-validation results:')
    for metric in scoring:
        print(f'  {metric}: {np.mean(cv_results[f"test_{metric}"]):.4f} +/- {np.std(cv_results[f"test_{metric}"]):.4f}')

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline, 'predict_proba') or hasattr(pipeline.named_steps['classifier'], 'predict_proba') else None

    print('\nTest set results:')
    evaluate(y_test, y_pred, y_prob)

    # Save model
    os.makedirs(os.path.dirname(output_model_path), exist_ok=True)
    joblib.dump(pipeline, output_model_path)
    print(f'Pipeline saved to {output_model_path}')

    # Try to plot feature importance after extracting selector and classifier in pipeline
    # This only works for tree-based classifiers after preprocessing.
    if 'classifier' in pipeline.named_steps and hasattr(pipeline.named_steps['classifier'], 'feature_importances_'):
        selector = pipeline.named_steps['variance']
        transformed_feature_names = []

        # numeric + categorical names
        numeric_features = df.select_dtypes(include=['int64', 'float64']).drop(columns=['Churn'], errors='ignore').columns.tolist()
        categorical_features = df.select_dtypes(include=['object']).columns.tolist()
        if 'Churn' in categorical_features:
            categorical_features.remove('Churn')
        ohe = pipeline.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot']
        onehot_cols = list(ohe.get_feature_names_out(categorical_features))

        all_feature_names = numeric_features + onehot_cols
        to_keep = selector.get_support()
        selected_features = [f for f, keep in zip(all_feature_names, to_keep) if keep]

        plot_feature_importance(pipeline.named_steps['classifier'], selected_features)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Customer churn preprocessing and modeling')
    parser.add_argument('--data', type=str, default='WA_Fn-UseC_-Telco-Customer-Churn.csv', help='Path to the Telco churn CSV')
    parser.add_argument('--output', type=str, default='model/churn_pipeline.joblib', help='Output path for the trained pipeline')
    args = parser.parse_args()

    main(args.data, args.output)



