"""
tools.py - Dynamic Credit Risk Assessment Pipeline
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import pickle
import os

DEFAULT_DATA_PATH = 'UCI_Credit_Card.csv'
MODEL_PATH = 'credit_risk_model.pkl'
SCALER_PATH = 'scaler.pkl'


def load_and_prepare_data(custom_data=None):
    if custom_data is not None:
        df = custom_data.copy()
    else:
        if not os.path.exists(DEFAULT_DATA_PATH):
            raise FileNotFoundError(f"Default dataset not found: {DEFAULT_DATA_PATH}")
        df = pd.read_csv(DEFAULT_DATA_PATH)
    return df


def preprocess_features(df):
    df_copy = df.copy()
    if 'PAY_1' in df_copy.columns and 'PAY_0' not in df_copy.columns:
        df_copy = df_copy.rename(columns={'PAY_1': 'PAY_0'})
    if 'PAY_7' in df_copy.columns:
        df_copy = df_copy.drop(columns=['PAY_7'])

    target_col = None
    possible_target_names = [
        'default.payment.next.month', 
        'default', 'target', 'y',
        'Default', 'DEFAULT', 'label', 'Label'
    ]
    for col_name in possible_target_names:
        if col_name in df_copy.columns:
            target_col = col_name
            break

    if target_col is None:
        for col in df_copy.columns:
            if df_copy[col].nunique() == 2 and set(df_copy[col].unique()).issubset({0, 1}):
                target_col = col
                break

    if target_col:
        y = df_copy[target_col]
        X = df_copy.drop(columns=[target_col])
    else:
        y = None
        X = df_copy.copy()

    id_cols = ['ID', 'id', 'customer_id', 'CustomerID', 'Customer_ID']
    for id_col in id_cols:
        if id_col in X.columns:
            X = X.drop(columns=[id_col])

    for col in X.columns:
        if X[col].dtype == 'object':
            X[col] = pd.factorize(X[col])[0]

    if X.isnull().any().any():
        X = X.fillna(X.median(numeric_only=True))

    feature_names = X.columns.tolist()
    return X, y, feature_names


def validate_uploaded_csv(df):
    if len(df) == 0:
        return False, "CSV file is empty"
    target_names = ['default.payment.next.month', 'default', 'target', 'y']
    has_target = any(col in df.columns for col in target_names)
    issues = []
    if not has_target:
        binary_cols = [col for col in df.columns if df[col].nunique() == 2 and set(df[col].unique()).issubset({0, 1})]
        if not binary_cols:
            issues.append("No target column found (expected 'default.payment.next.month' or 'default')")
    if 'PAY_1' in df.columns and 'PAY_0' not in df.columns:
        issues.append("Found PAY_1 column - will auto-convert to PAY_0")
    if len(df) < 20:
        issues.append(f"Only {len(df)} rows - need at least 20 for training")
    if issues:
        return False, "\n".join(issues)
    return True, f"Valid CSV: {len(df)} rows, {len(df.columns)} columns"


def train_model_on_custom_data(df):
    X, y, feature_names = preprocess_features(df)
    if y is None:
        raise ValueError("No target column found in data.")
    if len(X) < 20:
        raise ValueError(f"Not enough data to train: only {len(X)} rows. Need at least 20.")

    test_size = min(0.3, 10 / len(X))
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
    model.fit(X_train_scaled, y_train)

    train_acc = model.score(X_train_scaled, y_train)
    test_acc = model.score(X_test_scaled, y_test)

    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    with open(SCALER_PATH, 'wb') as f:
        pickle.dump(scaler, f)

    return model, train_acc, test_acc


def load_or_train_default_model():
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        with open(SCALER_PATH, 'rb') as f:
            scaler = pickle.load(f)
        return model, scaler, 0.0, 0.0
    else:
        df = load_and_prepare_data()
        model, train_acc, test_acc = train_model_on_custom_data(df)
        with open(SCALER_PATH, 'rb') as f:
            scaler = pickle.load(f)
        return model, scaler, train_acc, test_acc


def predict_default_risk(df, model=None, scaler=None):
    if model is None or scaler is None:
        model, scaler, _, _ = load_or_train_default_model()
    X, _, _ = preprocess_features(df)
    X_scaled = scaler.transform(X)
    probabilities = model.predict_proba(X_scaled)[:, 1]
    return probabilities


def categorize_risk(probability, high_threshold=0.4, medium_threshold=0.2):
    if probability >= high_threshold:
        return 'HIGH'
    elif probability >= medium_threshold:
        return 'MEDIUM'
    else:
        return 'LOW'


def recommend_action(risk_category, current_limit):
    if risk_category == 'HIGH':
        action = 'REDUCE_OR_SUSPEND'
        new_limit = int(current_limit * 0.5)
    elif risk_category == 'MEDIUM':
        action = 'MONITOR_CLOSELY'
        new_limit = int(current_limit * 0.9)
    else:
        action = 'MAINTAIN_OR_INCREASE'
        new_limit = int(current_limit * 1.1)
    return action, new_limit


def run_full_pipeline(top_n=10, high_threshold=0.4, medium_threshold=0.2, custom_data=None):
    df = load_and_prepare_data(custom_data)
    model, scaler, train_acc, test_acc = load_or_train_default_model()
    df['risk_score'] = predict_default_risk(df, model, scaler)
    df['risk_category'] = df['risk_score'].apply(
        lambda x: categorize_risk(x, high_threshold, medium_threshold)
    )

    limit_col = None
    for col in ['LIMIT_BAL', 'limit', 'credit_limit', 'CreditLimit']:
        if col in df.columns:
            limit_col = col
            break
    if limit_col is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        limit_col = numeric_cols[0] if len(numeric_cols) > 0 else df.columns[0]

    df['action'], df['new_limit'] = zip(*df.apply(
        lambda row: recommend_action(row['risk_category'], row[limit_col]),
        axis=1
    ))

    total_customers = len(df)
    avg_risk = df['risk_score'].mean()
    risk_counts = df['risk_category'].value_counts()
    top_risk = df.nlargest(top_n, 'risk_score')

    report_lines = []
    report_lines.append(f"Model performance: train_acc={train_acc:.3f}, test_acc={test_acc:.3f}")
    report_lines.append("")
    report_lines.append("=== Credit Risk Report ===")
    report_lines.append(f"Total customers scored: {total_customers}")
    report_lines.append(f"Average predicted default probability: {avg_risk:.3f}")
    report_lines.append("")
    report_lines.append(f"Risk Thresholds: HIGH≥{high_threshold}, MEDIUM≥{medium_threshold}")
    report_lines.append("")
    report_lines.append("Risk distribution:")
    for category in ['HIGH', 'MEDIUM', 'LOW']:
        count = risk_counts.get(category, 0)
        pct = (count / total_customers * 100) if total_customers > 0 else 0
        report_lines.append(f"  - {category}: {count} customers ({pct:.1f}%)")
    report_lines.append("")
    report_lines.append(f"Top {top_n} highest-risk customers:")
    cols_to_show = [limit_col, 'risk_score', 'action', 'new_limit']
    top_risk_display = top_risk[cols_to_show].head(top_n)
    report_lines.append(top_risk_display.to_string(index=False))
    report_lines.append("")
    report_lines.append("Summary interpretation:")
    report_lines.append("- High-band accounts require immediate attention (suspension/collections).")
    report_lines.append("- Medium-band accounts should have limits reduced and be closely monitored.")
    report_lines.append("- Low-band accounts can be maintained or offered small limit increases, subject to policy.")
    report = "\n".join(report_lines)
    return report


def get_model_info():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        return {"exists": True, "type": type(model).__name__, "path": MODEL_PATH}
    else:
        return {"exists": False, "message": "No trained model found"}

