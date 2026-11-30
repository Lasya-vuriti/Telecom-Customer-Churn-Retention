import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import joblib

from src.config import PATHS


CATEGORICAL_COLS = [
    'gender', 'partner', 'dependents', 'phone_service', 'multiple_lines',
    'internet_service', 'online_security', 'online_backup', 'device_protection',
    'tech_support', 'streaming_tv', 'streaming_movies', 'contract',
    'paperless_billing', 'payment_method', 'tenure_group'
]

NUMERIC_COLS = ['senior_citizen', 'tenure', 'monthly_charges', 'total_charges',
                'charges_per_tenure', 'total_charges_per_month',
                'has_phone', 'has_internet', 'has_multiple_lines', 'num_services',
                'is_month_to_month', 'is_long_contract', 'is_electronic_check',
                'is_auto_pay', 'is_senior', 'has_partner', 'has_dependents']

TARGET_COL = 'churn'
ID_COL = 'customer_id'

FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df['tenure_group'] = pd.cut(
        df['tenure'],
        bins=[0, 12, 24, 48, 72],
        labels=['0-12', '12-24', '24-48', '48-72']
    ).astype(str)

    df['charges_per_tenure'] = df['monthly_charges'] / (df['tenure'] + 1)
    df['total_charges_per_month'] = df['total_charges'] / (df['tenure'] + 1)

    df['has_phone'] = (df['phone_service'] == 'Yes').astype(int)
    df['has_internet'] = (df['internet_service'] != 'No').astype(int)
    df['has_multiple_lines'] = (df['multiple_lines'] == 'Yes').astype(int)

    service_cols = ['online_security', 'online_backup', 'device_protection', 'tech_support', 'streaming_tv', 'streaming_movies']
    df['num_services'] = df[service_cols].apply(lambda x: (x == 'Yes').sum(), axis=1)

    df['is_month_to_month'] = (df['contract'] == 'Month-to-month').astype(int)
    df['is_long_contract'] = (df['contract'] == 'Two year').astype(int)

    df['is_electronic_check'] = (df['payment_method'] == 'Electronic check').astype(int)
    df['is_auto_pay'] = df['payment_method'].isin(['Bank transfer (automatic)', 'Credit card (automatic)']).astype(int)

    df['is_senior'] = df['senior_citizen'].astype(int)
    df['has_partner'] = (df['partner'] == 'Yes').astype(int)
    df['has_dependents'] = (df['dependents'] == 'Yes').astype(int)

    return df


def get_feature_names(df: pd.DataFrame, exclude: List[str] = None) -> List[str]:
    exclude = exclude or [ID_COL, TARGET_COL]
    return [c for c in df.columns if c not in exclude]


def encode_categorical(df: pd.DataFrame, label_encoders: Dict[str, LabelEncoder] = None, fit: bool = True) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder]]:
    df = df.copy()
    encoders = label_encoders or {}

    for col in CATEGORICAL_COLS:
        if col in df.columns:
            if fit or col not in encoders:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                encoders[col] = le
            else:
                le = encoders[col]
                df[col] = le.transform(df[col].astype(str))

    return df, encoders


def scale_features(df: pd.DataFrame, scaler: StandardScaler = None, fit: bool = True, cols: List[str] = None) -> Tuple[pd.DataFrame, StandardScaler]:
    df = df.copy()
    cols = cols or NUMERIC_COLS

    if fit or scaler is None:
        scaler = StandardScaler()
        df[cols] = scaler.fit_transform(df[cols])
    else:
        df[cols] = scaler.transform(df[cols])

    return df, scaler


def prepare_features(df: pd.DataFrame, label_encoders: Dict = None, scaler: StandardScaler = None, fit: bool = True) -> Tuple[pd.DataFrame, pd.Series, Dict, StandardScaler]:
    df = build_features(df)
    feature_names = get_feature_names(df)

    df, label_encoders = encode_categorical(df, label_encoders, fit)
    df, scaler = scale_features(df, scaler, fit)

    X = df[feature_names]
    y = df[TARGET_COL] if TARGET_COL in df.columns else None

    return X, y, label_encoders, scaler, feature_names


def save_preprocessors(label_encoders: Dict, scaler: StandardScaler, feature_names: List, path: Path = None):
    path = path or PATHS.models_dir / "preprocessors.pkl"
    joblib.dump({
        'label_encoders': label_encoders,
        'scaler': scaler,
        'feature_names': feature_names,
        'categorical_cols': CATEGORICAL_COLS
    }, path)
    print(f"Preprocessors saved to {path}")


def load_preprocessors(path: Path = None) -> Dict:
    path = path or PATHS.models_dir / "preprocessors.pkl"
    return joblib.load(path)


def preprocess_single(input_dict: dict, label_encoders: Dict, scaler: StandardScaler, feature_names: List) -> pd.DataFrame:
    input_df = pd.DataFrame([input_dict])
    input_df = build_features(input_df)

    for col in CATEGORICAL_COLS:
        if col in input_df.columns and col in label_encoders:
            le = label_encoders[col]
            input_df[col] = le.transform(input_df[col].astype(str))

    input_df[NUMERIC_COLS] = scaler.transform(input_df[NUMERIC_COLS])

    return input_df[feature_names]


if __name__ == "__main__":
    from src.data.make_dataset import load_raw_data
    df = load_raw_data()
    X, y, encoders, scaler, features = prepare_features(df)
    print(f"Features: {len(features)}")
    print(f"Shape: {X.shape}")
    print(f"Target distribution:\n{y.value_counts()}")