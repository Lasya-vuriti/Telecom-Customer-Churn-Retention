import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List


EXPECTED_COLUMNS = [
    'customer_id', 'gender', 'senior_citizen', 'partner', 'dependents',
    'tenure', 'phone_service', 'multiple_lines', 'internet_service',
    'online_security', 'online_backup', 'device_protection', 'tech_support',
    'streaming_tv', 'streaming_movies', 'contract', 'paperless_billing',
    'payment_method', 'monthly_charges', 'total_charges', 'churn'
]

CATEGORICAL_COLUMNS = [
    'gender', 'partner', 'dependents', 'phone_service', 'multiple_lines',
    'internet_service', 'online_security', 'online_backup', 'device_protection',
    'tech_support', 'streaming_tv', 'streaming_movies', 'contract',
    'paperless_billing', 'payment_method'
]

NUMERIC_COLUMNS = ['senior_citizen', 'tenure', 'monthly_charges', 'total_charges']

TARGET_COLUMN = 'churn'
ID_COLUMN = 'customer_id'

VALID_VALUES = {
    'gender': ['Male', 'Female'],
    'senior_citizen': [0, 1],
    'partner': ['Yes', 'No'],
    'dependents': ['Yes', 'No'],
    'phone_service': ['Yes', 'No'],
    'multiple_lines': ['Yes', 'No', 'No phone service'],
    'internet_service': ['DSL', 'Fiber optic', 'No'],
    'online_security': ['Yes', 'No', 'No internet service'],
    'online_backup': ['Yes', 'No', 'No internet service'],
    'device_protection': ['Yes', 'No', 'No internet service'],
    'tech_support': ['Yes', 'No', 'No internet service'],
    'streaming_tv': ['Yes', 'No', 'No internet service'],
    'streaming_movies': ['Yes', 'No', 'No internet service'],
    'contract': ['Month-to-month', 'One year', 'Two year'],
    'paperless_billing': ['Yes', 'No'],
    'payment_method': [
        'Electronic check', 'Mailed check',
        'Bank transfer (automatic)', 'Credit card (automatic)'
    ],
}


def validate_schema(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    errors = []

    missing_cols = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing_cols:
        errors.append(f"Missing columns: {missing_cols}")

    extra_cols = set(df.columns) - set(EXPECTED_COLUMNS)
    if extra_cols:
        errors.append(f"Unexpected columns: {extra_cols}")

    return len(errors) == 0, errors


def validate_dtypes(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    errors = []

    for col in CATEGORICAL_COLUMNS:
        if col in df.columns:
            dtype = df[col].dtype
            is_string = pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype)
            if not is_string:
                errors.append(f"Column {col} should be string type, got {dtype}")

    for col in NUMERIC_COLUMNS:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            errors.append(f"Column {col} should be numeric type")

    if TARGET_COLUMN in df.columns:
        if not pd.api.types.is_numeric_dtype(df[TARGET_COLUMN]):
            errors.append(f"Target column {TARGET_COLUMN} should be numeric")
        elif not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
            errors.append(f"Target column should only contain 0 and 1")

    return len(errors) == 0, errors


def validate_values(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    errors = []

    for col, valid_vals in VALID_VALUES.items():
        if col in df.columns:
            invalid = set(df[col].dropna().unique()) - set(valid_vals)
            if invalid:
                errors.append(f"Column {col} has invalid values: {invalid}")

    if 'tenure' in df.columns:
        if (df['tenure'] < 0).any() or (df['tenure'] > 72).any():
            errors.append("Tenure should be between 0 and 72 months")

    if 'monthly_charges' in df.columns:
        if (df['monthly_charges'] < 0).any():
            errors.append("Monthly charges should be non-negative")

    if 'total_charges' in df.columns:
        if (df['total_charges'] < 0).any():
            errors.append("Total charges should be non-negative")

    return len(errors) == 0, errors


def validate_missing(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    errors = []
    missing = df.isnull().sum()
    missing_cols = missing[missing > 0]
    if len(missing_cols) > 0:
        errors.append(f"Columns with missing values:\n{missing_cols}")
    return len(errors) == 0, errors


def validate_duplicates(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    errors = []
    dup_count = df.duplicated(subset=[ID_COLUMN]).sum()
    if dup_count > 0:
        errors.append(f"Found {dup_count} duplicate customer IDs")
    return len(errors) == 0, errors


def validate_data(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    all_errors = []

    for validator in [validate_schema, validate_dtypes, validate_values, validate_missing, validate_duplicates]:
        valid, errors = validator(df)
        all_errors.extend(errors)

    return len(all_errors) == 0, all_errors


def validate_and_report(df: pd.DataFrame, name: str = "Data") -> bool:
    valid, errors = validate_data(df)
    if valid:
        print(f"[PASS] {name} validation passed")
    else:
        print(f"[FAIL] {name} validation failed:")
        for err in errors:
            print(f"  - {err}")
    return valid


if __name__ == "__main__":
    from src.data.make_dataset import load_raw_data
    df = load_raw_data()
    validate_and_report(df, "Raw telecom_churn.csv")