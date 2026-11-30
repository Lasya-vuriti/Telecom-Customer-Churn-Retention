import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Union

from src.config import PATHS
from src.features.build_features import preprocess_single, load_preprocessors
from src.models.train import load_model
from src.models.simulation import simulate_retention_offer, get_risk_factors, REDUCTIONS, OFFERS


def load_model_artifacts(model_path: Path = None) -> Dict:
    model_data = load_model(model_path)
    preprocessors = load_preprocessors()

    return {
        'model': model_data['model'],
        'scaler': model_data['scaler'],
        'label_encoders': model_data['label_encoders'],
        'feature_names': model_data['feature_names'],
        'categorical_cols': model_data['categorical_cols']
    }


def predict_single(customer_data: Dict, artifacts: Dict = None) -> float:
    if artifacts is None:
        artifacts = load_model_artifacts()

    processed = preprocess_single(
        customer_data,
        artifacts['label_encoders'],
        artifacts['scaler'],
        artifacts['feature_names']
    )

    prob = artifacts['model'].predict_proba(processed)[0, 1]
    return float(prob)


def predict_batch(df: pd.DataFrame, artifacts: Dict = None) -> pd.DataFrame:
    if artifacts is None:
        artifacts = load_model_artifacts()

    from src.features.build_features import build_features, encode_categorical, scale_features, get_feature_names

    df = df.copy()
    df = build_features(df)
    df, _ = encode_categorical(df, artifacts['label_encoders'], fit=False)
    df, _ = scale_features(df, artifacts['scaler'], fit=False)

    feature_names = artifacts['feature_names']
    X = df[feature_names]

    probs = artifacts['model'].predict_proba(X)[:, 1]

    result = df.copy()
    result['churn_probability'] = probs
    result['risk_level'] = pd.cut(
        probs,
        bins=[0, 0.3, 0.5, 1.0],
        labels=['LOW', 'MEDIUM', 'HIGH']
    )

    return result


def predict_from_csv(input_path: Union[str, Path], output_path: Union[str, Path] = None, artifacts: Dict = None):
    df = pd.read_csv(input_path)
    result = predict_batch(df, artifacts)

    if output_path is None:
        output_path = PATHS.reports_dir / "batch_predictions.csv"

    result.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")

    return result


if __name__ == "__main__":
    sample = {
        'gender': 'Female', 'senior_citizen': 0, 'partner': 'Yes', 'dependents': 'No',
        'tenure': 12, 'phone_service': 'Yes', 'multiple_lines': 'No',
        'internet_service': 'Fiber optic', 'online_security': 'No', 'online_backup': 'No',
        'device_protection': 'No', 'tech_support': 'No', 'streaming_tv': 'No',
        'streaming_movies': 'No', 'contract': 'Month-to-month', 'paperless_billing': 'Yes',
        'payment_method': 'Electronic check', 'monthly_charges': 650, 'total_charges': 7800
    }

    prob = predict_single(sample)
    print(f"Churn probability: {prob:.1%}")
    print(f"Risk factors: {get_risk_factors(sample)}")