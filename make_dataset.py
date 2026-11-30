import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional
from src.config import DataConfig, DEFAULT_CONFIG_PATH, PATHS, save_config, load_config


KAGGLE_COLUMN_MAP = {
    'customerID': 'customer_id',
    'SeniorCitizen': 'senior_citizen',
    'Partner': 'partner',
    'Dependents': 'dependents',
    'PhoneService': 'phone_service',
    'MultipleLines': 'multiple_lines',
    'InternetService': 'internet_service',
    'OnlineSecurity': 'online_security',
    'OnlineBackup': 'online_backup',
    'DeviceProtection': 'device_protection',
    'TechSupport': 'tech_support',
    'StreamingTV': 'streaming_tv',
    'StreamingMovies': 'streaming_movies',
    'Contract': 'contract',
    'PaperlessBilling': 'paperless_billing',
    'PaymentMethod': 'payment_method',
    'MonthlyCharges': 'monthly_charges',
    'TotalCharges': 'total_charges',
    'Churn': 'churn',
    'gender': 'gender',
    'tenure': 'tenure',
}


def sample_dist(dist: Dict[str, float], size: int) -> np.ndarray:
    choices = list(dist.keys())
    probs = list(dist.values())
    return np.random.choice(choices, size, p=probs)


def generate_data(config: DataConfig = None) -> pd.DataFrame:
    if config is None:
        config = DataConfig()

    np.random.seed(config.seed)
    n = config.n_customers

    data = {
        'customer_id': [f'CUST_{i:05d}' for i in range(n)],
        'gender': sample_dist(config.gender_dist, n),
        'senior_citizen': np.random.choice([0, 1], n, p=[1-config.senior_citizen_rate, config.senior_citizen_rate]),
        'partner': np.random.choice(['Yes', 'No'], n, p=[config.partner_rate, 1-config.partner_rate]),
        'dependents': np.random.choice(['Yes', 'No'], n, p=[config.dependents_rate, 1-config.dependents_rate]),
        'tenure': np.random.randint(config.tenure_range[0], config.tenure_range[1]+1, n),
        'phone_service': np.random.choice(['Yes', 'No'], n, p=[config.phone_service_rate, 1-config.phone_service_rate]),
        'multiple_lines': sample_dist(config.multiple_lines_dist, n),
        'internet_service': sample_dist(config.internet_service_dist, n),
    }

    for service, rate in config.service_rates.items():
        no_internet_mask = data['internet_service'] == 'No'
        service_choices = ['Yes', 'No', 'No internet service']
        yes_prob = rate
        no_prob = 1 - rate - 0.22
        service_probs = [yes_prob, no_prob, 0.22]
        data[service] = sample_dist(dict(zip(service_choices, service_probs)), n)
        data[service][no_internet_mask] = 'No internet service'

    data['contract'] = sample_dist(config.contract_dist, n)
    data['paperless_billing'] = np.random.choice(['Yes', 'No'], n, p=[config.paperless_billing_rate, 1-config.paperless_billing_rate])
    data['payment_method'] = sample_dist(config.payment_method_dist, n)
    data['monthly_charges'] = np.round(np.random.uniform(*config.monthly_charges_range, n), 2)

    tenure = data['tenure']
    base_total = data['monthly_charges'] * tenure
    multiplier = np.random.uniform(*config.total_charges_multiplier_range, n)
    data['total_charges'] = np.round(base_total * multiplier, 2)

    df = pd.DataFrame(data)

    cf = config.churn_factors
    high_charges_threshold = cf.get("high_charges_threshold", 800)
    churn_prob = (
        config.churn_base_rate +
        cf["month_to_month"] * (df['contract'] == 'Month-to-month') +
        cf["one_year"] * (df['contract'] == 'One year') +
        cf["low_tenure"] * (df['tenure'] < 12) +
        cf["high_charges"] * (df['monthly_charges'] > high_charges_threshold) +
        cf["fiber_optic"] * (df['internet_service'] == 'Fiber optic') +
        cf["electronic_check"] * (df['payment_method'] == 'Electronic check') +
        cf["senior_citizen"] * (df['senior_citizen'] == 1) +
        cf["no_tech_support"] * (df['tech_support'] == 'No')
    )

    churn_prob = np.clip(churn_prob, 0.05, 0.95)
    df['churn'] = np.random.binomial(1, churn_prob)

    return df


def save_raw_data(df: pd.DataFrame, filename: str = "telecom_churn.csv"):
    path = PATHS.data_raw / filename
    df.to_csv(path, index=False)
    print(f"Saved raw data to {path}")
    return path


def load_raw_data(filename: str = "telecom_churn.csv") -> pd.DataFrame:
    path = PATHS.data_raw / filename
    return pd.read_csv(path)


def save_processed_data(df: pd.DataFrame, filename: str):
    path = PATHS.data_processed / filename
    df.to_csv(path, index=False)
    print(f"Saved processed data to {path}")
    return path


def load_processed_data(filename: str) -> pd.DataFrame:
    path = PATHS.data_processed / filename
    return pd.read_csv(path)


def load_kaggle_data(filepath: str = None) -> pd.DataFrame:
    """Load and convert Kaggle Telco dataset to internal format."""
    if filepath is None:
        filepath = PATHS.data_raw / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    
    if not Path(filepath).exists():
        raise FileNotFoundError(
            f"Kaggle dataset not found at {filepath}. "
            "Download from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn"
        )
    
    df = pd.read_csv(filepath)
    
    # Rename columns to snake_case
    df = df.rename(columns=KAGGLE_COLUMN_MAP)
    
    # Handle missing TotalCharges (11 rows in Kaggle data)
    df['total_charges'] = pd.to_numeric(df['total_charges'], errors='coerce')
    df['total_charges'] = df['total_charges'].fillna(df['monthly_charges'] * df['tenure'])
    
    # SeniorCitizen is already 0/1 in Kaggle
    # Ensure churn is 0/1
    df['churn'] = df['churn'].map({'Yes': 1, 'No': 0})
    
    # Ensure categorical values match our expectations
    df['multiple_lines'] = df['multiple_lines'].replace({'No phone service': 'No phone service'})
    
    print(f"Loaded Kaggle dataset: {len(df)} customers")
    print(f"Churn rate: {df['churn'].mean():.2%}")
    
    return df


def save_kaggle_as_raw(filepath: str = None):
    """Load Kaggle data and save as our raw format."""
    df = load_kaggle_data(filepath)
    save_raw_data(df, "telecom_churn.csv")
    return df


def generate_and_save(config_path: str = None):
    if config_path:
        config = load_config(config_path)
    else:
        config = DataConfig()

    if not Path(config_path or DEFAULT_CONFIG_PATH).exists():
        save_config(config)

    df = generate_data(config)
    save_raw_data(df)
    print(f"Generated {len(df)} customers")
    print(f"Churn rate: {df['churn'].mean():.2%}")
    return df


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "kaggle":
        save_kaggle_as_raw()
    else:
        generate_and_save()