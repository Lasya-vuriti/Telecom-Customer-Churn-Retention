import json
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional
import numpy as np
import pandas as pd


@dataclass
class DataConfig:
    n_customers: int = 5000
    seed: int = 42
    
    gender_dist: Dict[str, float] = None
    senior_citizen_rate: float = 0.16
    partner_rate: float = 0.48
    dependents_rate: float = 0.30
    
    tenure_range: tuple = (1, 72)
    tenure_dist: str = "uniform"
    
    phone_service_rate: float = 0.90
    multiple_lines_dist: Dict[str, float] = None
    internet_service_dist: Dict[str, float] = None
    
    service_rates: Dict[str, float] = None
    
    contract_dist: Dict[str, float] = None
    paperless_billing_rate: float = 0.59
    payment_method_dist: Dict[str, float] = None
    
    monthly_charges_range: tuple = (18.0, 120.0)
    total_charges_multiplier_range: tuple = (0.5, 1.5)
    
    churn_base_rate: float = 0.15
    churn_factors: Dict[str, float] = None
    
    def __post_init__(self):
        if self.gender_dist is None:
            self.gender_dist = {"Male": 0.5, "Female": 0.5}
        if self.multiple_lines_dist is None:
            self.multiple_lines_dist = {"Yes": 0.43, "No": 0.47, "No phone service": 0.10}
        if self.internet_service_dist is None:
            self.internet_service_dist = {"DSL": 0.34, "Fiber optic": 0.44, "No": 0.22}
        if self.service_rates is None:
            self.service_rates = {
                "online_security": 0.28,
                "online_backup": 0.28,
                "device_protection": 0.27,
                "tech_support": 0.28,
                "streaming_tv": 0.28,
                "streaming_movies": 0.28,
            }
        if self.contract_dist is None:
            self.contract_dist = {"Month-to-month": 0.55, "One year": 0.22, "Two year": 0.23}
        if self.payment_method_dist is None:
            self.payment_method_dist = {
                "Electronic check": 0.34,
                "Mailed check": 0.16,
                "Bank transfer (automatic)": 0.24,
                "Credit card (automatic)": 0.26,
            }
        if self.churn_factors is None:
            self.churn_factors = {
                "month_to_month": 0.25,
                "one_year": 0.10,
                "low_tenure": 0.20,
                "high_charges": 0.15,
                "fiber_optic": 0.10,
                "electronic_check": 0.10,
                "senior_citizen": 0.05,
                "no_tech_support": 0.05,
            }


DEFAULT_CONFIG = DataConfig()

def save_config(config: DataConfig, path: str = "data_config.json"):
    with open(path, 'w') as f:
        json.dump(asdict(config), f, indent=2)
    print(f"Config saved to {path}")

def load_config(path: str = "data_config.json") -> DataConfig:
    with open(path, 'r') as f:
        data = json.load(f)
    return DataConfig(**data)

def generate_data(config: DataConfig = None) -> pd.DataFrame:
    if config is None:
        config = DEFAULT_CONFIG
    
    np.random.seed(config.seed)
    n = config.n_customers
    
    def sample_dist(dist: Dict[str, float], size: int) -> np.ndarray:
        choices = list(dist.keys())
        probs = list(dist.values())
        return np.random.choice(choices, size, p=probs)
    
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
    high_charges_threshold = cf.get("high_charges_threshold", 70)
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


if __name__ == "__main__":
    config_path = Path(__file__).parent / "data_config.json"
    
    if not config_path.exists():
        save_config(DEFAULT_CONFIG, config_path)
        print("Created default config file: data_config.json")
    
    config = load_config(config_path)
    df = generate_data(config)
    
    output_path = Path(__file__).parent / "telecom_churn.csv"
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} customers")
    print(f"Churn rate: {df['churn'].mean():.2%}")
    print(f"Saved to {output_path}")