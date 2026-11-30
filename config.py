from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional
import json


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

    monthly_charges_range: tuple = (200.0, 1500.0)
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
                "high_charges_threshold": 800,
            }


@dataclass
class ModelConfig:
    test_size: float = 0.2
    random_state: int = 42
    n_estimators: int = 100
    max_depth: int = 10
    logistic_max_iter: int = 1000


@dataclass
class PathsConfig:
    project_root: Path = Path(__file__).parent.parent
    data_raw: Path = Path(__file__).parent.parent / "data" / "raw"
    data_processed: Path = Path(__file__).parent.parent / "data" / "processed"
    data_external: Path = Path(__file__).parent.parent / "data" / "external"
    models_dir: Path = Path(__file__).parent.parent / "models"
    reports_dir: Path = Path(__file__).parent.parent / "reports"
    notebooks_dir: Path = Path(__file__).parent.parent / "notebooks"

    def __post_init__(self):
        self.data_raw.mkdir(parents=True, exist_ok=True)
        self.data_processed.mkdir(parents=True, exist_ok=True)
        self.data_external.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)


DATA_CONFIG = DataConfig()
MODEL_CONFIG = ModelConfig()
PATHS = PathsConfig()

DEFAULT_CONFIG_PATH = PATHS.project_root / "data_config.json"


def save_config(config: DataConfig, path: str = None):
    path = path or DEFAULT_CONFIG_PATH
    with open(path, 'w') as f:
        json.dump(asdict(config), f, indent=2)
    print(f"Config saved to {path}")


def load_config(path: str = None) -> DataConfig:
    path = path or DEFAULT_CONFIG_PATH
    with open(path, 'r') as f:
        data = json.load(f)
    return DataConfig(**data)