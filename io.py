import joblib
from pathlib import Path
from typing import Any, Dict

from src.config import PATHS


def save_pickle(obj: Any, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    print(f"Saved to {path}")


def load_pickle(path: Path) -> Any:
    return joblib.load(path)


def save_json(obj: Dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    import json
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)
    print(f"Saved to {path}")


def load_json(path: Path) -> Dict:
    import json
    with open(path, 'r') as f:
        return json.load(f)


def get_model_version() -> str:
    import datetime
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def save_model_versioned(model_artifacts: Dict, version: str = None):
    version = version or get_model_version()
    model_path = PATHS.models_dir / f"churn_model_{version}.pkl"
    save_pickle(model_artifacts, model_path)

    latest_path = PATHS.models_dir / "churn_model.pkl"
    save_pickle(model_artifacts, latest_path)

    return version


def load_latest_model() -> Dict:
    latest_path = PATHS.models_dir / "churn_model.pkl"
    if latest_path.exists():
        return load_pickle(latest_path)

    versions = list(PATHS.models_dir.glob("churn_model_*.pkl"))
    if versions:
        latest = max(versions, key=lambda p: p.stat().st_mtime)
        return load_pickle(latest)

    raise FileNotFoundError("No model found")


if __name__ == "__main__":
    print("IO utilities ready")
    print(f"Models dir: {PATHS.models_dir}")
    print(f"Reports dir: {PATHS.reports_dir}")