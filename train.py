import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import joblib
from pathlib import Path
from typing import Dict, Tuple, Any

from src.config import MODEL_CONFIG, PATHS
from src.features.build_features import prepare_features, save_preprocessors, load_preprocessors


def train_models(X: pd.DataFrame, y: pd.Series, config: Any = None) -> Dict[str, Any]:
    config = config or MODEL_CONFIG

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.test_size, random_state=config.random_state, stratify=y
    )

    models = {}

    lr_model = LogisticRegression(random_state=config.random_state, max_iter=config.logistic_max_iter)
    lr_model.fit(X_train, y_train)
    models['logistic_regression'] = lr_model

    rf_model = RandomForestClassifier(
        n_estimators=config.n_estimators,
        random_state=config.random_state,
        max_depth=config.max_depth
    )
    rf_model.fit(X_train, y_train)
    models['random_forest'] = rf_model

    return {
        'models': models,
        'X_train': X_train, 'X_test': X_test,
        'y_train': y_train, 'y_test': y_test
    }


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series, name: str = "Model") -> Dict:
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_proba > 0.5).astype(int)

    auc = roc_auc_score(y_test, y_pred_proba)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n{name} AUC: {auc:.4f}")
    print(f"{name} Classification Report:")
    print(classification_report(y_test, y_pred))

    return {
        'auc': auc,
        'classification_report': report,
        'confusion_matrix': cm.tolist(),
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }


def select_best_model(results: Dict, metric: str = 'auc') -> Tuple[str, Any]:
    best_name = max(results.keys(), key=lambda k: results[k][metric])
    return best_name, results[best_name]


def save_model(model, label_encoders, scaler, feature_names, path: Path = None):
    path = path or PATHS.models_dir / "churn_model.pkl"
    joblib.dump({
        'model': model,
        'scaler': scaler,
        'label_encoders': label_encoders,
        'feature_names': feature_names,
        'categorical_cols': list(label_encoders.keys())
    }, path)
    print(f"Model saved to {path}")


def load_model(path: Path = None) -> Dict:
    path = path or PATHS.models_dir / "churn_model.pkl"
    return joblib.load(path)


def train_pipeline(df: pd.DataFrame, config: Any = None) -> Dict:
    X, y, label_encoders, scaler, feature_names = prepare_features(df)

    save_preprocessors(label_encoders, scaler, feature_names)

    train_results = train_models(X, y, config)

    eval_results = {}
    for name, model in train_results['models'].items():
        eval_results[name] = evaluate_model(model, train_results['X_test'], train_results['y_test'], name)

    best_name, best_result = select_best_model(eval_results)
    best_model = train_results['models'][best_name]

    print(f"\n[OK] Best model: {best_name} (AUC: {best_result['auc']:.4f})")

    save_model(best_model, label_encoders, scaler, feature_names)

    return {
        'best_model_name': best_name,
        'best_model': best_model,
        'best_auc': best_result['auc'],
        'all_results': eval_results,
        'preprocessors': {
            'label_encoders': label_encoders,
            'scaler': scaler,
            'feature_names': feature_names
        }
    }


if __name__ == "__main__":
    from src.data.make_dataset import load_raw_data
    from src.data.validate import validate_and_report

    df = load_raw_data()
    validate_and_report(df)

    results = train_pipeline(df)
    print(f"\n[OK] Best model: {results['best_model_name']} (AUC: {results['best_auc']:.4f})")
    print(f"\nTraining complete. Best AUC: {results['best_auc']:.4f}")