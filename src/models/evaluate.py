import pandas as pd
import numpy as np
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix,
    roc_curve, precision_recall_curve, average_precision_score
)
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, Any, Tuple

from src.config import PATHS
from src.models.predict import load_model_artifacts, predict_batch
from src.data.make_dataset import load_raw_data
from src.data.validate import validate_and_report


def evaluate_on_test(model, X_test, y_test) -> Dict:
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_proba > 0.5).astype(int)

    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)

    return {
        'auc': roc_auc_score(y_test, y_pred_proba),
        'avg_precision': average_precision_score(y_test, y_pred_proba),
        'classification_report': classification_report(y_test, y_pred, output_dict=True),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
        'roc_curve': {'fpr': fpr.tolist(), 'tpr': tpr.tolist()},
        'pr_curve': {'precision': precision.tolist(), 'recall': recall.tolist()},
    }


def plot_roc_curve(fpr, tpr, auc, save_path: Path = None):
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"ROC curve saved to {save_path}")
    plt.close()


def plot_pr_curve(precision, recall, avg_prec, save_path: Path = None):
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label=f'PR Curve (AP = {avg_prec:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"PR curve saved to {save_path}")
    plt.close()


def plot_confusion_matrix(cm, save_path: Path = None):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    plt.close()


def plot_feature_importance(model, feature_names, top_n=20, save_path: Path = None):
    if not hasattr(model, 'feature_importances_'):
        print("Model doesn't have feature_importances_")
        return

    importances = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False).head(top_n)

    plt.figure(figsize=(10, 8))
    sns.barplot(data=importances, x='importance', y='feature')
    plt.title(f'Top {top_n} Feature Importances')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Feature importance saved to {save_path}")
    plt.close()


def evaluate_model_on_data(model_path: Path = None, data_path: Path = None) -> Dict:
    artifacts = load_model_artifacts(model_path)

    if data_path:
        df = pd.read_csv(data_path)
    else:
        df = load_raw_data()

    validate_and_report(df, "Evaluation data")

    from src.features.build_features import prepare_features
    X, y, _, _, feature_names = prepare_features(df, artifacts['label_encoders'], artifacts['scaler'], fit=False)

    results = evaluate_on_test(artifacts['model'], X, y)

    plot_roc_curve(
        results['roc_curve']['fpr'],
        results['roc_curve']['tpr'],
        results['auc'],
        PATHS.reports_dir / "roc_curve.png"
    )
    plot_pr_curve(
        results['pr_curve']['precision'],
        results['pr_curve']['recall'],
        results['avg_precision'],
        PATHS.reports_dir / "pr_curve.png"
    )
    plot_confusion_matrix(
        np.array(results['confusion_matrix']),
        PATHS.reports_dir / "confusion_matrix.png"
    )
    plot_feature_importance(
        artifacts['model'],
        feature_names,
        save_path=PATHS.reports_dir / "feature_importance.png"
    )

    print(f"\n=== Evaluation Results ===")
    print(f"AUC: {results['auc']:.4f}")
    print(f"Avg Precision: {results['avg_precision']:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y, (artifacts['model'].predict_proba(X)[:, 1] > 0.5).astype(int)))

    return results


def generate_evaluation_report(results: Dict, save_path: Path = None) -> str:
    report = f"""
# Model Evaluation Report

## Performance Metrics
- **AUC-ROC**: {results['auc']:.4f}
- **Average Precision**: {results['avg_precision']:.4f}

## Classification Report
```
{classification_report.__self__ if hasattr(classification_report, '__self__') else 'See details above'}
```

## Confusion Matrix
```
{np.array(results['confusion_matrix'])}
```

## Visualizations
- ROC Curve: reports/roc_curve.png
- Precision-Recall Curve: reports/pr_curve.png
- Confusion Matrix: reports/confusion_matrix.png
- Feature Importance: reports/feature_importance.png
"""
    if save_path:
        with open(save_path, 'w') as f:
            f.write(report)
        print(f"Report saved to {save_path}")

    return report


if __name__ == "__main__":
    evaluate_model_on_data()