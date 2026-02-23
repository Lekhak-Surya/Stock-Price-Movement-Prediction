"""
Evaluation metrics module.
Computes RMSE, MAE, MAPE, R², and directional accuracy.
"""
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(r2_score(y_true, y_pred))


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Percentage of correctly predicted price movement direction."""
    if len(y_true) < 2:
        return 0.0
    true_dir = np.diff(y_true) > 0
    pred_dir = np.diff(y_pred) > 0
    return float(np.mean(true_dir == pred_dir) * 100)


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute all evaluation metrics."""
    return {
        "RMSE": rmse(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        "MAPE (%)": mape(y_true, y_pred),
        "R²": r2(y_true, y_pred),
        "Dir. Accuracy (%)": directional_accuracy(y_true, y_pred),
    }


def print_comparison_table(results: dict):
    """
    Print a formatted comparison table.

    Args:
        results: dict of {model_name: {metric_name: value}}
    """
    metrics = list(next(iter(results.values())).keys())
    models = list(results.keys())

    # Header
    header = f"{'Metric':<20}" + "".join(f"{m:<22}" for m in models)
    separator = "─" * len(header)

    print(f"\n{separator}")
    print("  MODEL COMPARISON RESULTS")
    print(separator)
    print(header)
    print("─" * len(header))

    for metric in metrics:
        row = f"{metric:<20}"
        values = [results[m][metric] for m in models]
        best_idx = np.argmin(values) if "Accuracy" not in metric and "R²" not in metric else np.argmax(values)

        for i, m in enumerate(models):
            val = results[m][metric]
            marker = " ★" if i == best_idx else ""
            row += f"{val:<20.4f}{marker:<2}"
        print(row)

    print(separator)
    print("★ = Best performer for each metric\n")
