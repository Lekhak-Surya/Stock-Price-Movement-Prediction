"""
Visualization module.
Generates publication-quality plots for model comparison and analysis.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

# Style configuration
plt.style.use("seaborn-v0_8-darkgrid")
sns.set_palette("husl")
COLORS = {
    "ARIMA": "#e74c3c",
    "LSTM": "#3498db",
    "GRU": "#2ecc71",
    "LSTM+Sentiment": "#9b59b6",
    "GRU+Sentiment": "#f39c12",
    "Actual": "#2c3e50",
}


def plot_actual_vs_predicted(dates, y_true, predictions_dict, title="Stock Price Prediction", save_path=None):
    """
    Plot actual vs predicted prices for all models.

    Args:
        dates: DatetimeIndex for x-axis
        y_true: actual prices
        predictions_dict: {model_name: predictions_array}
        title: plot title
        save_path: file path to save (optional)
    """
    fig, ax = plt.subplots(figsize=(16, 8))

    ax.plot(dates[:len(y_true)], y_true, color=COLORS["Actual"],
            linewidth=2.5, label="Actual", alpha=0.9)

    for model_name, preds in predictions_dict.items():
        color = COLORS.get(model_name, "#7f8c8d")
        ax.plot(dates[:len(preds)], preds, color=color,
                linewidth=1.5, label=model_name, alpha=0.8, linestyle="--")

    ax.set_title(title, fontsize=16, fontweight="bold", pad=15)
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Price ($)", fontsize=12)
    ax.legend(fontsize=11, loc="upper left", framealpha=0.9)
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=30)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[PLOT] Saved: {save_path}")
    plt.close()


def plot_metrics_comparison(results: dict, save_path=None):
    """
    Create bar charts comparing metrics across models.

    Args:
        results: {model_name: {metric_name: value}}
    """
    metrics = list(next(iter(results.values())).keys())
    models = list(results.keys())

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for i, metric in enumerate(metrics):
        if i >= len(axes):
            break
        ax = axes[i]
        values = [results[m][metric] for m in models]
        colors = [COLORS.get(m, "#7f8c8d") for m in models]

        bars = ax.bar(range(len(models)), values, color=colors, alpha=0.85, edgecolor="white", linewidth=1.5)
        ax.set_title(metric, fontsize=13, fontweight="bold")
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=30, ha="right", fontsize=9)

        # Annotate values
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Hide unused subplot
    if len(metrics) < len(axes):
        for j in range(len(metrics), len(axes)):
            axes[j].set_visible(False)

    fig.suptitle("Model Performance Comparison", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[PLOT] Saved: {save_path}")
    plt.close()


def plot_sentiment_impact(results_without: dict, results_with: dict, save_path=None):
    """
    Compare model performance with and without sentiment features.

    Args:
        results_without: metrics for models WITHOUT sentiment
        results_with: metrics for models WITH sentiment
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))

    metrics_to_show = ["RMSE", "MAE", "Dir. Accuracy (%)"]
    model_pairs = [("LSTM", "LSTM+Sentiment"), ("GRU", "GRU+Sentiment")]

    for i, metric in enumerate(metrics_to_show):
        ax = axes[i]
        x = np.arange(len(model_pairs))
        width = 0.35

        without_vals = []
        with_vals = []
        labels = []

        for base, sent in model_pairs:
            without_vals.append(results_without.get(base, {}).get(metric, 0))
            with_vals.append(results_with.get(sent, {}).get(metric, 0))
            labels.append(base)

        bars1 = ax.bar(x - width/2, without_vals, width, label="Without Sentiment",
                       color="#3498db", alpha=0.8, edgecolor="white")
        bars2 = ax.bar(x + width/2, with_vals, width, label="With Sentiment",
                       color="#e74c3c", alpha=0.8, edgecolor="white")

        ax.set_title(metric, fontsize=13, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=11)
        ax.legend(fontsize=9)

        for bar, val in zip(bars1, without_vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9)
        for bar, val in zip(bars2, with_vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Impact of Sentiment Analysis on Prediction", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[PLOT] Saved: {save_path}")
    plt.close()


def plot_training_history(histories: dict, save_path=None):
    """
    Plot training loss curves for deep learning models.

    Args:
        histories: {model_name: keras History object}
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for model_name, history in histories.items():
        color = COLORS.get(model_name, "#7f8c8d")
        h = history.history

        axes[0].plot(h["loss"], label=f"{model_name} (Train)", color=color, linewidth=1.5)
        if "val_loss" in h:
            axes[0].plot(h["val_loss"], label=f"{model_name} (Val)", color=color,
                        linewidth=1.5, linestyle="--", alpha=0.7)

        axes[1].plot(h["mae"], label=f"{model_name} (Train)", color=color, linewidth=1.5)
        if "val_mae" in h:
            axes[1].plot(h["val_mae"], label=f"{model_name} (Val)", color=color,
                        linewidth=1.5, linestyle="--", alpha=0.7)

    axes[0].set_title("Training & Validation Loss (MSE)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Training & Validation MAE", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[PLOT] Saved: {save_path}")
    plt.close()


def plot_residuals(y_true, predictions_dict, save_path=None):
    """Plot residual distributions for each model."""
    n_models = len(predictions_dict)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 5))

    if n_models == 1:
        axes = [axes]

    for i, (model_name, preds) in enumerate(predictions_dict.items()):
        ax = axes[i]
        residuals = y_true[:len(preds)] - preds
        color = COLORS.get(model_name, "#7f8c8d")

        ax.hist(residuals, bins=30, color=color, alpha=0.7, edgecolor="white")
        ax.axvline(x=0, color="black", linestyle="--", linewidth=1)
        ax.set_title(f"{model_name}\nResiduals", fontsize=12, fontweight="bold")
        ax.set_xlabel("Residual")
        ax.set_ylabel("Frequency")

        # Stats annotation
        ax.text(0.95, 0.95, f"μ = {np.mean(residuals):.3f}\nσ = {np.std(residuals):.3f}",
                transform=ax.transAxes, fontsize=9, verticalalignment="top",
                horizontalalignment="right",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    plt.suptitle("Residual Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[PLOT] Saved: {save_path}")
    plt.close()


def generate_all_plots(dates, y_true, predictions_all, results_all,
                       histories, results_no_sent, results_with_sent):
    """Generate and save all visualization plots."""
    output = config.OUTPUT_DIR

    plot_actual_vs_predicted(
        dates, y_true, predictions_all,
        title=f"{config.TICKER} Stock Price — All Models",
        save_path=os.path.join(output, "01_actual_vs_predicted.png")
    )

    plot_metrics_comparison(
        results_all,
        save_path=os.path.join(output, "02_metrics_comparison.png")
    )

    plot_sentiment_impact(
        results_no_sent, results_with_sent,
        save_path=os.path.join(output, "03_sentiment_impact.png")
    )

    if histories:
        plot_training_history(
            histories,
            save_path=os.path.join(output, "04_training_loss.png")
        )

    plot_residuals(
        y_true, predictions_all,
        save_path=os.path.join(output, "05_residuals.png")
    )

    print(f"\n[INFO] All plots saved to {output}/")
