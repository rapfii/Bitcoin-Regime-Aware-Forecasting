"""Generate static plots for the README."""
import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.modeling.train_primary import PrimaryModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style
sns.set_theme(style="darkgrid", context="talk")
plt.rcParams['figure.facecolor'] = '#0e1117'
plt.rcParams['axes.facecolor'] = '#0e1117'
plt.rcParams['text.color'] = '#ffffff'
plt.rcParams['axes.labelcolor'] = '#ffffff'
plt.rcParams['xtick.color'] = '#ffffff'
plt.rcParams['ytick.color'] = '#ffffff'
plt.rcParams['axes.edgecolor'] = '#ffffff'
plt.rcParams['grid.color'] = '#333333'

DATA_DIR = Path("data/processed")
IMAGE_DIR = Path("images")
MODEL_DIR = Path("models")


def generate_feature_importance() -> None:
    """Generate feature importance bar plot."""
    logger.info("Generating feature importance plot...")
    model_path = MODEL_DIR / "primary_model.pkl"
    if not model_path.exists():
        logger.warning(f"{model_path} not found. Skipping.")
        return

    model = PrimaryModel(model_dir=MODEL_DIR)
    model.load()

    # Load features to get column names
    features = pd.read_csv(
        DATA_DIR / "stationary_features.csv", nrows=1
    )
    exclude = {
        "timestamp", "open", "high", "low", "close", "volume",
        "label", "fear_greed_classification", "regime"
    }
    feature_cols = [c for c in features.columns if c not in exclude]

    try:
        imp = model.feature_importance(feature_cols)
        imp = imp.sort_values(ascending=True).tail(15)  # Top 15

        fig, ax = plt.subplots(figsize=(10, 8))
        colors = sns.color_palette("viridis", len(imp))
        imp.plot(kind="barh", ax=ax, color=colors, width=0.8)
        
        ax.set_title(
            "Top 15 Feature Importances (Gradient Boosting)",
            fontsize=18, pad=20, color='white'
        )
        ax.set_xlabel("Relative Importance")
        plt.tight_layout()
        fig.savefig(IMAGE_DIR / "feature_importance.png", dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
        logger.info("Saved feature_importance.png")
    except Exception as e:
        logger.error(f"Error generating feature importance: {e}")


def generate_equity_curve() -> None:
    """Generate equity curve plot."""
    logger.info("Generating equity curve plot...")
    bt_path = DATA_DIR / "backtest_result.csv"
    if not bt_path.exists():
        logger.warning(f"{bt_path} not found. Skipping.")
        return

    bt = pd.read_csv(bt_path, index_col=0, parse_dates=True)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(bt.index, bt["equity"], color="#00d4aa", linewidth=2)
    ax.fill_between(
        bt.index, bt["equity"], bt["equity"].min(),
        color="#00d4aa", alpha=0.1
    )
    
    ax.set_title("Strategy Equity Curve (OOS Backtest)", fontsize=18, pad=20)
    ax.set_ylabel("Portfolio Value ($)")
    ax.set_xlabel("Date")
    plt.tight_layout()
    fig.savefig(IMAGE_DIR / "equity_curve.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Saved equity_curve.png")


def generate_label_distribution() -> None:
    """Generate TBM label distribution plot."""
    logger.info("Generating label distribution plot...")
    tbm_path = DATA_DIR / "tbm_events.csv"
    if not tbm_path.exists():
        logger.warning(f"{tbm_path} not found. Skipping.")
        return

    tbm = pd.read_csv(tbm_path)
    counts = tbm["label"].value_counts().sort_index()
    
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#ff6b6b", "#6bcb77"]
    labels = ["Short (-1)", "Long (+1)"]
    
    # Filter to only expected labels
    counts = counts[counts.index.isin([-1, 1])]
    
    bars = ax.bar(labels, counts.values, color=colors, width=0.5)
    
    ax.set_title("Triple Barrier Label Distribution", fontsize=18, pad=20)
    ax.set_ylabel("Number of Events")
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f'{height:,}',
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha='center', va='bottom',
            color='white', fontweight='bold'
        )

    plt.tight_layout()
    fig.savefig(IMAGE_DIR / "label_distribution.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Saved label_distribution.png")


def main():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    generate_feature_importance()
    generate_equity_curve()
    generate_label_distribution()
    logger.info("All plots generated successfully.")


if __name__ == "__main__":
    main()
