"""End-to-end pipeline orchestrator for Bitcoin regime forecasting.

Runs all phases sequentially:
    Phase 1: Data loading & alignment (already done → loads CSV)
    Phase 2: Feature engineering
    Phase 3: Triple barrier labeling
    Phase 4: Rolling regime detection
    Phase 5: Walk-forward CV splits
    Phase 6: Primary model training
    Phase 7: Probability calibration
    Phase 8: Meta-labeling
    Phase 9: Vector backtest
    Phase 10: Evaluation

Usage:
    python scripts/run_pipeline.py
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.vector_backtester import VectorBacktester
from src.evaluation.evaluation import ModelEvaluator
from src.features.feature_engineering import FeatureEngineer
from src.features.regime_detector import RegimeDetector
from src.labeling.triple_barrier import TripleBarrierLabeler
from src.modeling.calibration import ProbabilityCalibrator
from src.modeling.meta_labeling import MetaLabeler
from src.modeling.train_primary import PrimaryModel
from src.modeling.validation import PurgedWalkForwardCV, WalkForwardConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("data/processed")
MODEL_DIR = Path("models")


def main() -> None:
    """Execute the full pipeline."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # ── Phase 1: Load aligned data ───────────────────────────────
    logger.info("=" * 60)
    logger.info("PHASE 1: Loading aligned dataset...")
    aligned_path = OUTPUT_DIR / "aligned_dataset.csv"
    if not aligned_path.exists():
        raise FileNotFoundError(
            f"Run fetch_raw_data.py first. {aligned_path} not found."
        )

    # ── Phase 2: Feature Engineering ─────────────────────────────
    logger.info("=" * 60)
    logger.info("PHASE 2: Feature Engineering...")
    fe = FeatureEngineer()
    features_df = fe.run()
    logger.info(
        "Features: %d rows × %d columns",
        features_df.shape[0], features_df.shape[1],
    )

    # ── Phase 3: Triple Barrier Labeling ─────────────────────────
    logger.info("=" * 60)
    logger.info("PHASE 3: Triple Barrier Labeling...")
    close = features_df["close"]
    labeler = TripleBarrierLabeler()
    labeled = labeler.apply_barriers(close)
    labeled.to_csv(OUTPUT_DIR / "tbm_events.csv", index=False)
    logger.info(
        "TBM labeled %d events. Distribution:\n%s",
        len(labeled), labeled["label"].value_counts().to_string(),
    )

    # Map labels back to features index
    label_map = labeled.set_index("t_start")["label"]
    features_df["label"] = label_map.reindex(features_df.index)
    features_df = features_df.dropna(subset=["label"])
    features_df["label"] = features_df["label"].astype(int)
    logger.info("Labeled dataset: %d rows", len(features_df))

    # ── Phase 5: Walk-Forward CV Splits ──────────────────────────
    logger.info("=" * 60)
    logger.info("PHASE 5: Purged Walk-Forward CV...")
    cv = PurgedWalkForwardCV(
        WalkForwardConfig(
            n_splits=5,
            train_min_size=5000,
            embargo_periods=48,
            purge_periods=48,
            expanding=True,
        )
    )
    splits = cv.split(len(features_df))
    logger.info("Generated %d walk-forward folds.", len(splits))

    # ── Identify feature columns (exclude OHLCV and label) ───────
    exclude_cols = {
        "open", "high", "low", "close", "volume", "label",
        "fear_greed_classification",
    }
    feature_cols = [
        c for c in features_df.columns
        if c not in exclude_cols
        and features_df[c].dtype in [np.float64, np.int64]
    ]
    logger.info("Using %d feature columns.", len(feature_cols))

    # ── Phase 4: Regime Detection (per fold) ─────────────────────
    logger.info("=" * 60)
    logger.info("PHASE 4: Rolling Regime Detection...")
    regime_detector = RegimeDetector()

    # Ensure regime features exist
    regime_feature_cols = ["log_return", "realized_vol_24"]
    missing_regime = [
        c for c in regime_feature_cols
        if c not in features_df.columns
    ]
    if missing_regime:
        logger.warning(
            "Missing regime features: %s. Skipping regime detection.",
            missing_regime,
        )
        features_df["regime"] = 0
    else:
        train_indices = [s[0] for s in splits]
        test_indices = [s[1] for s in splits]
        regimes = regime_detector.rolling_regime_detection(
            features_df[regime_feature_cols],
            train_indices,
            test_indices,
        )
        features_df["regime"] = regimes

    # ── Phases 6-8: Model Training per Fold ──────────────────────
    logger.info("=" * 60)
    logger.info("PHASES 6-8: Training Primary + Meta-Labeling...")

    all_test_preds: list[np.ndarray] = []
    all_test_proba: list[np.ndarray] = []
    all_test_true: list[np.ndarray] = []
    all_test_idx: list[np.ndarray] = []

    for fold_i, (train_idx, test_idx) in enumerate(splits):
        logger.info("--- Fold %d ---", fold_i)

        x_train = features_df.iloc[train_idx][feature_cols]
        y_train = features_df.iloc[train_idx]["label"]
        x_test = features_df.iloc[test_idx][feature_cols]
        y_test = features_df.iloc[test_idx]["label"]

        # Drop NaN features
        valid_train = ~x_train.isna().any(axis=1) & ~y_train.isna()
        x_train = x_train[valid_train]
        y_train = y_train[valid_train]

        valid_test = ~x_test.isna().any(axis=1) & ~y_test.isna()
        x_test = x_test[valid_test]
        y_test = y_test[valid_test]

        if len(x_train) < 100 or len(x_test) < 10:
            logger.warning(
                "Fold %d: insufficient data, skipping.", fold_i
            )
            continue

        # Phase 6: Primary model
        primary = PrimaryModel(
            model_dir=MODEL_DIR, random_state=42 + fold_i
        )
        primary.train(x_train, y_train)

        # Phase 7: Calibration (use last 20% of train as cal set)
        cal_split = int(len(x_train) * 0.8)
        calibrator = ProbabilityCalibrator()
        calibrator.fit(
            primary.model,
            x_train.iloc[cal_split:].values,
            y_train.iloc[cal_split:].values,
        )

        # Phase 8: Meta-labeling
        primary_preds_train = primary.predict(x_train)
        meta = MetaLabeler(random_state=42 + fold_i)
        meta.train(x_train, primary_preds_train, y_train.values)

        # Predict on test
        test_preds = primary.predict(x_test)
        test_proba = calibrator.predict_proba(x_test.values)
        
        # Regime-conditioned execution thresholds:
        # e.g., Low Volatility (chop) = Strict (0.55), High Volatility (momentum) = Lenient (0.45)
        test_regimes = features_df.iloc[test_idx[valid_test.values]]["regime"].values
        # Map regimes to thresholds
        regime_threshold_map = {0: 0.55, 1: 0.50, 2: 0.45}
        dynamic_thresholds = np.array([regime_threshold_map.get(r, 0.5) for r in test_regimes])
        
        execute_mask, meta_proba = meta.predict_execution(
            x_test, test_preds, thresholds=dynamic_thresholds
        )
        filtered_preds = meta.filter_signals(test_preds, execute_mask)

        all_test_preds.append(filtered_preds)
        all_test_proba.append(test_proba)
        all_test_true.append(y_test.values)
        all_test_idx.append(test_idx[valid_test.values])

        logger.info(
            "Fold %d: train=%d, test=%d, "
            "executed=%d/%d (%.1f%%)",
            fold_i, len(x_train), len(x_test),
            execute_mask.sum(), len(execute_mask),
            100 * execute_mask.mean(),
        )

    # Save final model
    primary.save()

    # ── Phase 9: Vector Backtest ─────────────────────────────────
    logger.info("=" * 60)
    logger.info("PHASE 9: Vector Backtest...")

    combined_preds = np.concatenate(all_test_preds)
    combined_true = np.concatenate(all_test_true)
    combined_idx = np.concatenate(all_test_idx)

    # Build signal series aligned with features index
    signal_series = pd.Series(
        combined_preds,
        index=features_df.index[combined_idx],
        name="signal",
    )
    close_for_bt = features_df["close"].reindex(signal_series.index)

    backtester = VectorBacktester()
    backtest_result = backtester.run_backtest(
        signal_series, close_for_bt
    )
    backtest_metrics = backtester.compute_metrics(backtest_result)

    logger.info("Backtest Metrics:")
    for k, v in backtest_metrics.items():
        logger.info("  %s: %.4f", k, v)

    # ── Phase 10: Evaluation ─────────────────────────────────────
    logger.info("=" * 60)
    logger.info("PHASE 10: Evaluation...")

    evaluator = ModelEvaluator()
    combined_proba = np.concatenate(all_test_proba)
    clf_metrics = evaluator.classification_metrics(
        combined_true, combined_preds, combined_proba
    )

    logger.info("Classification Metrics:")
    for k, v in clf_metrics.items():
        logger.info("  %s: %.4f", k, v)

    # Regime-conditional analysis
    regime_values = features_df["regime"].iloc[combined_idx].values
    regime_metrics = evaluator.regime_conditional_metrics(
        combined_true, combined_preds, regime_values
    )
    for regime, metrics in regime_metrics.items():
        logger.info("  %s: %s", regime, metrics)

    # Save results
    net_returns = backtest_result["net_returns"]

    # Baseline 1: Simple Buy & Hold
    baseline_returns = backtest_result["returns"]
    
    # Baseline 2: Simple EMA Crossover (Fast=50, Slow=200)
    ema_fast = close_for_bt.ewm(span=50, adjust=False).mean()
    ema_slow = close_for_bt.ewm(span=200, adjust=False).mean()
    ema_signal = np.where(ema_fast > ema_slow, 1, 0)
    ema_signal = pd.Series(ema_signal, index=close_for_bt.index).shift(1).fillna(0)
    ema_returns = ema_signal * backtest_result["returns"]
    
    full_report = evaluator.financial_metrics(
        backtest_metrics, 
        regime_metrics,
        net_returns=net_returns,
        baseline_returns=ema_returns  # Compare against a trend-following baseline instead of B&H
    )
    full_report["classification"] = clf_metrics

    report_path = OUTPUT_DIR / "evaluation_report.json"
    with open(report_path, "w") as f:
        json.dump(full_report, f, indent=2, default=str)
    logger.info("Saved evaluation report to %s", report_path)

    backtest_result.to_csv(OUTPUT_DIR / "backtest_result.csv")
    logger.info("Saved backtest result to backtest_result.csv")

    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
