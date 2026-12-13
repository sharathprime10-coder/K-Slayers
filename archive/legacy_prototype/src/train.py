#!/usr/bin/env python3
"""Model training script for link failure prediction.

This script:
1. Generates synthetic but realistic labeled data for link failure prediction
2. Trains baseline, Logistic Regression, and Random Forest models
3. Evaluates all models on held-out test data
4. Saves trained models to disk

Usage:
    python -m src.train

Author: ML Implementation Engineer
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd

from src.dataset import DatasetConfig
from src.models.baseline import ThresholdBaseline, ThresholdConfig, evaluate_threshold_baseline
from src.models.logistic_regression import LogisticRegressionModel, train_logistic_regression
from src.models.random_forest import RandomForestModel, train_random_forest


def generate_synthetic_dataset(
    n_runs: int = 10,
    samples_per_run: int = 50,
    seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, DatasetConfig]:
    """Generate synthetic labeled dataset that mimics simulation outcomes.

    This creates training data by simulating realistic link behavior patterns.
    Each run represents an independent simulation scenario.

    Args:
        n_runs: Number of independent simulation runs
        samples_per_run: Number of link samples per run
        seed: Random seed for reproducibility

    Returns:
        (train_df, val_df, test_df, config)
    """
    rng = np.random.default_rng(seed)
    config = DatasetConfig()

    all_samples = []

    print(f"Generating {n_runs} simulation runs with {samples_per_run} samples each...")

    for run_id in range(n_runs):
        scenario_type = rng.choice([
            "normal", "degraded", "storm", "failure", "mixed"
        ])

        for sample_idx in range(samples_per_run):
            # Generate features based on scenario type
            # RSSI in dBm: -50 is excellent, -90 is poor
            if scenario_type == "normal":
                # Healthy links: strong signal (-50 to -70), low loss
                rssi = rng.uniform(-70, -50)
                base_loss = rng.uniform(0.01, 0.10)
                fail_streak = rng.integers(0, 1)
                tx_count = rng.integers(50, 200)
                ack_count = int(tx_count * rng.uniform(0.85, 1.0))
            elif scenario_type == "degraded":
                # Moderately degraded links: moderate signal (-85 to -70)
                rssi = rng.uniform(-85, -70)
                base_loss = rng.uniform(0.10, 0.30)
                fail_streak = rng.integers(0, 2)
                tx_count = rng.integers(30, 150)
                ack_count = int(tx_count * rng.uniform(0.50, 0.85))
            elif scenario_type == "storm":
                # Interference-induced failures: poor signal (-90 to -75)
                rssi = rng.uniform(-90, -75)
                base_loss = rng.uniform(0.30, 0.50)
                fail_streak = rng.integers(1, 4)
                tx_count = rng.integers(20, 100)
                ack_count = int(tx_count * rng.uniform(0.30, 0.70))
            elif scenario_type == "failure":
                # Severe link failures: very poor signal (-100 to -85)
                rssi = rng.uniform(-100, -85)
                base_loss = rng.uniform(0.50, 0.80)
                fail_streak = rng.integers(3, 6)
                tx_count = rng.integers(5, 50)
                ack_count = int(tx_count * rng.uniform(0.10, 0.40))
            else:  # mixed
                # Mixed scenarios: varying signal (-85 to -60)
                rssi = rng.uniform(-85, -60)
                base_loss = rng.uniform(0.15, 0.45)
                fail_streak = rng.integers(0, 3)
                tx_count = rng.integers(25, 120)
                ack_count = int(tx_count * rng.uniform(0.40, 0.85))

            # Calculate derived features
            rssi_norm = max(0.0, min(1.0, (-rssi - 40.0) / 55.0))
            effective_loss = min(1.0, base_loss)
            pdr = ack_count / tx_count if tx_count > 0 else 1.0
            fail_streak_norm = min(1.0, fail_streak / 5.0)
            missed_acks = tx_count - ack_count
            link_utilization = pdr
            avg_latency = rssi_norm * 2.0  # Proxy: worse RSSI = higher latency
            latency_variation = rssi_norm * 0.5
            tx_count_f = float(tx_count)
            ack_count_f = float(ack_count)

            # Calculate label based on failure criterion from architecture doc
            # Failure within 10s = PDR < 0.60 OR fail_streak >= 3
            label = 0
            if pdr < config.pdr_threshold:
                label = 1
            if fail_streak >= config.fail_streak_threshold:
                label = 1

            # Add noise to simulate real-world variation
            label = rng.choice([label, 1 - label], p=[0.8, 0.2])

            sample = {
                "rssi": rssi,
                "rssi_norm": rssi_norm,
                "pdr": pdr,
                "effective_loss": effective_loss,
                "fail_streak": float(fail_streak),
                "fail_streak_norm": fail_streak_norm,
                "missed_acks": float(missed_acks),
                "avg_latency": avg_latency,
                "latency_variation": latency_variation,
                "link_utilization": link_utilization,
                "tx_count": tx_count_f,
                "ack_count": ack_count_f,
                "node_queue_length": float(rng.integers(0, 10)),
                "src_node": f"S{(run_id * 10 + sample_idx) % 20 + 1}",
                "dst_node": f"F{(run_id + sample_idx) % 5 + 1}",
                "tick": sample_idx,
                "scenario": scenario_type,
                "run_id": f"run_{run_id}",
                "failure_within_10s": label,
            }
            all_samples.append(sample)

    df = pd.DataFrame(all_samples)

    # Split by run_id (not random rows)
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(
        n_splits=1,
        train_size=config.train_ratio,
        random_state=config.random_seed
    )
    train_idx, temp_idx = next(gss.split(df, groups=df["run_id"].values))

    val_ratio = config.val_ratio / (config.val_ratio + config.test_ratio)
    gss2 = GroupShuffleSplit(
        n_splits=1,
        train_size=val_ratio,
        random_state=config.random_seed + 1
    )

    val_idx, test_idx = next(gss2.split(
        df.iloc[temp_idx],
        groups=df.iloc[temp_idx]["run_id"].values
    ))
    val_idx = temp_idx[val_idx]
    test_idx = temp_idx[test_idx]

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    print(f"Dataset split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    print(f"Label distribution (test): {test_df['failure_within_10s'].value_counts().to_dict()}")

    return train_df, val_df, test_df, config


def train_and_evaluate_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: DatasetConfig,
    output_dir: Path
) -> Dict[str, Any]:
    """Train and evaluate all models.

    Returns:
        Dictionary with all results
    """
    print("\n" + "=" * 60)
    print("Model Training and Evaluation")
    print("=" * 60)

    # Extract feature matrices
    feature_names = config.feature_names

    X_train, y_train = train_df[feature_names].values, train_df["failure_within_10s"].values
    X_val, y_val = val_df[feature_names].values, val_df["failure_within_10s"].values
    X_test, y_test = test_df[feature_names].values, test_df["failure_within_10s"].values

    print(f"Training data: {len(X_train)} samples (pos: {sum(y_train)}, neg: {len(y_train)-sum(y_train)})")
    print(f"Validation data: {len(X_val)} samples")
    print(f"Test data: {len(X_test)} samples (pos: {sum(y_test)}, neg: {len(y_test)-sum(y_test)})")

    results = {}

    # 1. Threshold Baseline
    print("\n--- Threshold Baseline ---")
    baseline = ThresholdBaseline()
    y_pred_baseline = []
    y_prob_baseline = []
    for features in test_df[feature_names].to_dict('records'):
        result = baseline.predict(features)
        y_pred_baseline.append(result.prediction)
        y_prob_baseline.append(result.failure_probability)
    y_pred_baseline = np.array(y_pred_baseline)
    y_prob_baseline = np.array(y_prob_baseline)

    baseline_metrics = evaluate_threshold_baseline(y_test, y_pred_baseline, y_prob_baseline)
    results["baseline"] = baseline_metrics
    print(f"  Accuracy: {baseline_metrics['accuracy']:.2%}")
    print(f"  Precision: {baseline_metrics['precision']:.2%}")
    print(f"  Recall: {baseline_metrics['recall']:.2%}")
    print(f"  F1: {baseline_metrics['f1_score']:.2%}")
    print(f"  PR-AUC: {baseline_metrics['pr_auc']:.3f}")
    print(f"  FPR: {baseline_metrics['false_positive_rate']:.2%}")
    print(f"  FNR: {baseline_metrics['false_negative_rate']:.2%}")

    # 2. Logistic Regression
    print("\n--- Logistic Regression ---")
    lr_result = train_logistic_regression(X_train, y_train, X_val, y_val, X_test, y_test, feature_names)
    results["logistic_regression"] = lr_result["test_metrics"]
    print(f"  Accuracy: {results['logistic_regression']['accuracy']:.2%}")
    print(f"  Precision: {results['logistic_regression']['precision']:.2%}")
    print(f"  Recall: {results['logistic_regression']['recall']:.2%}")
    print(f"  F1: {results['logistic_regression']['f1_score']:.2%}")
    print(f"  PR-AUC: {results['logistic_regression']['pr_auc']:.3f}")
    print(f"  FPR: {results['logistic_regression']['false_positive_rate']:.2%}")
    print(f"  FNR: {results['logistic_regression']['false_negative_rate']:.2%}")

    # Save LR model
    lr_model = lr_result["model"]
    lr_path = output_dir / "logistic_regression.joblib"
    lr_model.save(lr_path)
    print(f"  Saved to: {lr_path}")

    # 3. Random Forest
    print("\n--- Random Forest ---")
    rf_result = train_random_forest(X_train, y_train, X_val, y_val, X_test, y_test, feature_names)
    results["random_forest"] = rf_result["test_metrics"]
    print(f"  Accuracy: {results['random_forest']['accuracy']:.2%}")
    print(f"  Precision: {results['random_forest']['precision']:.2%}")
    print(f"  Recall: {results['random_forest']['recall']:.2%}")
    print(f"  F1: {results['random_forest']['f1_score']:.2%}")
    print(f"  PR-AUC: {results['random_forest']['pr_auc']:.3f}")
    print(f"  FPR: {results['random_forest']['false_positive_rate']:.2%}")
    print(f"  FNR: {results['random_forest']['false_negative_rate']:.2%}")

    # Feature importance
    importance = rf_result["model"].get_feature_importance()
    sorted_importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))
    print("  Feature importance:")
    for feat, imp in sorted_importance.items():
        print(f"    {feat}: {imp:.4f}")

    # Save RF model
    rf_model = rf_result["model"]
    rf_path = output_dir / "random_forest.joblib"
    rf_model.save(rf_path)
    print(f"  Saved to: {rf_path}")

    # Compare models
    print("\n--- Model Comparison ---")
    print(f"  Baseline F1:           {baseline_metrics['f1_score']:.4f}")
    print(f"  Logistic Regression:   {results['logistic_regression']['f1_score']:.4f}")
    print(f"  Random Forest:         {results['random_forest']['f1_score']:.4f}")

    best_f1 = max(baseline_metrics["f1_score"], results["logistic_regression"]["f1_score"], results["random_forest"]["f1_score"])
    ml_beats = best_f1 > baseline_metrics["f1_score"]
    print(f"\n  ML beats baseline: {ml_beats}")

    return results


def main():
    """Main training pipeline."""
    output_dir = Path("models")
    output_dir.mkdir(exist_ok=True)

    # Also create data directory
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    # Generate dataset
    train_df, val_df, test_df, config = generate_synthetic_dataset(
        n_runs=15,
        samples_per_run=40,
        seed=42
    )

    # Save datasets
    train_df.to_csv(data_dir / "train.csv", index=False)
    val_df.to_csv(data_dir / "val.csv", index=False)
    test_df.to_csv(data_dir / "test.csv", index=False)
    with open(data_dir / "dataset_config.json", "w") as f:
        json.dump(config.to_dict(), f, indent=2)

    print(f"\nDatasets saved to {data_dir}/")

    # Train and evaluate models
    results = train_and_evaluate_models(
        train_df, val_df, test_df, config, output_dir
    )

    # Save results
    results_path = output_dir / "training_results.json"
    serializable_results = {
        "baseline": results["baseline"],
        "logistic_regression": results["logistic_regression"],
        "random_forest": results["random_forest"],
    }
    with open(results_path, "w") as f:
        json.dump(serializable_results, f, indent=2)

    print(f"\nResults saved to {results_path}")

    # Summary
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Models saved to: {output_dir}/")
    print("  - logistic_regression.joblib")
    print("  - random_forest.joblib")
    print("  - training_results.json")


if __name__ == "__main__":
    main()