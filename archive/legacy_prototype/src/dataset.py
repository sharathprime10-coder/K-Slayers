"""Dataset generation and management for link failure prediction.

This module provides:
- Feature extraction from simulation telemetry
- Proper future-failure label generation (10-second lookahead)
- Train/validation/test split by independent simulation run
- Dataset validation and quality checks

Author: ML Implementation Engineer
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, TYPE_CHECKING
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

if TYPE_CHECKING:
    from sim.engine import MeshSimulationEngine

# Import telemetry module
from .telemetry import (
    TelemetryRecorder,
    get_telemetry_recorder,
    reset_telemetry,
    extract_link_features,
)


@dataclass
class DatasetConfig:
    """Configuration for dataset generation."""
    # Label generation parameters
    lookahead_seconds: int = 10  # Future window for failure prediction
    pdr_threshold: float = 0.60  # Rolling PDR threshold for unreliability
    fail_streak_threshold: int = 3  # Consecutive failures threshold
    window_size: int = 5  # Seconds for rolling window calculations

    # Split ratios
    train_ratio: float = 0.60
    val_ratio: float = 0.20
    test_ratio: float = 0.20

    # Random seed for reproducibility
    random_seed: int = 42

    # Feature selection
    feature_names: List[str] = None

    def __post_init__(self):
        if self.feature_names is None:
            self.feature_names = [
                "rssi",
                "rssi_norm",
                "pdr",
                "effective_loss",
                "fail_streak",
                "fail_streak_norm",
                "missed_acks",
                "avg_latency",
                "latency_variation",
                "link_utilization",
                "tx_count",
                "ack_count",
                "node_queue_length",
            ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lookahead_seconds": self.lookahead_seconds,
            "pdr_threshold": self.pdr_threshold,
            "fail_streak_threshold": self.fail_streak_threshold,
            "window_size": self.window_size,
            "train_ratio": self.train_ratio,
            "val_ratio": self.val_ratio,
            "test_ratio": self.test_ratio,
            "random_seed": self.random_seed,
            "feature_names": self.feature_names,
        }


class DatasetGenerator:
    """Generates labeled datasets from simulation runs."""

    def __init__(self, config: Optional[DatasetConfig] = None):
        self.config = config or DatasetConfig()
        self.samples: List[Dict[str, Any]] = []
        self.run_ids: List[str] = []

    def process_simulation_run(
        self,
        run_id: str,
        engine: Any,  # MeshSimulationEngine
        scenario_name: str = "custom"
    ) -> int:
        """Process a completed simulation run and extract labeled samples.

        Args:
            run_id: Unique identifier for this simulation run
            engine: Completed MeshSimulationEngine instance
            scenario_name: Name of the scenario (for metadata)

        Returns:
            Number of samples extracted from this run
        """
        from sim.radio import LinkState

        telemetry = get_telemetry_recorder()
        tick_count = int(engine.sim_time) if engine.sim_time > 0 else 10

        samples_extracted = 0

        # Iterate through each tick in the simulation
        for tick in range(1, tick_count - self.config.lookahead_seconds + 1):
            # Get all links at this tick
            for link_key, link_state in engine.radio.links.items():
                src, dst = link_key

                # Check if both endpoints are alive
                src_node = engine.nodes.get(src)
                dst_node = engine.nodes.get(dst)

                if not src_node or not dst_node:
                    continue
                if not src_node.alive or not dst_node.alive:
                    continue

                # Extract features at prediction time
                features = extract_link_features(
                    src=src,
                    dst=dst,
                    tick=tick,
                    link_state=link_state,
                    telemetry=telemetry,
                    min_battery=min(src_node.battery_pct, dst_node.battery_pct)
                )

                # Add endpoint context
                features["src_node"] = src
                features["dst_node"] = dst
                features["tick"] = tick
                features["scenario"] = scenario_name
                features["run_id"] = run_id

                # Get node queue lengths
                features["src_queue_len"] = float(len(src_node.buffer))
                features["dst_queue_len"] = float(len(dst_node.buffer))
                features["node_queue_length"] = (features["src_queue_len"] + features["dst_queue_len"]) / 2

                # Calculate future-failure label
                label = self._calculate_label_for_link(
                    src=src,
                    dst=dst,
                    prediction_tick=tick,
                    engine=engine
                )

                # Skip unobserved links (no transmissions in lookahead window)
                if label == -1:
                    continue

                features["failure_within_10s"] = label

                self.samples.append(features)
                self.run_ids.append(run_id)
                samples_extracted += 1

        return samples_extracted

    def _calculate_label_for_link(
        self,
        src: str,
        dst: str,
        prediction_tick: int,
        engine: Any
    ) -> int:
        """Calculate the failure label for a link at a prediction time.

        Returns:
            1 if failure within lookahead, 0 if healthy, -1 if unobserved
        """
        from sim.radio import LinkState

        telemetry = get_telemetry_recorder()
        lookahead = self.config.lookahead_seconds
        window_end = prediction_tick + lookahead

        # Get telemetry for this link
        tel = telemetry.get_link_telemetry(src, dst)
        if tel is None:
            return -1

        # Check if there were any transmissions in the lookahead window
        window_records = [tx for tx in tel.tx_history
                         if prediction_tick < tx.tick <= window_end]

        if not window_records:
            # No transmissions in window - unobserved
            return -1

        # Calculate PDR in window
        successes = sum(1 for tx in window_records if tx.success)
        window_pdr = successes / len(window_records)

        # Check fail streak in window
        max_streak_in_window = 0
        current_streak = 0
        for tx in window_records:
            if not tx.success:
                current_streak += 1
                max_streak_in_window = max(max_streak_in_window, current_streak)
            else:
                current_streak = 0

        # Apply failure criterion from architecture doc
        # Unreliable = rolling PDR < 0.60 over 5 seconds OR 3+ consecutive failures
        if window_pdr < self.config.pdr_threshold:
            return 1
        if max_streak_in_window >= self.config.fail_streak_threshold:
            return 1

        return 0

    def build_dataframe(self) -> pd.DataFrame:
        """Build a pandas DataFrame from collected samples."""
        if not self.samples:
            return pd.DataFrame()

        df = pd.DataFrame(self.samples)

        # Ensure proper types
        df["failure_within_10s"] = df["failure_within_10s"].astype(int)
        df["timestamp"] = df["tick"]

        return df

    def split_by_run(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split dataset by simulation run (not random rows).

        This prevents data leakage from same scenario appearing in multiple splits.
        """
        gss = GroupShuffleSplit(
            n_splits=1,
            train_size=self.config.train_ratio,
            random_state=self.config.random_seed
        )

        groups = df["run_id"].values
        train_idx, temp_idx = next(gss.split(df, groups=groups))

        # Split temp into val and test
        val_ratio = self.config.val_ratio / (self.config.val_ratio + self.config.test_ratio)
        gss2 = GroupShuffleSplit(
            n_splits=1,
            train_size=val_ratio,
            random_state=self.config.random_seed + 1
        )

        val_idx, test_idx = next(gss2.split(df.iloc[temp_idx], groups=df.iloc[temp_idx]["run_id"].values))
        val_idx = temp_idx[val_idx]
        test_idx = temp_idx[test_idx]

        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)

        return train_df, val_df, test_df

    def validate_dataset(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Validate dataset quality and report issues."""
        report = {
            "total_samples": len(df),
            "label_distribution": {},
            "feature_statistics": {},
            "issues": [],
        }

        if df.empty:
            report["issues"].append("Dataset is empty")
            return report

        # Check label distribution
        label_counts = df["failure_within_10s"].value_counts().to_dict()
        report["label_distribution"] = {
            "healthy": label_counts.get(0, 0),
            "failure": label_counts.get(1, 0),
            "unobserved_skipped": 0,
        }

        # Check for class imbalance
        if report["label_distribution"]["failure"] == 0:
            report["issues"].append("No failure samples in dataset")
        if report["label_distribution"]["healthy"] == 0:
            report["issues"].append("No healthy samples in dataset")

        # Feature statistics
        numeric_features = [c for c in self.config.feature_names if c in df.columns]
        for feat in numeric_features:
            if feat in df.columns:
                report["feature_statistics"][feat] = {
                    "min": float(df[feat].min()),
                    "max": float(df[feat].max()),
                    "mean": float(df[feat].mean()),
                    "std": float(df[feat].std()),
                    "missing": int(df[feat].isna().sum()),
                }

        # Check for missing features
        for feat in self.config.feature_names:
            if feat not in df.columns:
                report["issues"].append(f"Missing feature column: {feat}")

        return report

    def clear(self):
        """Clear all collected samples."""
        self.samples.clear()
        self.run_ids.clear()


def generate_dataset_from_runs(
    runs: List[Tuple[str, Any, str]]  # List of (run_id, engine, scenario_name)
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, DatasetConfig]:
    """Generate train/val/test splits from multiple simulation runs.

    Args:
        runs: List of tuples (run_id, completed_engine, scenario_name)

    Returns:
        (train_df, val_df, test_df, config)
    """
    reset_telemetry()  # Start fresh
    config = DatasetConfig()
    generator = DatasetGenerator(config)

    for run_id, engine, scenario_name in runs:
        generator.process_simulation_run(run_id, engine, scenario_name)

    df = generator.build_dataframe()
    validation_report = generator.validate_dataset(df)

    if validation_report["issues"]:
        print(f"Dataset validation warnings: {validation_report['issues']}")

    train_df, val_df, test_df = generator.split_by_run(df)

    return train_df, val_df, test_df, config, validation_report


def save_dataset(df: pd.DataFrame, path: Path) -> None:
    """Save dataset to CSV file."""
    df.to_csv(path, index=False)


def load_dataset(path: Path) -> pd.DataFrame:
    """Load dataset from CSV file."""
    return pd.read_csv(path)


def get_feature_matrix(df: pd.DataFrame, feature_names: List[str]) -> np.ndarray:
    """Extract feature matrix and labels from DataFrame."""
    X = df[feature_names].values
    y = df["failure_within_10s"].values
    return X, y