"""Simulation data collection for ML training.

This module provides tools to:
- Run simulation scenarios and collect telemetry
- Generate labeled datasets with proper future-failure labels
- Store simulation runs for offline training

Author: ML Implementation Engineer
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Any, Optional
import pickle

# We need to import from the sim package
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from sim.engine import MeshSimulationEngine
from .telemetry import (
    TelemetryRecorder,
    get_telemetry_recorder,
    reset_telemetry,
    extract_link_features,
)


@dataclass
class SimulationRun:
    """A complete simulation run with metadata."""
    run_id: str
    topology: str
    scenario_name: str
    seed: int
    tick_count: int
    metrics: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "topology": self.topology,
            "scenario_name": self.scenario_name,
            "seed": self.seed,
            "tick_count": self.tick_count,
            "metrics": self.metrics,
        }


class SimulationCollector:
    """Collects simulation data for ML training."""

    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = Path(output_dir) if output_dir else Path("data/runs")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.runs: List[SimulationRun] = []

    def run_scenario(
        self,
        run_id: str,
        topology: str = "demo",
        seed: int = 42,
        scenario_sequence: Optional[List[str]] = None,
        tick_count: int = 50
    ) -> SimulationRun:
        """Run a simulation scenario and collect data.

        Args:
            run_id: Unique identifier for this run
            topology: Topology name (demo, medium, scale60, scale100)
            seed: Random seed for reproducibility
            scenario_sequence: List of scenario actions to apply
            tick_count: Number of simulation ticks to run

        Returns:
            SimulationRun with metadata
        """
        from sim.radio import LinkState

        # Reset telemetry recorder
        reset_telemetry()

        # Create and configure engine
        engine = MeshSimulationEngine()

        # Load topology
        engine.load_topology(topology, seed=seed)

        # Track link states per tick for feature extraction
        link_states_per_tick: Dict[int, Dict[tuple, LinkState]] = {}

        # Run simulation
        for t in range(tick_count):
            engine.step()

            # Store link states at each tick
            link_states = {}
            for key, link in engine.radio.links.items():
                link_states[key] = link
            link_states_per_tick[t] = link_states

            # Record telemetry from radio outcomes
            # We need to capture TX/ACK events
            for link_key, link in link_states.items():
                # Record successful ACKs
                if link.ack_count > 0:
                    telemetry = get_telemetry_recorder()
                    # Note: The simulator doesn't expose per-packet success,
                    # so we record synthetic outcomes based on ack_count vs tx_count
                    pass  # Telemetry recording needs to be done in engine

        # Collect final metrics
        metrics = engine.metrics.summary()
        metrics["final_state"] = engine.get_state()

        # Create run record
        run = SimulationRun(
            run_id=run_id,
            topology=topology,
            scenario_name="custom" if not scenario_sequence else scenario_sequence[0] if scenario_sequence else "custom",
            seed=seed,
            tick_count=tick_count,
            metrics=metrics
        )

        # Save run data
        self._save_run(run, engine)
        self.runs.append(run)

        return run

    def _save_run(self, run: SimulationRun, engine: MeshSimulationEngine):
        """Save simulation run data to disk."""
        # Save metadata as JSON
        meta_path = self.output_dir / f"{run.run_id}_metadata.json"
        with open(meta_path, "w") as f:
            json.dump(run.to_dict(), f, indent=2, default=str)

        # Save engine state for later processing
        state_path = self.output_dir / f"{run.run_id}_state.pkl"
        with open(state_path, "wb") as f:
            pickle.dump({
                "simulation_time": engine.sim_time,
                "tick_count": engine.tick_count,
                "nodes": {nid: n.to_dict() for nid, n in engine.nodes.items()},
                "links": engine.radio.export_links(),
                "history": list(engine.metrics.history),
                "radio_in_flight": engine.radio.in_flight,
            }, f)

    def load_runs(self) -> List[SimulationRun]:
        """Load saved simulation runs."""
        self.runs = []
        for meta_file in self.output_dir.glob("*_metadata.json"):
            with open(meta_file, "r") as f:
                data = json.load(f)
                run = SimulationRun(**data)
                self.runs.append(run)
        return self.runs


def generate_sample_dataset(output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Generate a sample dataset from multiple simulation scenarios.

    This creates training data by running various scenarios and extracting
    features with proper future-failure labels.
    """
    import numpy as np
    import pandas as pd

    from src.dataset import DatasetGenerator, DatasetConfig, reset_telemetry
    from src.telemetry import get_telemetry_recorder

    output_dir = Path(output_dir) if output_dir else Path("data")
    output_dir.mkdir(parents=True, exist_ok=True)

    config = DatasetConfig()
    generator = DatasetGenerator(config)

    # Define scenarios to run
    scenarios = [
        ("normal_run_001", 30, "normal"),  # Normal operation
        ("failure_run_001", 30, "kill_f1"),  # F1 failure scenario
        ("recovery_run_001", 35, "kill_then_restore"),  # Kill and restore
    ]

    runs_data = []

    for run_id, tick_count, scenario in scenarios:
        reset_telemetry()
        engine = MeshSimulationEngine()
        engine.load_topology("demo", seed=hash(run_id) % 10000)

        # Run simulation with scenario
        for t in range(tick_count):
            if scenario == "kill_f1" and t == 10:
                engine.run_scenario("kill_f1")
            if scenario == "kill_then_restore" and t == 8:
                engine.run_scenario("kill_f1")
            if scenario == "kill_then_restore" and t == 20:
                engine.run_scenario("restore_f1")

            engine.step()

        # Process this run
        n_samples = generator.process_simulation_run(run_id, engine, scenario)
        runs_data.append({
            "run_id": run_id,
            "scenario": scenario,
            "samples": n_samples
        })

    # Build and split dataset
    df = generator.build_dataframe()
    validation_report = generator.validate_dataset(df)

    if df.empty:
        print("Warning: Generated empty dataset")
        return {
            "runs": runs_data,
            "validation": validation_report,
            "train_size": 0,
            "val_size": 0,
            "test_size": 0,
        }

    train_df, val_df, test_df = generator.split_by_run(df)

    # Save datasets
    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)

    # Save full dataset and config
    df.to_csv(output_dir / "full_dataset.csv", index=False)
    with open(output_dir / "dataset_config.json", "w") as f:
        json.dump(config.to_dict(), f, indent=2)

    return {
        "runs": runs_data,
        "validation": validation_report,
        "train_size": len(train_df),
        "val_size": len(val_df),
        "test_size": len(test_df),
    }