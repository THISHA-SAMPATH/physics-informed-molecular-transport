"""Focused unit tests for Phase 3 rule-based and classical ML baselines."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.baselines import (
    CATEGORY_ANOMALOUS_AMBIGUOUS,
    CATEGORY_BROWNIAN_LIKE,
    CATEGORY_CONFINED_LIKE,
    CATEGORY_DIRECTED_LIKE,
    RuleThresholds,
    build_random_forest_baseline,
    classify_track_rule_based,
    run_trajectory_split_benchmark,
    select_observable_features,
    split_trajectories_train_test,
)
from src.features import extract_trajectory_features
from src.simulation import (
    BrownianParams,
    ConfinedParams,
    DirectedParams,
    MOTION_BROWNIAN,
    MOTION_CONFINED,
    MOTION_DIRECTED,
    SimulationConfig,
    simulate_mixed_dataset,
)


class TestRuleBasedBaseline(unittest.TestCase):
    """Tests for transparent rule-based coarse categorization."""

    def test_rule_categories_and_custom_thresholds(self) -> None:
        directed_row = {
            "num_observations": 30,
            "anomalous_exponent_alpha": 1.8,
            "anomalous_fit_r2": 0.96,
            "trajectory_efficiency": 0.8,
            "directional_persistence": 0.7,
            "zero_step_fraction": 0.0,
        }
        self.assertEqual(
            classify_track_rule_based(directed_row), CATEGORY_DIRECTED_LIKE
        )

        confined_row = {
            "num_observations": 30,
            "anomalous_exponent_alpha": 0.3,
            "anomalous_fit_r2": 0.85,
            "trajectory_efficiency": 0.1,
            "directional_persistence": -0.1,
            "zero_step_fraction": 0.0,
        }
        self.assertEqual(
            classify_track_rule_based(confined_row), CATEGORY_CONFINED_LIKE
        )

        brownian_row = {
            "num_observations": 30,
            "anomalous_exponent_alpha": 1.0,
            "anomalous_fit_r2": 0.92,
            "trajectory_efficiency": 0.2,
            "directional_persistence": 0.0,
            "zero_step_fraction": 0.0,
        }
        self.assertEqual(
            classify_track_rule_based(brownian_row), CATEGORY_BROWNIAN_LIKE
        )

        short_row = {
            "num_observations": 4,
            "anomalous_exponent_alpha": 1.0,
            "anomalous_fit_r2": 0.9,
            "trajectory_efficiency": 0.3,
        }
        self.assertEqual(
            classify_track_rule_based(short_row), CATEGORY_ANOMALOUS_AMBIGUOUS
        )

        permissive_cfg = RuleThresholds(min_observations_for_classification=3)
        self.assertEqual(
            classify_track_rule_based(short_row, thresholds=permissive_cfg),
            CATEGORY_BROWNIAN_LIKE,
        )


class TestLeakagePreventionAndSplitting(unittest.TestCase):
    """Tests for trajectory-level split integrity, leakage blocking, and reproducibility."""

    def test_forbidden_leakage_columns_blocked(self) -> None:
        df = pd.DataFrame(
            {
                "track_id": [1, 2],
                "num_observations": [20, 20],
                "mean_step_length": [0.2, 0.5],
                "diffusion_coefficient": [0.3, 0.8],
                "motion_model": ["brownian", "directed"],
            }
        )
        with self.assertRaises(ValueError):
            select_observable_features(
                df, feature_columns=["mean_step_length", "diffusion_coefficient"]
            )

        with self.assertRaises(ValueError):
            select_observable_features(
                df, feature_columns=["mean_step_length", "motion_model"]
            )

        rf = build_random_forest_baseline(
            feature_columns=["mean_step_length", "track_id"]
        )
        with self.assertRaises(ValueError):
            rf.fit(df, ["brownian", "directed"])

    def test_grouped_rows_keep_all_track_observations_in_one_partition(self) -> None:
        # Deliberately pass multiple rows per track_id (e.g., windowed samples).
        rows = []
        labels = []
        for tid in range(1, 13):
            cls_label = "brownian" if tid <= 6 else "directed"
            for _ in range(3):
                rows.append(
                    {
                        "track_id": tid,
                        "num_observations": 20,
                        "mean_step_length": 0.2 if cls_label == "brownian" else 0.9,
                        "trajectory_efficiency": 0.2 if cls_label == "brownian" else 0.85,
                    }
                )
                labels.append(cls_label)

        grouped_df = pd.DataFrame(rows)
        split = split_trajectories_train_test(
            grouped_df,
            labels,
            feature_columns=["num_observations", "mean_step_length", "trajectory_efficiency"],
            test_size=0.25,
            random_state=42,
        )
        self.assertTrue(set(split.train_track_ids).isdisjoint(set(split.test_track_ids)))
        self.assertEqual(len(split.X_train) + len(split.X_test), len(grouped_df))

    def test_benchmark_reproducibility_and_missing_feature_imputation(self) -> None:
        configs = [
            SimulationConfig(
                motion_model=MOTION_BROWNIAN,
                params=BrownianParams(diffusion_coefficient=0.3),
                num_trajectories=8,
                num_observations=35,
                dt=0.05,
                seed=10,
            ),
            SimulationConfig(
                motion_model=MOTION_DIRECTED,
                params=DirectedParams(
                    diffusion_coefficient=0.05, velocity=1.8, direction_angle=0.4
                ),
                num_trajectories=8,
                num_observations=35,
                dt=0.05,
                seed=20,
            ),
            SimulationConfig(
                motion_model=MOTION_CONFINED,
                params=ConfinedParams(
                    diffusion_coefficient=0.35, confinement_strength=4.0
                ),
                num_trajectories=8,
                num_observations=35,
                dt=0.05,
                seed=30,
            ),
        ]
        sim = simulate_mixed_dataset(configs)
        features_df = extract_trajectory_features(sim.dataset)
        # Inject missing feature values to exercise train-only median imputation.
        features_df.loc[0, "directional_persistence"] = np.nan
        features_df.loc[5, "anomalous_exponent_alpha"] = np.nan
        labels = sim.ground_truth_dataframe()["motion_model"]

        report_a = run_trajectory_split_benchmark(
            features_df, labels, test_size=0.25, random_state=99
        )
        report_b = run_trajectory_split_benchmark(
            features_df, labels, test_size=0.25, random_state=99
        )

        self.assertTrue(
            set(report_a.split.train_track_ids).isdisjoint(
                set(report_a.split.test_track_ids)
            )
        )
        pd.testing.assert_frame_equal(
            report_a.comparison_table, report_b.comparison_table
        )
        for model_name in ("random_forest", "svm_rbf", "rule_based_coarse"):
            self.assertIn(model_name, report_a.evaluations)
            self.assertIn("macro_f1", report_a.comparison_table.columns)


if __name__ == "__main__":
    unittest.main()
