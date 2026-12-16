"""Conventional scikit-learn baselines with trajectory-level leakage guards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.features.feature_extraction import OBSERVABLE_FEATURE_COLUMNS

FORBIDDEN_LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        "track_id",
        "motion_model",
        "diffusion_coefficient",
        "velocity",
        "direction_angle",
        "confinement_strength",
        "confinement_center",
        "confinement_center_x",
        "confinement_center_y",
        "characteristic_confinement_scale",
        "waiting_time_exponent",
        "min_waiting_time",
        "jump_scale",
        "subdiffusion_mechanism",
        "state_labels",
        "state_label",
        "transition_matrix",
        "state_definitions",
        "true_positions",
        "x_true",
        "y_true",
        "seed",
        "localization_noise_std",
        "initial_x",
        "initial_y",
        "initial_position",
    }
)


@dataclass(frozen=True)
class TrajectorySplit:
    """Result of splitting feature rows strictly by trajectory identifier."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    train_track_ids: tuple[object, ...]
    test_track_ids: tuple[object, ...]
    was_stratified: bool


def select_observable_features(
    features_df: pd.DataFrame,
    feature_columns: Sequence[str] | None = None,
) -> list[str]:
    """Validate and return observable feature column names without leakage."""
    if feature_columns is None:
        selected = [
            col for col in OBSERVABLE_FEATURE_COLUMNS if col in features_df.columns
        ]
    else:
        selected = list(feature_columns)

    if not selected:
        raise ValueError("No observable feature columns found in features_df.")

    leaked = [col for col in selected if col in FORBIDDEN_LEAKAGE_COLUMNS]
    if leaked:
        raise ValueError(
            f"Potential ground-truth or identifier leakage detected in feature "
            f"columns: {leaked}."
        )

    missing = [col for col in selected if col not in features_df.columns]
    if missing:
        raise KeyError(f"Requested feature column(s) missing from DataFrame: {missing}.")

    return selected


def split_trajectories_train_test(
    features_df: pd.DataFrame,
    labels: pd.Series | Sequence[str],
    *,
    track_ids: pd.Series | Sequence[object] | None = None,
    feature_columns: Sequence[str] | None = None,
    test_size: float = 0.25,
    random_state: int = 42,
    stratify: bool = True,
) -> TrajectorySplit:
    """Split samples into train and test partitions keeping whole tracks intact.

    All rows belonging to a given ``track_id`` are guaranteed to stay together in
    either the training or test partition. Stratification is applied across
    unique tracks when class counts permit.
    """
    if len(features_df) != len(labels):
        raise ValueError(
            f"features_df ({len(features_df)}) and labels ({len(labels)}) lengths differ."
        )

    selected_cols = select_observable_features(features_df, feature_columns)
    X_obs = features_df[selected_cols].copy()
    y_series = pd.Series(labels, index=features_df.index, name="label")

    if track_ids is not None:
        groups = pd.Series(track_ids, index=features_df.index, name="track_id")
    elif "track_id" in features_df.columns:
        groups = features_df["track_id"]
    else:
        raise ValueError(
            "Trajectory-level splitting requires 'track_id' column in features_df "
            "or explicit 'track_ids' argument."
        )

    unique_tracks = pd.DataFrame({"track_id": groups, "label": y_series}).drop_duplicates(
        subset=["track_id"]
    )
    # Check that no single track_id carries conflicting labels.
    label_nunique = (
        pd.DataFrame({"track_id": groups, "label": y_series})
        .groupby("track_id", sort=False)["label"]
        .nunique()
    )
    if (label_nunique > 1).any():
        raise ValueError(
            "A single track_id has multiple conflicting labels; use per-track labels."
        )

    n_tracks = len(unique_tracks)
    if n_tracks < 2:
        raise ValueError("Need at least 2 distinct trajectories to split train and test.")

    track_id_arr = unique_tracks["track_id"].to_numpy()
    track_label_arr = unique_tracks["label"].to_numpy()
    class_counts = pd.Series(track_label_arr).value_counts()
    n_classes = len(class_counts)
    n_test_est = (
        int(round(n_tracks * test_size)) if isinstance(test_size, float) else int(test_size)
    )
    n_train_est = n_tracks - n_test_est

    can_stratify = (
        stratify
        and n_classes >= 2
        and int(class_counts.min()) >= 2
        and n_test_est >= n_classes
        and n_train_est >= n_classes
    )

    if stratify and not can_stratify:
        warnings.warn(
            "Stratified split skipped because at least one class has fewer than "
            "2 trajectories or split size is smaller than the number of classes.",
            RuntimeWarning,
            stacklevel=2,
        )

    if can_stratify:
        train_ids, test_ids = train_test_split(
            track_id_arr,
            test_size=test_size,
            random_state=random_state,
            stratify=track_label_arr,
        )
    else:
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state
        )
        train_idx, test_idx = next(
            splitter.split(X_obs, y_series, groups=groups)
        )
        train_ids = pd.unique(groups.iloc[train_idx])
        test_ids = pd.unique(groups.iloc[test_idx])

    train_id_set = set(train_ids.tolist())
    test_id_set = set(test_ids.tolist())
    assert train_id_set.isdisjoint(test_id_set), "Track leakage between train and test!"

    train_mask = groups.isin(train_id_set)
    test_mask = groups.isin(test_id_set)

    return TrajectorySplit(
        X_train=X_obs.loc[train_mask].copy(),
        X_test=X_obs.loc[test_mask].copy(),
        y_train=y_series.loc[train_mask].copy(),
        y_test=y_series.loc[test_mask].copy(),
        train_track_ids=tuple(train_ids.tolist()),
        test_track_ids=tuple(test_ids.tolist()),
        was_stratified=can_stratify,
    )


class ClassicalMotionBaseline:
    """Scikit-learn baseline classifier with train-only preprocessing."""

    def __init__(
        self,
        *,
        model_type: Literal["random_forest", "svm"],
        random_state: int = 42,
        feature_columns: Sequence[str] | None = None,
        n_estimators: int = 200,
        max_depth: int | None = None,
        svm_c: float = 1.0,
        svm_gamma: str | float = "scale",
        class_weight: str | dict | None = "balanced",
    ) -> None:
        self.model_type = model_type
        self.random_state = int(random_state)
        self.feature_columns = list(feature_columns) if feature_columns is not None else None
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.svm_c = float(svm_c)
        self.svm_gamma = svm_gamma
        self.class_weight = class_weight

        self.selected_features_: list[str] = []
        self.dropped_all_nan_features_: list[str] = []
        self.classes_: np.ndarray = np.empty(0, dtype=object)
        self.pipeline_: Pipeline | None = None

    def _build_pipeline(self) -> Pipeline:
        if self.model_type == "random_forest":
            estimator = RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                class_weight=self.class_weight,
                random_state=self.random_state,
            )
            return Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("classifier", estimator),
                ]
            )
        if self.model_type == "svm":
            estimator = SVC(
                C=self.svm_c,
                kernel="rbf",
                gamma=self.svm_gamma,
                class_weight=self.class_weight,
                probability=True,
                random_state=self.random_state,
            )
            return Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("classifier", estimator),
                ]
            )
        raise ValueError(
            f"Unsupported model_type {self.model_type!r}. Expected 'random_forest' or 'svm'."
        )

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series | Sequence[str],
    ) -> ClassicalMotionBaseline:
        """Fit preprocessing and classifier strictly on training features."""
        candidate_cols = select_observable_features(X_train, self.feature_columns)
        X_cand = X_train[candidate_cols].astype(np.float64)

        valid_cols: list[str] = []
        dropped_cols: list[str] = []
        for col in candidate_cols:
            if np.any(np.isfinite(X_cand[col].to_numpy(dtype=np.float64))):
                valid_cols.append(col)
            else:
                dropped_cols.append(col)

        if not valid_cols:
            raise ValueError(
                "All candidate feature columns in X_train are entirely NaN/non-finite."
            )

        self.selected_features_ = valid_cols
        self.dropped_all_nan_features_ = dropped_cols
        self.pipeline_ = self._build_pipeline()
        y_arr = pd.Series(y_train).to_numpy()
        self.pipeline_.fit(X_cand[valid_cols], y_arr)
        self.classes_ = self.pipeline_.named_steps["classifier"].classes_
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict motion classes for observable features using fitted pipeline."""
        if self.pipeline_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        select_observable_features(X, self.selected_features_)
        X_sub = X[self.selected_features_].astype(np.float64)
        return self.pipeline_.predict(X_sub)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities for observable features."""
        if self.pipeline_ is None:
            raise RuntimeError("Model must be fitted before calling predict_proba().")
        select_observable_features(X, self.selected_features_)
        X_sub = X[self.selected_features_].astype(np.float64)
        return self.pipeline_.predict_proba(X_sub)


def build_random_forest_baseline(
    *,
    random_state: int = 42,
    n_estimators: int = 200,
    max_depth: int | None = None,
    feature_columns: Sequence[str] | None = None,
) -> ClassicalMotionBaseline:
    """Create a configured Random Forest baseline classifier."""
    return ClassicalMotionBaseline(
        model_type="random_forest",
        random_state=random_state,
        n_estimators=n_estimators,
        max_depth=max_depth,
        feature_columns=feature_columns,
    )


def build_svm_baseline(
    *,
    random_state: int = 42,
    svm_c: float = 1.0,
    svm_gamma: str | float = "scale",
    feature_columns: Sequence[str] | None = None,
) -> ClassicalMotionBaseline:
    """Create a configured RBF-kernel Support Vector Machine baseline classifier."""
    return ClassicalMotionBaseline(
        model_type="svm",
        random_state=random_state,
        svm_c=svm_c,
        svm_gamma=svm_gamma,
        feature_columns=feature_columns,
    )
