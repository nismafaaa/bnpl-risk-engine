"""
BNPL Risk Engine: Monitoring Module
=====================================
Implements drift detection and model monitoring utilities:
- Population Stability Index (PSI) for distribution drift
- Characteristic Stability Index (CSI) for feature drift
- Score distribution monitoring

PSI Interpretation:
- PSI < 0.1: No significant change (stable)
- 0.1 <= PSI < 0.25: Moderate change (monitor)
- PSI >= 0.25: Significant change (retrain recommended)

Author: Senior ML Engineer
Date: 2025
"""

import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

def calculate_psi(
    expected: Union[np.ndarray, pd.Series, List],
    actual: Union[np.ndarray, pd.Series, List],
    buckets: int = 10,
    bucket_type: str = "quantile"
) -> float:
    """
    Calculate Population Stability Index (PSI) between two distributions.

    PSI measures how much a distribution has shifted from a baseline.
    It's commonly used in credit risk to detect model drift.

    Formula:
        PSI = Σ (Actual% - Expected%) × ln(Actual% / Expected%)

    Args:
        expected: Baseline distribution (e.g., training scores)
        actual: Current distribution (e.g., production scores)
        buckets: Number of buckets for binning (default: 10)
        bucket_type: "quantile" for equal-frequency or "bins" for equal-width

    Returns:
        PSI value (float)

    Interpretation:
        PSI < 0.1: No significant change
        0.1 <= PSI < 0.25: Moderate change
        PSI >= 0.25: Significant change
    """
    expected = np.array(expected).flatten()
    actual = np.array(actual).flatten()

    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]

    if len(expected) == 0 or len(actual) == 0:
        raise ValueError("Expected and actual arrays cannot be empty")

    if bucket_type == "quantile":
        percentiles = np.linspace(0, 100, buckets + 1)
        boundaries = np.percentile(expected, percentiles)
        boundaries = np.unique(boundaries)
        if len(boundaries) < 3:
            boundaries = np.linspace(expected.min(), expected.max(), buckets + 1)
    else:
        boundaries = np.linspace(
            min(expected.min(), actual.min()),
            max(expected.max(), actual.max()),
            buckets + 1
        )

    expected_counts, _ = np.histogram(expected, bins=boundaries)
    actual_counts, _ = np.histogram(actual, bins=boundaries)

    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)

    epsilon = 1e-6
    expected_pct = np.clip(expected_pct, epsilon, 1 - epsilon)
    actual_pct = np.clip(actual_pct, epsilon, 1 - epsilon)

    psi_values = (actual_pct - expected_pct) * np.log(actual_pct / expected_pct)

    psi = np.sum(psi_values)

    return float(psi)

def calculate_psi_detailed(
    expected: Union[np.ndarray, pd.Series],
    actual: Union[np.ndarray, pd.Series],
    buckets: int = 10
) -> pd.DataFrame:
    """
    Calculate PSI with detailed breakdown by bucket.

    Args:
        expected: Baseline distribution
        actual: Current distribution
        buckets: Number of buckets

    Returns:
        DataFrame with PSI breakdown by bucket
    """
    expected = np.array(expected).flatten()
    actual = np.array(actual).flatten()

    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]

    percentiles = np.linspace(0, 100, buckets + 1)
    boundaries = np.percentile(expected, percentiles)
    boundaries = np.unique(boundaries)

    expected_counts, _ = np.histogram(expected, bins=boundaries)
    actual_counts, _ = np.histogram(actual, bins=boundaries)

    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)

    epsilon = 1e-6
    expected_pct_smooth = np.clip(expected_pct, epsilon, 1 - epsilon)
    actual_pct_smooth = np.clip(actual_pct, epsilon, 1 - epsilon)

    psi_values = (actual_pct_smooth - expected_pct_smooth) * np.log(actual_pct_smooth / expected_pct_smooth)

    result = pd.DataFrame({
        "bucket_min": boundaries[:-1],
        "bucket_max": boundaries[1:],
        "expected_count": expected_counts,
        "actual_count": actual_counts,
        "expected_pct": expected_pct,
        "actual_pct": actual_pct,
        "psi_contribution": psi_values
    })

    result["bucket_range"] = result.apply(
        lambda x: f"[{x['bucket_min']:.2f}, {x['bucket_max']:.2f})",
        axis=1
    )

    return result

def calculate_csi(
    expected: pd.DataFrame,
    actual: pd.DataFrame,
    features: List[str],
    buckets: int = 10
) -> pd.DataFrame:
    """
    Calculate Characteristic Stability Index (CSI) for multiple features.

    CSI is PSI applied to individual input features to detect feature drift.

    Args:
        expected: Baseline feature DataFrame
        actual: Current feature DataFrame
        features: List of feature column names
        buckets: Number of buckets per feature

    Returns:
        DataFrame with CSI scores per feature
    """
    results = []

    for feature in features:
        if feature not in expected.columns or feature not in actual.columns:
            continue

        try:
            csi = calculate_psi(
                expected[feature].dropna(),
                actual[feature].dropna(),
                buckets=buckets
            )

            if csi < 0.1:
                status = "Stable"
            elif csi < 0.25:
                status = "Monitor"
            else:
                status = "Drift Detected"

            results.append({
                "feature": feature,
                "csi": csi,
                "status": status
            })
        except Exception as e:
            results.append({
                "feature": feature,
                "csi": np.nan,
                "status": f"Error: {str(e)}"
            })

    return pd.DataFrame(results).sort_values("csi", ascending=False)

def interpret_psi(psi_value: float) -> Dict[str, Union[str, bool]]:
    """
    Interpret PSI value and provide recommendations.

    Args:
        psi_value: Calculated PSI score

    Returns:
        Dictionary with interpretation and recommendations
    """
    if psi_value < 0.1:
        return {
            "status": "STABLE",
            "severity": "low",
            "description": "No significant population shift detected.",
            "action": "Continue monitoring. No action required.",
            "should_retrain": False
        }
    elif psi_value < 0.25:
        return {
            "status": "MODERATE_SHIFT",
            "severity": "medium",
            "description": "Moderate population shift detected.",
            "action": "Increase monitoring frequency. Consider model recalibration.",
            "should_retrain": False
        }
    else:
        return {
            "status": "SIGNIFICANT_SHIFT",
            "severity": "high",
            "description": "Significant population shift detected.",
            "action": "Model retraining recommended. Investigate root cause.",
            "should_retrain": True
        }

class DriftMonitor:
    """
    Comprehensive drift monitoring for credit risk models.

    Tracks:
    - Score distribution (PSI)
    - Feature distributions (CSI)
    - Performance degradation
    """

    def __init__(
        self,
        baseline_scores: Union[np.ndarray, pd.Series] = None,
        baseline_features: pd.DataFrame = None,
        psi_threshold: float = 0.1,
        csi_threshold: float = 0.1
    ):
        self.baseline_scores = baseline_scores
        self.baseline_features = baseline_features
        self.psi_threshold = psi_threshold
        self.csi_threshold = csi_threshold

        self.monitoring_history: List[Dict] = []

    def set_baseline(
        self,
        scores: Union[np.ndarray, pd.Series],
        features: pd.DataFrame = None
    ):
        """Set baseline distributions from training/reference data."""
        self.baseline_scores = np.array(scores)
        if features is not None:
            self.baseline_features = features.copy()

        print(f"✓ Baseline set with {len(self.baseline_scores)} samples")

    def check_drift(
        self,
        current_scores: Union[np.ndarray, pd.Series],
        current_features: pd.DataFrame = None,
        date: datetime = None
    ) -> Dict:
        """
        Check for drift in current data vs baseline.

        Args:
            current_scores: Current model scores
            current_features: Current feature values
            date: Date of the check (for logging)

        Returns:
            Drift report dictionary
        """
        if self.baseline_scores is None:
            raise ValueError("Baseline not set. Call set_baseline() first.")

        date = date or datetime.now()

        score_psi = calculate_psi(self.baseline_scores, current_scores)
        score_interpretation = interpret_psi(score_psi)

        report = {
            "date": date.isoformat(),
            "score_psi": score_psi,
            "score_status": score_interpretation["status"],
            "should_retrain": score_interpretation["should_retrain"],
            "action": score_interpretation["action"]
        }

        if current_features is not None and self.baseline_features is not None:
            feature_cols = [
                col for col in current_features.columns
                if col in self.baseline_features.columns
                and current_features[col].dtype in [np.float64, np.int64, np.float32, np.int32]
            ]

            csi_report = calculate_csi(
                self.baseline_features,
                current_features,
                feature_cols
            )

            drifted_features = csi_report[csi_report["csi"] >= self.csi_threshold]["feature"].tolist()

            report["feature_csi"] = csi_report.to_dict(orient="records")
            report["drifted_features"] = drifted_features
            report["n_drifted_features"] = len(drifted_features)

        self.monitoring_history.append(report)

        return report

    def get_summary(self) -> pd.DataFrame:
        """Get summary of monitoring history."""
        if not self.monitoring_history:
            return pd.DataFrame()

        return pd.DataFrame(self.monitoring_history)

    def save_report(self, path: str, report: Dict):
        """Save drift report to JSON file."""
        import json

        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=str)

        print(f"✓ Saved drift report to {path}")

def demo_psi():
    """Demonstrate PSI calculation."""

    print("=" * 60)
    print("PSI (Population Stability Index) Demo")
    print("=" * 60)

    np.random.seed(42)
    baseline_scores = np.random.normal(650, 80, 10000)
    baseline_scores = np.clip(baseline_scores, 300, 850)

    stable_scores = np.random.normal(652, 78, 5000)
    stable_scores = np.clip(stable_scores, 300, 850)

    moderate_shift_scores = np.random.normal(620, 90, 5000)
    moderate_shift_scores = np.clip(moderate_shift_scores, 300, 850)

    significant_shift_scores = np.random.normal(550, 100, 5000)
    significant_shift_scores = np.clip(significant_shift_scores, 300, 850)

    print("\n>>> Baseline: μ=650, σ=80")
    print(f"    Samples: {len(baseline_scores):,}")

    scenarios = [
        ("Stable (μ=652)", stable_scores),
        ("Moderate Shift (μ=620)", moderate_shift_scores),
        ("Significant Shift (μ=550)", significant_shift_scores)
    ]

    print("\n>>> PSI Results:")
    print("-" * 50)

    for name, scores in scenarios:
        psi = calculate_psi(baseline_scores, scores)
        interpretation = interpret_psi(psi)

        print(f"\n  {name}:")
        print(f"    PSI = {psi:.4f}")
        print(f"    Status: {interpretation['status']}")
        print(f"    Action: {interpretation['action']}")

    print("\n>>> Detailed PSI Breakdown (Significant Shift):")
    detailed = calculate_psi_detailed(baseline_scores, significant_shift_scores)
    print(detailed[["bucket_range", "expected_pct", "actual_pct", "psi_contribution"]].to_string(index=False))

    print(f"\n  Total PSI: {detailed['psi_contribution'].sum():.4f}")

    return baseline_scores, significant_shift_scores

if __name__ == "__main__":
    demo_psi()
