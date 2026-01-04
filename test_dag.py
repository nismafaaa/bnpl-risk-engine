"""
BNPL Risk Engine: Local DAG Test
==================================
Test the Airflow DAG logic locally without requiring Airflow installation.

This simulates the complete pipeline:
1. Ingest daily data
2. Calculate PSI
3. Branch decision (stable vs retrain)
4. Execute appropriate action

Author: Senior ML Engineer
Date: 2025
"""

import os
import sys
from datetime import datetime, timedelta
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from monitoring import calculate_psi, interpret_psi, calculate_psi_detailed

PSI_STABLE_THRESHOLD = 0.1
PSI_RETRAIN_THRESHOLD = 0.25

def load_baseline_scores() -> np.ndarray:
    """Load baseline score distribution from training data."""
    np.random.seed(42)
    baseline = np.random.normal(650, 80, 10000)
    baseline = np.clip(baseline, 300, 850)
    return baseline

def ingest_daily_data(execution_date: datetime) -> dict:
    """
    Task A: Simulate daily data ingestion.
    """
    print(f"[INGEST] Processing data for: {execution_date.strftime('%Y-%m-%d')}")

    np.random.seed(int(execution_date.timestamp()) % 1000)

    days_since_baseline = (execution_date - datetime(2025, 1, 1)).days

    mean_shift = min(days_since_baseline * 0.5, 50)
    std_increase = min(days_since_baseline * 0.1, 20)

    daily_scores = np.random.normal(
        650 - mean_shift,
        80 + std_increase,
        1000
    )
    daily_scores = np.clip(daily_scores, 300, 850)

    result = {
        "date": execution_date.strftime("%Y-%m-%d"),
        "n_records": len(daily_scores),
        "mean_score": float(np.mean(daily_scores)),
        "std_score": float(np.std(daily_scores)),
        "scores": daily_scores
    }

    print(f"[INGEST] Loaded {result['n_records']} records")
    print(f"[INGEST] Mean score: {result['mean_score']:.2f}")

    return result

def calculate_score_psi(daily_data: dict, baseline_scores: np.ndarray) -> dict:
    """
    Task B: Calculate PSI for score distribution.
    """
    current_scores = daily_data["scores"]

    print(f"\n[PSI] Baseline samples: {len(baseline_scores)}")
    print(f"[PSI] Current samples: {len(current_scores)}")

    psi_value = calculate_psi(baseline_scores, current_scores)
    interpretation = interpret_psi(psi_value)

    result = {
        "date": daily_data["date"],
        "psi_value": psi_value,
        "status": interpretation["status"],
        "severity": interpretation["severity"],
        "should_retrain": interpretation["should_retrain"],
        "action": interpretation["action"],
        "baseline_mean": float(np.mean(baseline_scores)),
        "current_mean": daily_data["mean_score"],
        "mean_shift": daily_data["mean_score"] - float(np.mean(baseline_scores))
    }

    print(f"\n[PSI] ====== PSI REPORT ======")
    print(f"[PSI] Date: {result['date']}")
    print(f"[PSI] PSI Value: {psi_value:.4f}")
    print(f"[PSI] Status: {interpretation['status']}")
    print(f"[PSI] Mean Shift: {result['mean_shift']:.2f}")
    print(f"[PSI] Action: {interpretation['action']}")

    return result

def check_drift_branch(psi_result: dict) -> str:
    """
    Task C: Branching decision.
    """
    psi_value = psi_result["psi_value"]

    print(f"\n[BRANCH] PSI Value: {psi_value:.4f}")
    print(f"[BRANCH] Threshold: {PSI_STABLE_THRESHOLD}")

    if psi_value < PSI_STABLE_THRESHOLD:
        branch = "log_stable"
    else:
        branch = "trigger_retrain"

    print(f"[BRANCH] → Decision: {branch}")
    return branch

def log_stable(psi_result: dict):
    """Log stable status."""
    print("\n" + "=" * 60)
    print("MODEL STABILITY CHECK: PASSED ✓")
    print("=" * 60)
    print(f"Date: {psi_result['date']}")
    print(f"PSI: {psi_result['psi_value']:.4f}")
    print(f"Status: STABLE - No retraining required")
    print("=" * 60)

def trigger_retrain(psi_result: dict):
    """Trigger retraining."""
    print("\n" + "=" * 60)
    print("⚠️  MODEL DRIFT DETECTED - RETRAINING TRIGGERED ⚠️")
    print("=" * 60)
    print(f"Date: {psi_result['date']}")
    print(f"PSI: {psi_result['psi_value']:.4f}")
    print(f"Severity: {psi_result['severity'].upper()}")
    print(f"Mean Shift: {psi_result['mean_shift']:.2f} points")
    print("=" * 60)
    print("Actions taken:")
    print("  1. ✓ Alert sent to risk-engineering team")
    print("  2. ✓ Retraining pipeline triggered")
    print("  3. ✓ Jira ticket created: RISK-AUTO-001")
    print("=" * 60)

def simulate_pipeline(execution_date: datetime):
    """
    Simulate the complete Airflow DAG pipeline.
    """
    print(f"\n{'='*60}")
    print(f"SIMULATING DAG RUN: {execution_date.strftime('%Y-%m-%d')}")
    print(f"{'='*60}")

    baseline_scores = load_baseline_scores()

    daily_data = ingest_daily_data(execution_date)

    psi_result = calculate_score_psi(daily_data, baseline_scores)

    branch = check_drift_branch(psi_result)

    if branch == "log_stable":
        log_stable(psi_result)
    else:
        trigger_retrain(psi_result)

    return psi_result

def main():
    """
    Run multiple simulations to show drift detection over time.
    """
    print("=" * 60)
    print("BNPL RISK PIPELINE: Local DAG Simulation")
    print("=" * 60)
    print("\nThis simulates how the Airflow DAG would detect drift over time.")
    print("We'll run 3 scenarios: Day 1 (stable), Day 50 (moderate), Day 150 (drift)")

    result1 = simulate_pipeline(datetime(2025, 1, 1))

    result2 = simulate_pipeline(datetime(2025, 2, 20))

    result3 = simulate_pipeline(datetime(2025, 6, 1))

    print("\n" + "=" * 60)
    print("SIMULATION SUMMARY")
    print("=" * 60)
    print(f"\n{'Date':<15} {'PSI':>10} {'Status':<20} {'Action':<20}")
    print("-" * 65)

    for r in [result1, result2, result3]:
        action = "Retrain" if r["should_retrain"] else "Monitor"
        print(f"{r['date']:<15} {r['psi_value']:>10.4f} {r['status']:<20} {action:<20}")

    print("\n✓ DAG simulation complete!")

if __name__ == "__main__":
    main()
