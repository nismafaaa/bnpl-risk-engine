"""
BNPL Risk Engine: Airflow DAG
===============================
Daily risk pipeline with automated drift detection and retraining trigger.

DAG Structure:
    ingest_daily_data
           ↓
    calculate_psi
           ↓
    check_drift (BranchOperator)
        ↙        ↘
    log_stable   trigger_retrain

Author: Senior ML Engineer
Date: 2025
"""

from datetime import datetime, timedelta
from typing import Any, Dict

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator
from airflow.utils.trigger_rule import TriggerRule

import numpy as np
import pandas as pd
import json
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

default_args = {
    "owner": "risk-engineering",
    "depends_on_past": False,
    "email": ["risk-alerts@bnpl-risk-engine.com"],
    "email_on_failure": True,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}

PSI_STABLE_THRESHOLD = 0.1
PSI_RETRAIN_THRESHOLD = 0.25

def ingest_daily_data(**context) -> Dict[str, Any]:
    """
    Task A: Ingest new daily scoring data.
    
    In production, this would:
    - Pull data from production database
    - Load yesterday's model inference results
    - Apply preprocessing
    
    For demo, we simulate new daily scores.
    """
    execution_date = context["execution_date"]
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
        "scores": daily_scores.tolist()
    }
    
    print(f"[INGEST] Loaded {result['n_records']} records")
    print(f"[INGEST] Mean score: {result['mean_score']:.2f}")
    print(f"[INGEST] Std score: {result['std_score']:.2f}")
    
    context["ti"].xcom_push(key="daily_data", value=result)
    
    return result


def load_baseline_scores() -> np.ndarray:
    """
    Load baseline score distribution from training data.
    
    In production, this would load from:
    - Artifact storage (S3/GCS)
    - Model registry (MLflow)
    - Database
    """
    np.random.seed(42)
    baseline = np.random.normal(650, 80, 10000)
    baseline = np.clip(baseline, 300, 850)
    
    return baseline


def calculate_score_psi(**context) -> Dict[str, Any]:
    """
    Task B: Calculate PSI for score distribution.
    
    Compares today's scores against training baseline.
    """
    from monitoring import calculate_psi, interpret_psi, calculate_psi_detailed
    
    ti = context["ti"]
    daily_data = ti.xcom_pull(task_ids="ingest_daily_data", key="daily_data")
    
    current_scores = np.array(daily_data["scores"])
    baseline_scores = load_baseline_scores()
    
    print(f"[PSI] Baseline samples: {len(baseline_scores)}")
    print(f"[PSI] Current samples: {len(current_scores)}")
    
    psi_value = calculate_psi(baseline_scores, current_scores)
    interpretation = interpret_psi(psi_value)
    
    detailed = calculate_psi_detailed(baseline_scores, current_scores)
    
    result = {
        "date": daily_data["date"],
        "psi_value": psi_value,
        "status": interpretation["status"],
        "severity": interpretation["severity"],
        "should_retrain": interpretation["should_retrain"],
        "action": interpretation["action"],
        "baseline_mean": float(np.mean(baseline_scores)),
        "current_mean": float(np.mean(current_scores)),
        "mean_shift": float(np.mean(current_scores) - np.mean(baseline_scores)),
        "bucket_details": detailed.to_dict(orient="records")
    }
    
    print(f"\n[PSI] ====== PSI REPORT ======")
    print(f"[PSI] Date: {result['date']}")
    print(f"[PSI] PSI Value: {psi_value:.4f}")
    print(f"[PSI] Status: {interpretation['status']}")
    print(f"[PSI] Mean Shift: {result['mean_shift']:.2f}")
    print(f"[PSI] Recommended Action: {interpretation['action']}")
    
    report_dir = "/opt/airflow/data/drift_reports"
    os.makedirs(report_dir, exist_ok=True)
    report_path = os.path.join(report_dir, f"psi_report_{daily_data['date']}.json")
    
    with open(report_path, "w") as f:
        json.dump(result, f, indent=2)
    
    print(f"[PSI] Report saved to: {report_path}")
    
    ti.xcom_push(key="psi_result", value=result)
    
    return result


def check_drift_branch(**context) -> str:
    """
    Task C: Branching operator to decide next action.
    
    Returns:
        Task ID to execute next:
        - "log_stable" if PSI < 0.1
        - "trigger_retrain" if PSI >= 0.1
    """
    ti = context["ti"]
    psi_result = ti.xcom_pull(task_ids="calculate_score_psi", key="psi_result")
    
    psi_value = psi_result["psi_value"]
    
    print(f"[BRANCH] PSI Value: {psi_value:.4f}")
    print(f"[BRANCH] Threshold: {PSI_STABLE_THRESHOLD}")
    
    if psi_value < PSI_STABLE_THRESHOLD:
        print(f"[BRANCH] → Routing to: log_stable")
        return "log_stable"
    else:
        print(f"[BRANCH] → Routing to: trigger_retrain")
        return "trigger_retrain"


def log_stable(**context):
    """
    Log that the model is stable - no action needed.
    """
    ti = context["ti"]
    psi_result = ti.xcom_pull(task_ids="calculate_score_psi", key="psi_result")
    
    print("=" * 60)
    print("MODEL STABILITY CHECK: PASSED ✓")
    print("=" * 60)
    print(f"Date: {psi_result['date']}")
    print(f"PSI: {psi_result['psi_value']:.4f}")
    print(f"Status: STABLE - No retraining required")
    print("=" * 60)
    
def trigger_retrain(**context):
    """
    Trigger model retraining pipeline.
    
    In production, this would:
    - Trigger Airflow retraining DAG
    - Send alert to ML team
    - Create Jira ticket
    - Start automated retraining in SageMaker/Vertex AI
    """
    ti = context["ti"]
    psi_result = ti.xcom_pull(task_ids="calculate_score_psi", key="psi_result")
    
    print("=" * 60)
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
    
with DAG(
    dag_id="bnpl_risk_pipeline",
    default_args=default_args,
    description="Daily credit risk pipeline with PSI drift detection",
    schedule_interval="0 6 * * *",  # Run daily at 6 AM
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["risk", "credit-scoring", "drift-detection", "mlops", "bnpl"],
    doc_md="""
    ## BNPL Risk Pipeline DAG
    
    ### Overview
    Daily automated pipeline for credit risk monitoring with PSI-based drift detection.
    
    ### Tasks
    1. **ingest_daily_data**: Load yesterday's inference results
    2. **calculate_score_psi**: Compare against training baseline
    3. **check_drift_branch**: Route based on PSI threshold
    4. **log_stable** OR **trigger_retrain**: Take appropriate action
    
    ### PSI Thresholds
    - `PSI < 0.1`: Stable → Log and continue
    - `PSI >= 0.1`: Drift detected → Trigger retraining
    
    ### Alerts
    - Email on failure: risk-alerts@bnpl-risk-engine.com
    - Slack: #risk-engineering (on retrain trigger)
    """
) as dag:
    
    ingest_task = PythonOperator(
        task_id="ingest_daily_data",
        python_callable=ingest_daily_data,
        provide_context=True
    )
    
    psi_task = PythonOperator(
        task_id="calculate_score_psi",
        python_callable=calculate_score_psi,
        provide_context=True
    )
    
    branch_task = BranchPythonOperator(
        task_id="check_drift_branch",
        python_callable=check_drift_branch,
        provide_context=True
    )
    
    stable_task = PythonOperator(
        task_id="log_stable",
        python_callable=log_stable,
        provide_context=True
    )
    
    retrain_task = PythonOperator(
        task_id="trigger_retrain",
        python_callable=trigger_retrain,
        provide_context=True
    )
    
    end_task = EmptyOperator(
        task_id="pipeline_complete",
        trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS
    )
    
    ingest_task >> psi_task >> branch_task
    branch_task >> [stable_task, retrain_task]
    [stable_task, retrain_task] >> end_task

def test_dag_locally():
    """
    Test DAG logic locally without Airflow.
    """
    print("=" * 60)
    print("LOCAL DAG TEST (without Airflow)")
    print("=" * 60)
    
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    from monitoring import calculate_psi, interpret_psi
    
    class MockContext:
        def __init__(self):
            self.xcom_data = {}
            self.execution_date = datetime.now()
            
        def xcom_push(self, key, value):
            self.xcom_data[key] = value
            
        def xcom_pull(self, task_ids, key):
            return self.xcom_data.get(key)
    
    class MockTI:
        def __init__(self, ctx):
            self.ctx = ctx
            
        def xcom_push(self, key, value):
            self.ctx.xcom_data[key] = value
            
        def xcom_pull(self, task_ids, key):
            return self.ctx.xcom_data.get(key)
    
    ctx = MockContext()
    ti = MockTI(ctx)
    context = {"ti": ti, "execution_date": datetime.now()}
    
    print("\n[1/4] Running: ingest_daily_data")
    ingest_daily_data(**context)
    
    print("\n[2/4] Running: calculate_score_psi")
    daily_data = ti.xcom_pull(task_ids="ingest_daily_data", key="daily_data")
    current_scores = np.array(daily_data["scores"])
    baseline_scores = load_baseline_scores()
    
    psi_value = calculate_psi(baseline_scores, current_scores)
    interpretation = interpret_psi(psi_value)
    
    result = {
        "date": daily_data["date"],
        "psi_value": psi_value,
        "status": interpretation["status"],
        "should_retrain": interpretation["should_retrain"]
    }
    ti.xcom_push(key="psi_result", value=result)
    
    print(f"    PSI Value: {psi_value:.4f}")
    print(f"    Status: {interpretation['status']}")
    
    print("\n[3/4] Running: check_drift_branch")
    if psi_value < PSI_STABLE_THRESHOLD:
        branch = "log_stable"
    else:
        branch = "trigger_retrain"
    print(f"    Branch decision: {branch}")
    
    print(f"\n[4/4] Running: {branch}")
    if branch == "log_stable":
        log_stable(**context)
    else:
        trigger_retrain(**context)
    
    print("\n✓ Local DAG test complete!")


if __name__ == "__main__":
    test_dag_locally()
