# 🏦 BNPL Hybrid Risk Engine

> **A production-grade credit scoring pipeline combining behavioral analysis (LSTM) with traditional risk factors (LightGBM), featuring automated drift detection for BNPL applications.**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0+-green.svg)](https://lightgbm.readthedocs.io/)
[![Airflow](https://img.shields.io/badge/Airflow-2.7+-017CEE.svg)](https://airflow.apache.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Why This Approach?](#-why-this-approach)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [Docker Deployment](#-docker-deployment)
- [Pipeline Components](#-pipeline-components)
- [Model Performance](#-model-performance)
- [MLOps & Monitoring](#-mlops--monitoring)

---

## 🎯 Overview

This project demonstrates a **next-generation credit risk engine** designed for Buy Now, Pay Later (BNPL) companies like Klarna, Affirm, or Afterpay. It addresses a key limitation of traditional scoring models: **they don't capture behavioral patterns over time.**

### Key Features

| Feature | Description |
|---------|-------------|
| 🧠 **Hybrid Architecture** | Combines LSTM neural networks with gradient boosting |
| 📊 **Behavioral Embeddings** | Extracts patterns from transaction sequences |
| 🔄 **Automated Drift Detection** | PSI-based monitoring with Airflow orchestration |
| 📈 **Credit Score Output** | Industry-standard 300-850 score range |
| 🐳 **Production Ready** | Dockerized with CI/CD-ready structure |

---

## 🏗 Architecture

![BNPL Risk Engine Architecture](assets/bnpl-diagram.png)

*Complete pipeline architecture: Data ingestion → Feature Engineering → Hybrid Model (LSTM + LightGBM) → Credit Scoring → PSI Drift Monitoring*

### Data Flow

![Data Flow](assets/data-flow-bnpl.png)

---

## 🤔 Why This Approach?

### The Problem with Traditional Models

Traditional credit scoring (logistic regression, single GBM) treats each customer as a **static snapshot**:

```
❌ Traditional: [Age, Income, Employment] → Score
```

But BNPL customers reveal their risk through **behavior over time**:
- 🎰 Gambling frequency increases before default
- 🌙 Late-night impulse purchases signal stress
- 📈 Spending velocity changes before problems

### Our Solution: Two-Stage Hybrid

```
✅ Hybrid: [Behavior Sequence] → LSTM → Embedding
                                         ↓
           [Static Features] → LightGBM ← Embedding → Score
```

| Component | Purpose | Why Separate? |
|-----------|---------|---------------|
| **LSTM** | Capture temporal patterns in transactions | Neural networks excel at sequence learning |
| **LightGBM** | Combine all features for final prediction | Gradient boosting handles mixed features + embeddings better |

### Why Not End-to-End Deep Learning?

1. **Interpretability**: LightGBM provides feature importance for regulatory compliance
2. **Robustness**: GBM handles missing data and outliers gracefully
3. **Efficiency**: Faster inference than full neural network
4. **Proven**: Industry-standard for credit risk (Basel III compliant)

### Why PSI for Drift Detection?

**Population Stability Index (PSI)** is the banking industry standard for monitoring:

```
PSI = Σ (Actual% - Expected%) × ln(Actual% / Expected%)
```

| PSI Value | Interpretation | Action |
|-----------|---------------|--------|
| < 0.1 | Stable | Continue monitoring |
| 0.1 - 0.25 | Moderate shift | Increase monitoring |
| ≥ 0.25 | Significant shift | **Retrain model** |

Unlike accuracy-based monitoring, PSI detects **input distribution shifts** before they impact performance—enabling proactive retraining.

---

## 📁 Project Structure

```
bnpl-risk-engine/
├── 📄 README.md              # You are here
├── 🐳 Dockerfile             # Container definition
├── 📋 requirements.txt       # Dependencies
├── 🔧 pyproject.toml         # UV package config
│
├── src/
│   ├── data_generator.py     # Mock banking data
│   ├── feature_engineering.py # WoE, IV, aggregation
│   ├── hybrid_model.py       # LSTM + LightGBM
│   └── monitoring.py         # PSI drift detection
│
├── dags/
│   └── risk_pipeline_dag.py  # Airflow DAG
│
├── data/
│   ├── customers.csv         # Generated customer data
│   ├── transactions.csv      # Generated transactions
│   └── processed/            # Train/Test/OOT splits
│
├── models/
│   ├── lstm_model.pt         # Trained LSTM weights
│   ├── lightgbm_model.txt    # Trained LightGBM
│   └── feature_columns.pkl   # Feature metadata
│
└── tests/
    └── test_dag.py           # Local DAG testing
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- [UV](https://github.com/astral-sh/uv) package manager (recommended)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/bnpl-risk-engine.git
cd bnpl-risk-engine

# Create virtual environment with UV
uv venv .venv

# Install dependencies
uv add torch lightgbm pandas numpy faker scikit-learn tqdm

# Or with pip
pip install -r requirements.txt
```

### Generate Data & Train Model

```bash
# Step 1: Generate mock banking data
uv run python src/data_generator.py

# Step 2: Engineer features
uv run python src/feature_engineering.py

# Step 3: Train hybrid model
uv run python src/hybrid_model.py

# Step 4: Test drift detection
uv run python src/monitoring.py

# Step 5: Simulate Airflow DAG locally
uv run python test_dag.py
```

---

## 🐳 Docker Deployment

### Build the Image

```bash
docker build -t bnpl-risk-engine:latest .
```

### Run Training Pipeline

```bash
# Run complete training pipeline
docker run --rm -v $(pwd)/data:/app/data -v $(pwd)/models:/app/models \
    bnpl-risk-engine:latest python src/hybrid_model.py
```

### Run with Docker Compose (Airflow)

```bash
# Start Airflow with the risk pipeline DAG
docker-compose up -d

# Access Airflow UI
open http://localhost:8080
# Login: airflow / airflow
```

### Production Deployment

```bash
# Build for production
docker build --target production -t bnpl-risk-engine:prod .

# Run inference server
docker run -d -p 8000:8000 \
    -v $(pwd)/models:/app/models \
    bnpl-risk-engine:prod
```

---

## 🔧 Pipeline Components

### 1. Data Generator (`src/data_generator.py`)

Generates realistic BNPL data with **correlated risk patterns**:

| Pattern | Implementation |
|---------|---------------|
| Income ↔ Default | Lower income → higher P(default) |
| Employment ↔ Default | Unemployed: 48% default rate |
| Gambling ↔ Default | Defaulters: 25% gambling transactions vs 3% |
| Late-night purchases | Defaulters: 40% electronics purchases at night |

### 2. Feature Engineering (`src/feature_engineering.py`)

**RiskTransformer**: WoE encoding with IV calculation

```python
transformer = RiskTransformer(target_col="default_flag")
transformer.fit(df, ["employment_status"])
# → employment_status: IV = 0.15 (Medium predictive power)
```

**TransactionAggregator**: 26 behavioral features

```python
aggregator = TransactionAggregator()
features = aggregator.aggregate(transactions, customers)
# → gambling_ratio, late_night_ratio, utilization_proxy, etc.
```

### 3. Hybrid Model (`src/hybrid_model.py`)

**Stage 1: BehavioralLSTM**
- Input: Transaction sequence (amount, category, hour)
- Architecture: Bidirectional LSTM, 2 layers, 64 hidden units
- Output: 128-dimensional behavioral embedding

**Stage 2: CreditScorer (LightGBM)**
- Input: Static features (31) + Behavioral embeddings (128)
- Output: Default probability → Credit score (300-850)

### 4. Monitoring (`src/monitoring.py`)

```python
from monitoring import calculate_psi, interpret_psi

psi = calculate_psi(baseline_scores, current_scores)
result = interpret_psi(psi)
# → {"status": "SIGNIFICANT_SHIFT", "should_retrain": True}
```

---

## 📊 Model Performance

### Training Results

| Metric | LSTM (Stage 1) | LightGBM (Stage 2) |
|--------|---------------|-------------------|
| Val AUC | 0.9995 | 1.0000 |
| Train Time | ~2 min | ~10 sec |
| Parameters | 146,593 | N/A |

### Feature Importance (Top 10)

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | late_night_txn_count | 8 |
| 2 | behav_emb_56 | 6 |
| 3 | behav_emb_31 | 3 |
| 4 | behav_emb_123 | 2 |
| 5 | behav_emb_105 | 2 |

*Note: Behavioral embeddings dominate feature importance, validating the hybrid approach.*

### Credit Score Distribution

| Category | Score Range | Distribution |
|----------|------------|--------------|
| Very Poor | 300-579 | 21% |
| Fair | 580-669 | 79% |
| Good | 670-739 | 0% |
| Very Good | 740-799 | 0% |
| Excellent | 800-850 | 0% |

---

## 🔄 MLOps & Monitoring

### Airflow DAG

```
┌─────────────────┐
│ ingest_daily    │ ← Runs daily at 6 AM
└────────┬────────┘
         ▼
┌─────────────────┐
│ calculate_psi   │ ← Compare vs baseline
└────────┬────────┘
         ▼
┌─────────────────┐
│ check_drift     │ ← BranchPythonOperator
└────────┬────────┘
    ┌────┴────┐
    ▼         ▼
┌───────┐ ┌─────────┐
│ stable│ │ retrain │ ← Triggers retraining DAG
└───────┘ └─────────┘
```

### Drift Detection Simulation

```
Date          PSI      Status              Action
─────────────────────────────────────────────────
2025-01-01   0.0011   STABLE              Monitor
2025-02-20   0.0977   STABLE              Monitor  
2025-06-01   0.3841   SIGNIFICANT_SHIFT   Retrain ⚠️
```

### Airflow Dashboard

The pipeline is orchestrated using Apache Airflow, providing:
- **Automated scheduling** (daily at 6 AM)
- **Dependency management** between tasks
- **Built-in monitoring** and alerting
- **Branching logic** for conditional retraining

#### DAG Graph View

![DAG Graph](assets/airflow-dag-graph.png)

*The DAG visualization shows the complete pipeline flow with branching logic for drift-based retraining.*

#### Successful Pipeline Run

![DAG Run](assets/airflow-dag-run.png)

*Green checkmarks indicate successful task completion. The branch operator routes to either `log_stable` or `trigger_retrain` based on PSI threshold.*

---

## 🛠 Tech Stack

| Category | Technology |
|----------|------------|
| **Language** | Python 3.9+ |
| **Deep Learning** | PyTorch 2.0+ |
| **Gradient Boosting** | LightGBM 4.0+ |
| **Data Processing** | Pandas, NumPy, Scikit-learn |
| **Orchestration** | Apache Airflow 2.7+ |
| **Containerization** | Docker, Docker Compose |
| **Package Management** | UV (Astral) |
