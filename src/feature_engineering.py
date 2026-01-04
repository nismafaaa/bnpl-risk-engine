"""
BNPL Risk Engine: Feature Engineering Module
==============================================
Implements standard banking risk transformations:
- Weight of Evidence (WoE) encoding
- Information Value (IV) calculation
- Transaction aggregation for behavioral features

Author: Senior ML Engineer
Date: 2025
"""

import os
import warnings
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

class RiskTransformer:
    """
    Banking-standard risk transformation class implementing:
    - Weight of Evidence (WoE) encoding for categorical features
    - Information Value (IV) calculation for feature selection

    WoE Formula:
        WoE = ln(% of Non-Events / % of Events)

    IV Formula:
        IV = Σ (% Non-Events - % Events) × WoE

    IV Interpretation:
        < 0.02: Not useful for prediction
        0.02 - 0.1: Weak predictive power
        0.1 - 0.3: Medium predictive power
        0.3 - 0.5: Strong predictive power
        > 0.5: Suspicious (possibly overfitting)
    """

    def __init__(self, target_col: str = "default_flag"):
        """
        Initialize RiskTransformer.

        Args:
            target_col: Name of the binary target column (default: "default_flag")
        """
        self.target_col = target_col
        self.woe_mappings: Dict[str, Dict[str, float]] = {}
        self.iv_scores: Dict[str, float] = {}
        self.fitted = False

    def _calculate_woe_iv(
        self,
        df: pd.DataFrame,
        feature: str
    ) -> Tuple[Dict[str, float], float]:
        """
        Calculate WoE and IV for a single categorical feature.

        Args:
            df: DataFrame with feature and target columns
            feature: Name of the categorical feature

        Returns:
            Tuple of (woe_mapping dict, iv_score float)
        """
        crosstab = pd.crosstab(df[feature], df[self.target_col])

        if 0 not in crosstab.columns:
            crosstab[0] = 0
        if 1 not in crosstab.columns:
            crosstab[1] = 0

        crosstab = crosstab[[0, 1]]

        total_events = crosstab[1].sum()
        total_non_events = crosstab[0].sum()

        if total_events == 0 or total_non_events == 0:
            return {cat: 0.0 for cat in crosstab.index}, 0.0

        pct_events = crosstab[1] / total_events
        pct_non_events = crosstab[0] / total_non_events

        epsilon = 0.0001
        pct_events = pct_events.clip(lower=epsilon)
        pct_non_events = pct_non_events.clip(lower=epsilon)

        woe = np.log(pct_non_events / pct_events)

        iv_contribution = (pct_non_events - pct_events) * woe

        iv_score = iv_contribution.sum()

        woe_mapping = woe.to_dict()

        return woe_mapping, iv_score

    def fit(
        self,
        df: pd.DataFrame,
        categorical_features: List[str]
    ) -> "RiskTransformer":
        """
        Fit WoE encoder on training data.

        Args:
            df: Training DataFrame
            categorical_features: List of categorical column names

        Returns:
            self (fitted transformer)
        """
        print("Fitting RiskTransformer...")
        print(f"  → Target: {self.target_col}")
        print(f"  → Features: {categorical_features}")

        self.woe_mappings = {}
        self.iv_scores = {}

        for feature in categorical_features:
            if feature not in df.columns:
                print(f"  ⚠ Warning: Feature '{feature}' not in DataFrame")
                continue

            woe_map, iv = self._calculate_woe_iv(df, feature)
            self.woe_mappings[feature] = woe_map
            self.iv_scores[feature] = iv

            if iv < 0.02:
                strength = "Not Useful"
            elif iv < 0.1:
                strength = "Weak"
            elif iv < 0.3:
                strength = "Medium"
            elif iv < 0.5:
                strength = "Strong"
            else:
                strength = "Suspicious"

            print(f"  → {feature}: IV = {iv:.4f} ({strength})")

        self.fitted = True
        return self

    def transform(
        self,
        df: pd.DataFrame,
        suffix: str = "_woe"
    ) -> pd.DataFrame:
        """
        Transform categorical features to WoE values.

        Args:
            df: DataFrame to transform
            suffix: Suffix for WoE columns (default: "_woe")

        Returns:
            DataFrame with WoE-encoded features
        """
        if not self.fitted:
            raise ValueError("RiskTransformer must be fitted before transform!")

        df_transformed = df.copy()

        for feature, woe_map in self.woe_mappings.items():
            if feature in df_transformed.columns:
                woe_col = f"{feature}{suffix}"
                df_transformed[woe_col] = df_transformed[feature].map(woe_map).fillna(0)

        return df_transformed

    def fit_transform(
        self,
        df: pd.DataFrame,
        categorical_features: List[str],
        suffix: str = "_woe"
    ) -> pd.DataFrame:
        """
        Fit and transform in one step.

        Args:
            df: DataFrame to fit and transform
            categorical_features: List of categorical column names
            suffix: Suffix for WoE columns

        Returns:
            Transformed DataFrame
        """
        self.fit(df, categorical_features)
        return self.transform(df, suffix)

    def filter_by_iv(
        self,
        min_iv: float = 0.02,
        max_iv: float = 0.5
    ) -> List[str]:
        """
        Get features that pass IV threshold filter.

        Args:
            min_iv: Minimum IV threshold (default: 0.02)
            max_iv: Maximum IV threshold (default: 0.5)

        Returns:
            List of feature names that pass the filter
        """
        if not self.fitted:
            raise ValueError("RiskTransformer must be fitted first!")

        selected = [
            feature for feature, iv in self.iv_scores.items()
            if min_iv <= iv <= max_iv
        ]

        print(f"\nFeature Selection (IV filter: {min_iv} - {max_iv}):")
        print(f"  → Selected {len(selected)}/{len(self.iv_scores)} features")
        for feat in selected:
            print(f"      ✓ {feat}: IV = {self.iv_scores[feat]:.4f}")

        return selected

    def get_iv_report(self) -> pd.DataFrame:
        """
        Get IV scores as a sorted DataFrame report.

        Returns:
            DataFrame with feature names and IV scores, sorted descending
        """
        if not self.fitted:
            raise ValueError("RiskTransformer must be fitted first!")

        report = pd.DataFrame([
            {"feature": k, "iv_score": v} 
            for k, v in self.iv_scores.items()
        ])

        return report.sort_values("iv_score", ascending=False).reset_index(drop=True)

class TransactionAggregator:
    """
    Aggregates transaction-level data into customer-level features.

    Creates behavioral features:
    - Spending patterns (avg, total, std)
    - Category-specific metrics
    - Time-based patterns
    - Risk indicators (gambling, late-night purchases)
    """

    def __init__(
        self,
        customer_id_col: str = "customer_id",
        date_col: str = "txn_date",
        category_col: str = "merchant_category",
        amount_col: str = "amount"
    ):
        self.customer_id_col = customer_id_col
        self.date_col = date_col
        self.category_col = category_col
        self.amount_col = amount_col

    def aggregate(
        self,
        transactions: pd.DataFrame,
        customers: pd.DataFrame,
        lookback_30d: bool = True
    ) -> pd.DataFrame:
        """
        Aggregate transactions into customer-level features.

        Args:
            transactions: Transaction-level DataFrame
            customers: Customer-level DataFrame (for income to calculate utilization)
            lookback_30d: Whether to also create 30-day lookback features

        Returns:
            DataFrame with aggregated features per customer
        """
        print("\nAggregating transaction features...")

        txns = transactions.copy()
        txns[self.date_col] = pd.to_datetime(txns[self.date_col])

        max_date = txns[self.date_col].max()

        agg_features = []

        for customer_id in customers[self.customer_id_col].unique():
            cust_txns = txns[txns[self.customer_id_col] == customer_id]

            features = {self.customer_id_col: customer_id}

            features["total_spend"] = cust_txns[self.amount_col].sum()
            features["avg_txn_amount"] = cust_txns[self.amount_col].mean()
            features["std_txn_amount"] = cust_txns[self.amount_col].std() or 0
            features["max_txn_amount"] = cust_txns[self.amount_col].max() or 0
            features["txn_count"] = len(cust_txns)

            if lookback_30d:
                cutoff_30d = max_date - timedelta(days=30)
                txns_30d = cust_txns[cust_txns[self.date_col] >= cutoff_30d]

                features["total_spend_30d"] = txns_30d[self.amount_col].sum()
                features["avg_spend_30d"] = txns_30d[self.amount_col].mean() or 0
                features["txn_count_30d"] = len(txns_30d)

            for category in ["Grocery", "Electronics", "Gambling", "Utilities"]:
                cat_txns = cust_txns[cust_txns[self.category_col] == category]
                features[f"count_{category.lower()}_txns"] = len(cat_txns)
                features[f"total_{category.lower()}_spend"] = cat_txns[self.amount_col].sum()
                features[f"pct_{category.lower()}"] = (
                    len(cat_txns) / len(cust_txns) if len(cust_txns) > 0 else 0
                )

            gambling_txns = cust_txns[cust_txns[self.category_col] == "Gambling"]
            features["gambling_ratio"] = (
                len(gambling_txns) / len(cust_txns) if len(cust_txns) > 0 else 0
            )
            features["avg_gambling_amount"] = gambling_txns[self.amount_col].mean() or 0

            cust_txns_copy = cust_txns.copy()
            cust_txns_copy["hour"] = cust_txns_copy[self.date_col].dt.hour
            late_night = cust_txns_copy[
                (cust_txns_copy["hour"] >= 22) | (cust_txns_copy["hour"] <= 4)
            ]
            features["late_night_txn_count"] = len(late_night)
            features["late_night_ratio"] = (
                len(late_night) / len(cust_txns) if len(cust_txns) > 0 else 0
            )

            large_electronics = cust_txns[
                (cust_txns[self.category_col] == "Electronics") & 
                (cust_txns[self.amount_col] > 1000)
            ]
            features["large_electronics_count"] = len(large_electronics)

            agg_features.append(features)

        agg_df = pd.DataFrame(agg_features)

        income_map = customers.set_index(self.customer_id_col)["annual_income"].to_dict()
        agg_df["annual_income"] = agg_df[self.customer_id_col].map(income_map)

        agg_df["utilization_proxy"] = (
            agg_df["total_spend"] / agg_df["annual_income"].clip(lower=1)
        )

        if lookback_30d:
            agg_df["monthly_utilization"] = (
                agg_df["total_spend_30d"] / (agg_df["annual_income"] / 12).clip(lower=1)
            )

        agg_df = agg_df.drop(columns=["annual_income"])

        print(f"  → Created {len(agg_df.columns) - 1} aggregated features")
        print(f"  → Sample features: {list(agg_df.columns[1:6])}")

        return agg_df

class RiskFeaturePipeline:
    """
    End-to-end feature engineering pipeline for credit risk modeling.

    Combines:
    - Transaction aggregation
    - WoE encoding
    - Feature selection via IV
    - Train/Test/OOT splitting
    """

    def __init__(
        self,
        target_col: str = "default_flag",
        customer_id_col: str = "customer_id",
        test_size: float = 0.2,
        oot_size: float = 0.1,
        random_state: int = 42
    ):
        self.target_col = target_col
        self.customer_id_col = customer_id_col
        self.test_size = test_size
        self.oot_size = oot_size
        self.random_state = random_state

        self.risk_transformer = RiskTransformer(target_col=target_col)
        self.aggregator = TransactionAggregator(customer_id_col=customer_id_col)

        self.feature_names: List[str] = []

    def prepare_features(
        self,
        customers: pd.DataFrame,
        transactions: pd.DataFrame,
        categorical_features: List[str] = None
    ) -> pd.DataFrame:
        """
        Prepare all features for modeling.

        Args:
            customers: Customer demographics DataFrame
            transactions: Transaction DataFrame
            categorical_features: List of categorical columns for WoE encoding

        Returns:
            Feature-engineered DataFrame ready for modeling
        """
        print("=" * 60)
        print("RISK FEATURE ENGINEERING PIPELINE")
        print("=" * 60)

        if categorical_features is None:
            categorical_features = ["employment_status"]

        print("\n[STEP 1] Transaction Aggregation")
        agg_features = self.aggregator.aggregate(transactions, customers)

        print("\n[STEP 2] Merging Customer & Transaction Features")
        df = customers.merge(agg_features, on=self.customer_id_col, how="left")

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(0)

        print(f"  → Merged dataset shape: {df.shape}")

        print("\n[STEP 3] WoE Encoding")
        df = self.risk_transformer.fit_transform(df, categorical_features)

        print("\n[STEP 4] Information Value Report")
        iv_report = self.risk_transformer.get_iv_report()
        print(iv_report.to_string(index=False))

        return df

    def split_data(
        self,
        df: pd.DataFrame,
        date_col: Optional[str] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into Train/Test/OOT sets.

        For OOT (Out-of-Time):
        - If date_col provided: Use time-based split
        - Otherwise: Use random sampling (simulating OOT)

        Args:
            df: Feature-engineered DataFrame
            date_col: Optional date column for time-based OOT split

        Returns:
            Tuple of (train_df, test_df, oot_df)
        """
        print("\n[STEP 5] Train/Test/OOT Split")

        n_total = len(df)
        n_oot = int(n_total * self.oot_size)
        n_remaining = n_total - n_oot
        n_test = int(n_remaining * self.test_size)
        n_train = n_remaining - n_test

        if date_col and date_col in df.columns:
            df_sorted = df.sort_values(date_col)
            oot_df = df_sorted.tail(n_oot)
            remaining = df_sorted.head(n_remaining)
        else:
            remaining, oot_df = train_test_split(
                df,
                test_size=self.oot_size,
                stratify=df[self.target_col],
                random_state=self.random_state
            )

        train_df, test_df = train_test_split(
            remaining,
            test_size=self.test_size / (1 - self.oot_size),
            stratify=remaining[self.target_col],
            random_state=self.random_state
        )

        print(f"  → Train: {len(train_df):,} ({len(train_df)/n_total*100:.1f}%)")
        print(f"  → Test:  {len(test_df):,} ({len(test_df)/n_total*100:.1f}%)")
        print(f"  → OOT:   {len(oot_df):,} ({len(oot_df)/n_total*100:.1f}%)")

        print(f"\n  → Default rates:")
        print(f"      Train: {train_df[self.target_col].mean()*100:.2f}%")
        print(f"      Test:  {test_df[self.target_col].mean()*100:.2f}%")
        print(f"      OOT:   {oot_df[self.target_col].mean()*100:.2f}%")

        return train_df, test_df, oot_df

    def get_feature_columns(
        self,
        df: pd.DataFrame,
        exclude_cols: List[str] = None
    ) -> List[str]:
        """
        Get list of feature columns for modeling.

        Args:
            df: DataFrame
            exclude_cols: Columns to exclude (ID, target, etc.)

        Returns:
            List of feature column names
        """
        if exclude_cols is None:
            exclude_cols = [
                self.customer_id_col,
                self.target_col,
                "employment_status"
            ]

        feature_cols = [
            col for col in df.columns
            if col not in exclude_cols
            and df[col].dtype in [np.float64, np.int64, np.float32, np.int32]
        ]

        self.feature_names = feature_cols
        return feature_cols

def main():
    """
    Demonstrate the feature engineering pipeline.
    """
    print("=" * 60)
    print("BNPL-RISK-ENGINE: Feature Engineering Demo")
    print("=" * 60)

    data_dir = "data"
    customers_path = os.path.join(data_dir, "customers.csv")
    transactions_path = os.path.join(data_dir, "transactions.csv")

    if not os.path.exists(customers_path):
        print("ERROR: Please run data_generator.py first!")
        return None

    print("\n[LOADING DATA]")
    customers = pd.read_csv(customers_path)
    transactions = pd.read_csv(transactions_path)

    print(f"  → Customers: {len(customers):,} rows")
    print(f"  → Transactions: {len(transactions):,} rows")

    pipeline = RiskFeaturePipeline(
        target_col="default_flag",
        customer_id_col="customer_id",
        test_size=0.2,
        oot_size=0.1,
        random_state=42
    )

    df_features = pipeline.prepare_features(
        customers=customers,
        transactions=transactions,
        categorical_features=["employment_status"]
    )

    train_df, test_df, oot_df = pipeline.split_data(df_features)

    feature_cols = pipeline.get_feature_columns(df_features)

    print("\n" + "=" * 60)
    print("FINAL FEATURE SET")
    print("=" * 60)
    print(f"\n{len(feature_cols)} features for modeling:")
    for i, col in enumerate(feature_cols, 1):
        print(f"  {i:2d}. {col}")

    output_dir = os.path.join(data_dir, "processed")
    os.makedirs(output_dir, exist_ok=True)

    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)
    oot_df.to_csv(os.path.join(output_dir, "oot.csv"), index=False)

    print(f"\n✓ Saved processed datasets to {output_dir}/")

    print("\n" + "=" * 60)
    print("SAMPLE ENGINEERED FEATURES")
    print("=" * 60)

    sample_cols = [
        "customer_id", "default_flag", "employment_status", "employment_status_woe",
        "total_spend", "count_gambling_txns", "gambling_ratio", 
        "late_night_ratio", "utilization_proxy"
    ]
    available_cols = [c for c in sample_cols if c in df_features.columns]
    print(df_features[available_cols].head(10).to_string(index=False))

    return pipeline, train_df, test_df, oot_df

if __name__ == "__main__":
    pipeline, train_df, test_df, oot_df = main()
