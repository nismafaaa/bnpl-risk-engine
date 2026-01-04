"""
BNPL Risk Engine: Mock Data Generator
========================================
Simulates realistic banking data for credit risk modeling.

Generates:
1. customers.csv - Demographic data with correlated default risk
2. transactions.csv - Behavioral transaction data with risky patterns

Author: Senior ML Engineer
Date: 2025
"""

import os
import random
from datetime import datetime, timedelta
from typing import Tuple

import numpy as np
import pandas as pd
from faker import Faker

np.random.seed(42)
random.seed(42)
Faker.seed(42)

fake = Faker()

class BankDataGenerator:
    """
    Generates synthetic banking data for credit risk modeling.

    The generator creates realistic correlations between:
    - Lower income & unemployment -> Higher default probability
    - Default customers -> More gambling & late-night electronics purchases
    """

    def __init__(
        self,
        n_customers: int = 10_000,
        min_transactions: int = 10,
        max_transactions: int = 50,
        lookback_days: int = 90,
        output_dir: str = "data"
    ):
        self.n_customers = n_customers
        self.min_transactions = min_transactions
        self.max_transactions = max_transactions
        self.lookback_days = lookback_days
        self.output_dir = output_dir

        self.merchant_categories = {
            "Grocery": {"base_amount": (20, 150), "frequency_weight": 0.40},
            "Electronics": {"base_amount": (100, 2000), "frequency_weight": 0.15},
            "Gambling": {"base_amount": (50, 500), "frequency_weight": 0.05},
            "Utilities": {"base_amount": (50, 300), "frequency_weight": 0.40}
        }

        self.employment_statuses = ["Salaried", "Self-Employed", "Unemployed"]

    def _calculate_default_probability(
        self,
        income: float,
        employment_status: str,
        loan_amount: float,
        age: int
    ) -> float:
        """
        Calculate default probability based on risk factors.

        Logic:
        - Lower income increases default risk
        - Unemployed status significantly increases risk
        - Higher loan-to-income ratio increases risk
        - Very young (< 25) or very old (> 65) slightly increases risk
        """
        base_prob = 0.08

        income_factor = np.clip(1.0 - (income / 150_000), 0, 1) * 0.15

        employment_factors = {
            "Salaried": -0.03,
            "Self-Employed": 0.02,
            "Unemployed": 0.25
        }
        emp_factor = employment_factors.get(employment_status, 0)

        lti_ratio = loan_amount / max(income, 1)
        lti_factor = np.clip(lti_ratio * 0.05, 0, 0.15) if lti_ratio > 0.3 else 0

        if age < 25:
            age_factor = 0.05
        elif age > 65:
            age_factor = 0.03
        else:
            age_factor = 0

        prob = base_prob + income_factor + emp_factor + lti_factor + age_factor
        return np.clip(prob, 0.01, 0.80)

    def generate_customers(self) -> pd.DataFrame:
        """
        Generate customer demographic data with realistic correlations.

        Returns:
            pd.DataFrame: Customer data with columns:
                - customer_id, age, annual_income, employment_status,
                - loan_amount, default_flag
        """
        print(f"Generating {self.n_customers:,} customers...")

        customers = []

        for i in range(self.n_customers):
            customer_id = f"CUST_{i+1:06d}"

            age = int(np.random.normal(38, 12))
            age = np.clip(age, 18, 75)

            employment_status = np.random.choice(
                self.employment_statuses,
                p=[0.65, 0.25, 0.10]
            )

            if employment_status == "Salaried":
                annual_income = np.random.lognormal(mean=10.8, sigma=0.5)
            elif employment_status == "Self-Employed":
                annual_income = np.random.lognormal(mean=10.6, sigma=0.8)
            else:
                annual_income = np.random.lognormal(mean=9.5, sigma=0.6)

            annual_income = np.clip(annual_income, 10_000, 500_000)

            income_ratio = np.random.uniform(0.1, 0.6)
            loan_amount = annual_income * income_ratio
            loan_amount = np.clip(loan_amount, 1_000, 100_000)

            default_prob = self._calculate_default_probability(
                annual_income, employment_status, loan_amount, age
            )

            default_flag = 1 if np.random.random() < default_prob else 0

            customers.append({
                "customer_id": customer_id,
                "age": int(age),
                "annual_income": round(annual_income, 2),
                "employment_status": employment_status,
                "loan_amount": round(loan_amount, 2),
                "default_flag": default_flag
            })

        df = pd.DataFrame(customers)

        default_rate = df["default_flag"].mean() * 100
        print(f"  → Default rate: {default_rate:.2f}%")
        print(f"  → Default by employment:")
        for status in self.employment_statuses:
            subset = df[df["employment_status"] == status]
            rate = subset["default_flag"].mean() * 100
            print(f"      {status}: {rate:.2f}% ({len(subset):,} customers)")

        return df

    def generate_transactions(self, customers_df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate transaction data with risky behavior patterns.

        Injects "risky behavior" for defaulting customers:
        - More gambling transactions
        - Large electronics purchases late at night

        Args:
            customers_df: Customer dataframe with default_flag

        Returns:
            pd.DataFrame: Transaction data with columns:
                - customer_id, txn_date, merchant_category, amount
        """
        print("Generating transactions...")

        end_date = datetime.now()
        start_date = end_date - timedelta(days=self.lookback_days)

        transactions = []

        for _, customer in customers_df.iterrows():
            customer_id = customer["customer_id"]
            is_defaulter = customer["default_flag"] == 1
            income = customer["annual_income"]

            if is_defaulter:
                n_txns = np.random.randint(
                    self.min_transactions + 5,
                    self.max_transactions + 10
                )
            else:
                n_txns = np.random.randint(
                    self.min_transactions,
                    self.max_transactions
                )

            if is_defaulter:
                category_weights = [0.30, 0.25, 0.25, 0.20]
            else:
                category_weights = [0.45, 0.15, 0.03, 0.37]

            categories = list(self.merchant_categories.keys())

            for _ in range(n_txns):
                days_ago = np.random.randint(0, self.lookback_days)
                txn_date = end_date - timedelta(days=days_ago)

                category = np.random.choice(categories, p=category_weights)

                base_min, base_max = self.merchant_categories[category]["base_amount"]

                income_multiplier = np.clip(income / 50_000, 0.5, 3.0)

                if is_defaulter and category == "Electronics":
                    amount = np.random.uniform(base_min * 1.5, base_max * 2.0) * income_multiplier

                    if np.random.random() < 0.4:
                        hour = np.random.choice([22, 23, 0, 1, 2, 3])
                        txn_date = txn_date.replace(
                            hour=hour,
                            minute=np.random.randint(0, 60)
                        )
                    else:
                        txn_date = txn_date.replace(
                            hour=np.random.randint(9, 21),
                            minute=np.random.randint(0, 60)
                        )
                elif is_defaulter and category == "Gambling":
                    amount = np.random.uniform(base_min * 1.3, base_max * 1.8) * income_multiplier
                    txn_date = txn_date.replace(
                        hour=np.random.randint(0, 24),
                        minute=np.random.randint(0, 60)
                    )
                else:
                    amount = np.random.uniform(base_min, base_max) * income_multiplier * 0.8
                    txn_date = txn_date.replace(
                        hour=np.random.randint(8, 22),
                        minute=np.random.randint(0, 60)
                    )

                transactions.append({
                    "customer_id": customer_id,
                    "txn_date": txn_date,
                    "merchant_category": category,
                    "amount": round(amount, 2)
                })

        df = pd.DataFrame(transactions)
        df = df.sort_values(["customer_id", "txn_date"]).reset_index(drop=True)

        print(f"  → Total transactions: {len(df):,}")
        print(f"  → Avg transactions per customer: {len(df) / len(customers_df):.1f}")
        print(f"  → Category distribution:")
        for cat in categories:
            count = (df["merchant_category"] == cat).sum()
            pct = count / len(df) * 100
            print(f"      {cat}: {count:,} ({pct:.1f}%)")

        defaulter_ids = customers_df[customers_df["default_flag"] == 1]["customer_id"]
        defaulter_txns = df[df["customer_id"].isin(defaulter_ids)]
        non_defaulter_txns = df[~df["customer_id"].isin(defaulter_ids)]

        print(f"\n  → Gambling transaction rate:")
        defaulter_gambling = (defaulter_txns["merchant_category"] == "Gambling").mean() * 100
        non_defaulter_gambling = (non_defaulter_txns["merchant_category"] == "Gambling").mean() * 100
        print(f"      Defaulters: {defaulter_gambling:.2f}%")
        print(f"      Non-defaulters: {non_defaulter_gambling:.2f}%")

        return df

    def save_datasets(
        self,
        customers_df: pd.DataFrame,
        transactions_df: pd.DataFrame
    ) -> Tuple[str, str]:
        """
        Save generated datasets to CSV files.

        Args:
            customers_df: Customer demographics dataframe
            transactions_df: Transactions dataframe

        Returns:
            Tuple of file paths (customers_path, transactions_path)
        """
        os.makedirs(self.output_dir, exist_ok=True)

        customers_path = os.path.join(self.output_dir, "customers.csv")
        transactions_path = os.path.join(self.output_dir, "transactions.csv")

        customers_df.to_csv(customers_path, index=False)
        transactions_df.to_csv(transactions_path, index=False)

        print(f"\n✓ Saved datasets:")
        print(f"  → {customers_path} ({len(customers_df):,} rows)")
        print(f"  → {transactions_path} ({len(transactions_df):,} rows)")

        return customers_path, transactions_path

    def generate(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Run the complete data generation pipeline.

        Returns:
            Tuple of (customers_df, transactions_df)
        """
        print("=" * 60)
        print("BNPL-RISK-ENGINE: Mock Data Generator")
        print("=" * 60 + "\n")

        customers_df = self.generate_customers()
        print()

        transactions_df = self.generate_transactions(customers_df)

        self.save_datasets(customers_df, transactions_df)

        print("\n" + "=" * 60)
        print("Data generation complete!")
        print("=" * 60)

        return customers_df, transactions_df

def main():
    """Main entry point for data generation."""
    generator = BankDataGenerator(
        n_customers=10_000,
        min_transactions=10,
        max_transactions=50,
        lookback_days=90,
        output_dir="data"
    )

    customers_df, transactions_df = generator.generate()

    print("\n" + "=" * 60)
    print("SAMPLE DATA PREVIEW")
    print("=" * 60)

    print("\n>>> customers.csv (first 5 rows):")
    print(customers_df.head().to_string(index=False))

    print("\n>>> transactions.csv (first 10 rows):")
    print(transactions_df.head(10).to_string(index=False))

    print("\n" + "=" * 60)
    print("DATA VALIDATION")
    print("=" * 60)

    income_quartiles = pd.qcut(customers_df["annual_income"], q=4, labels=["Q1 (Low)", "Q2", "Q3", "Q4 (High)"])
    print("\n>>> Default rate by income quartile:")
    for q in ["Q1 (Low)", "Q2", "Q3", "Q4 (High)"]:
        rate = customers_df[income_quartiles == q]["default_flag"].mean() * 100
        print(f"    {q}: {rate:.2f}%")

    return customers_df, transactions_df

if __name__ == "__main__":
    main()
