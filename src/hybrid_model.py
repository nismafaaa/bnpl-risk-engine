"""
BNPL Risk Engine: Hybrid Model
================================
Two-Stage credit scoring architecture:
- Stage 1: LSTM/GRU neural network for behavioral embeddings
- Stage 2: LightGBM classifier combining embeddings + static features

Author: Senior ML Engineer
Date: 2025
"""

import os
import pickle
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("Warning: LightGBM not installed. Install with: uv add lightgbm")

class TransactionSequenceDataset(Dataset):
    """
    PyTorch Dataset for transaction sequences.

    Each sample contains:
    - Sequence of (amount, merchant_category_encoded, hour) tuples
    - Target: default_flag
    """

    def __init__(
        self,
        transactions: pd.DataFrame,
        customers: pd.DataFrame,
        customer_id_col: str = "customer_id",
        max_seq_length: int = 50
    ):
        """
        Args:
            transactions: Transaction DataFrame
            customers: Customer DataFrame with default_flag
            customer_id_col: Customer ID column name
            max_seq_length: Maximum sequence length (truncate longer sequences)
        """
        self.customer_id_col = customer_id_col
        self.max_seq_length = max_seq_length

        self.category_map = {
            "Grocery": 0,
            "Electronics": 1,
            "Gambling": 2,
            "Utilities": 3
        }

        self.sequences, self.targets, self.customer_ids = self._prepare_sequences(
            transactions, customers
        )

    def _prepare_sequences(
        self,
        transactions: pd.DataFrame,
        customers: pd.DataFrame
    ) -> Tuple[List[torch.Tensor], List[int], List[str]]:
        """Prepare sequence tensors for each customer."""

        sequences = []
        targets = []
        customer_ids = []

        target_map = customers.set_index(self.customer_id_col)["default_flag"].to_dict()

        txns = transactions.copy()
        txns["txn_date"] = pd.to_datetime(txns["txn_date"])
        txns = txns.sort_values(["customer_id", "txn_date"])

        txns["hour"] = txns["txn_date"].dt.hour

        txns["amount_log"] = np.log1p(txns["amount"])
        amount_mean = txns["amount_log"].mean()
        amount_std = txns["amount_log"].std()
        txns["amount_norm"] = (txns["amount_log"] - amount_mean) / (amount_std + 1e-8)

        txns["category_enc"] = txns["merchant_category"].map(self.category_map).fillna(0)

        txns["hour_norm"] = txns["hour"] / 23.0

        for cust_id, group in txns.groupby(self.customer_id_col):
            if cust_id not in target_map:
                continue

            group = group.tail(self.max_seq_length)

            seq_data = group[["amount_norm", "category_enc", "hour_norm"]].values
            seq_tensor = torch.tensor(seq_data, dtype=torch.float32)

            sequences.append(seq_tensor)
            targets.append(target_map[cust_id])
            customer_ids.append(cust_id)

        return sequences, targets, customer_ids

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        return self.sequences[idx], self.targets[idx], self.customer_ids[idx]

def collate_sequences(batch):
    """
    Custom collate function for variable-length sequences.
    Pads sequences to the same length within batch.
    """
    sequences, targets, customer_ids = zip(*batch)

    lengths = torch.tensor([len(seq) for seq in sequences])

    padded_sequences = pad_sequence(sequences, batch_first=True, padding_value=0)

    targets = torch.tensor(targets, dtype=torch.float32)

    return padded_sequences, lengths, targets, customer_ids

class BehavioralLSTM(nn.Module):
    """
    LSTM network for extracting behavioral embeddings from transaction sequences.

    Architecture:
    - Embedding layer for merchant categories
    - Bidirectional LSTM layers
    - Dropout for regularization
    - Final hidden state as behavioral embedding
    - Optional classification head for pre-training
    """

    def __init__(
        self,
        input_size: int = 3,
        hidden_size: int = 64,
        num_layers: int = 2,
        num_categories: int = 4,
        category_embedding_dim: int = 8,
        dropout: float = 0.3,
        bidirectional: bool = True
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.category_embedding = nn.Embedding(
            num_embeddings=num_categories,
            embedding_dim=category_embedding_dim
        )

        lstm_input_size = 1 + category_embedding_dim + 1

        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )

        self.dropout = nn.Dropout(dropout)

        embedding_dim = hidden_size * self.num_directions
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid()
        )

        self.embedding_dim = embedding_dim

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        return_embedding: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass.

        Args:
            x: Padded sequences [batch, seq_len, features]
            lengths: Actual lengths of each sequence
            return_embedding: If True, return (prediction, embedding)

        Returns:
            predictions: Default probability [batch, 1]
            embeddings (optional): Behavioral embedding [batch, embedding_dim]
        """
        batch_size = x.size(0)

        amounts = x[:, :, 0:1]
        categories = x[:, :, 1].long()
        hours = x[:, :, 2:3]

        cat_embedded = self.category_embedding(categories)

        lstm_input = torch.cat([amounts, cat_embedded, hours], dim=2)

        packed = pack_padded_sequence(
            lstm_input,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        packed_output, (hidden, cell) = self.lstm(packed)

        if self.bidirectional:
            hidden_forward = hidden[-2, :, :]
            hidden_backward = hidden[-1, :, :]
            embedding = torch.cat([hidden_forward, hidden_backward], dim=1)
        else:
            embedding = hidden[-1, :, :]

        embedding = self.dropout(embedding)

        prediction = self.classifier(embedding)

        if return_embedding:
            return prediction, embedding
        return prediction

    def get_embedding(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor
    ) -> torch.Tensor:
        """Extract only the behavioral embedding (no classification)."""
        _, embedding = self.forward(x, lengths, return_embedding=True)
        return embedding

class BehavioralEmbedder:
    """
    Wrapper class for training and extracting behavioral embeddings.
    """

    def __init__(
        self,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
        learning_rate: float = 0.001,
        batch_size: int = 64,
        epochs: int = 20,
        device: Optional[str] = None
    ):
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model: Optional[BehavioralLSTM] = None
        self.fitted = False

    def fit(
        self,
        transactions: pd.DataFrame,
        customers: pd.DataFrame,
        validation_split: float = 0.1
    ) -> Dict[str, List[float]]:
        """
        Train the LSTM on default prediction task.

        Args:
            transactions: Transaction DataFrame
            customers: Customer DataFrame with default_flag
            validation_split: Fraction for validation

        Returns:
            Training history dict with losses
        """
        print("\n" + "=" * 60)
        print("STAGE 1: Training Behavioral LSTM")
        print("=" * 60)
        print(f"  Device: {self.device}")

        dataset = TransactionSequenceDataset(transactions, customers)

        n_val = int(len(dataset) * validation_split)
        n_train = len(dataset) - n_val
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [n_train, n_val]
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=collate_sequences
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=collate_sequences
        )

        print(f"  Train samples: {n_train}")
        print(f"  Val samples: {n_val}")

        self.model = BehavioralLSTM(
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout
        ).to(self.device)

        print(f"  Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        criterion = nn.BCELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=3
        )

        history = {"train_loss": [], "val_loss": [], "val_auc": []}

        print(f"\n  Training for {self.epochs} epochs...")

        for epoch in range(self.epochs):
            self.model.train()
            train_losses = []

            for sequences, lengths, targets, _ in train_loader:
                sequences = sequences.to(self.device)
                lengths = lengths.to(self.device)
                targets = targets.to(self.device)

                optimizer.zero_grad()
                predictions = self.model(sequences, lengths)
                loss = criterion(predictions.squeeze(), targets)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                optimizer.step()
                train_losses.append(loss.item())

            avg_train_loss = np.mean(train_losses)

            self.model.eval()
            val_losses = []
            all_preds = []
            all_targets = []

            with torch.no_grad():
                for sequences, lengths, targets, _ in val_loader:
                    sequences = sequences.to(self.device)
                    lengths = lengths.to(self.device)
                    targets = targets.to(self.device)

                    predictions = self.model(sequences, lengths)
                    loss = criterion(predictions.squeeze(), targets)
                    val_losses.append(loss.item())

                    all_preds.extend(predictions.squeeze().cpu().numpy())
                    all_targets.extend(targets.cpu().numpy())

            avg_val_loss = np.mean(val_losses)

            from sklearn.metrics import roc_auc_score
            try:
                val_auc = roc_auc_score(all_targets, all_preds)
            except:
                val_auc = 0.5

            scheduler.step(avg_val_loss)

            history["train_loss"].append(avg_train_loss)
            history["val_loss"].append(avg_val_loss)
            history["val_auc"].append(val_auc)

            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"    Epoch {epoch+1:2d}/{self.epochs}: "
                      f"Train Loss={avg_train_loss:.4f}, "
                      f"Val Loss={avg_val_loss:.4f}, "
                      f"Val AUC={val_auc:.4f}")

        self.fitted = True
        print(f"\n  ✓ LSTM Training Complete! Final Val AUC: {history['val_auc'][-1]:.4f}")

        return history

    def extract_embeddings(
        self,
        transactions: pd.DataFrame,
        customers: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Extract behavioral embeddings for all customers.

        Args:
            transactions: Transaction DataFrame
            customers: Customer DataFrame

        Returns:
            DataFrame with customer_id and embedding columns
        """
        if not self.fitted:
            raise ValueError("Model must be fitted before extracting embeddings!")

        print("\n  Extracting behavioral embeddings...")

        dataset = TransactionSequenceDataset(transactions, customers)
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=collate_sequences
        )

        self.model.eval()
        all_embeddings = []
        all_customer_ids = []

        with torch.no_grad():
            for sequences, lengths, _, customer_ids in loader:
                sequences = sequences.to(self.device)
                lengths = lengths.to(self.device)

                embeddings = self.model.get_embedding(sequences, lengths)
                all_embeddings.append(embeddings.cpu().numpy())
                all_customer_ids.extend(customer_ids)

        embeddings_matrix = np.vstack(all_embeddings)

        embedding_cols = [f"behav_emb_{i}" for i in range(embeddings_matrix.shape[1])]
        embeddings_df = pd.DataFrame(embeddings_matrix, columns=embedding_cols)
        embeddings_df["customer_id"] = all_customer_ids

        embeddings_df = embeddings_df[["customer_id"] + embedding_cols]

        print(f"  ✓ Extracted {len(embeddings_df)} embeddings with {len(embedding_cols)} dimensions")

        return embeddings_df

    def save(self, path: str):
        """Save model state."""
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "config": {
                "hidden_size": self.hidden_size,
                "num_layers": self.num_layers,
                "dropout": self.dropout
            }
        }, path)
        print(f"  ✓ Saved LSTM model to {path}")

    def load(self, path: str):
        """Load model state."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        config = checkpoint["config"]

        self.model = BehavioralLSTM(
            hidden_size=config["hidden_size"],
            num_layers=config["num_layers"],
            dropout=config["dropout"]
        ).to(self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.fitted = True
        print(f"  ✓ Loaded LSTM model from {path}")

class CreditScorer:
    """
    LightGBM-based credit scorer combining behavioral embeddings with static features.

    Outputs:
    - Default probability (0-1)
    - Credit score (300-850 range like FICO)
    """

    def __init__(
        self,
        n_estimators: int = 500,
        learning_rate: float = 0.05,
        max_depth: int = 6,
        num_leaves: int = 31,
        reg_lambda: float = 1.0,
        reg_alpha: float = 0.1,
        random_state: int = 42,
        early_stopping_rounds: int = 50
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.random_state = random_state
        self.early_stopping_rounds = early_stopping_rounds

        self.model: Optional[lgb.LGBMClassifier] = None
        self.feature_names: List[str] = []
        self.fitted = False

        self.score_min = 300
        self.score_max = 850

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        categorical_features: Optional[List[str]] = None,
        verbose: int = 50
    ) -> Dict:
        """
        Train LightGBM classifier.

        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features (optional)
            y_val: Validation targets (optional)
            categorical_features: List of categorical feature names
            verbose: Print frequency

        Returns:
            Training metrics dict
        """
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM is required. Install with: uv add lightgbm")

        print("\n" + "=" * 60)
        print("STAGE 2: Training LightGBM Scorer")
        print("=" * 60)

        self.feature_names = list(X_train.columns)
        print(f"  Features: {len(self.feature_names)}")
        print(f"  Training samples: {len(X_train)}")

        self.model = lgb.LGBMClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            num_leaves=self.num_leaves,
            reg_lambda=self.reg_lambda,
            reg_alpha=self.reg_alpha,
            random_state=self.random_state,
            objective="binary",
            metric="auc",
            verbosity=-1,
            force_col_wise=True
        )

        callbacks = [lgb.log_evaluation(period=verbose)]
        if X_val is not None and y_val is not None:
            callbacks.append(lgb.early_stopping(stopping_rounds=self.early_stopping_rounds))
            print(f"  Validation samples: {len(X_val)}")

        print("\n  Training LightGBM...")

        eval_set = [(X_val, y_val)] if X_val is not None else None

        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            callbacks=callbacks,
            categorical_feature=categorical_features or "auto"
        )

        self.fitted = True

        metrics = {
            "best_iteration": self.model.best_iteration_ if hasattr(self.model, 'best_iteration_') and self.model.best_iteration_ else self.n_estimators,
            "feature_importance": dict(zip(
                self.feature_names,
                self.model.feature_importances_
            ))
        }

        print("\n  Top 10 Important Features:")
        importance = pd.DataFrame({
            "feature": self.feature_names,
            "importance": self.model.feature_importances_
        }).sort_values("importance", ascending=False)

        for _, row in importance.head(10).iterrows():
            print(f"    {row['feature']}: {row['importance']:.0f}")

        print(f"\n  ✓ LightGBM Training Complete!")

        return metrics

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict default probability.

        Args:
            X: Feature DataFrame

        Returns:
            Array of default probabilities
        """
        if not self.fitted:
            raise ValueError("Model must be fitted before prediction!")

        return self.model.predict_proba(X)[:, 1]

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict credit score (300-850 scale).

        Higher score = Lower default risk

        Args:
            X: Feature DataFrame

        Returns:
            Array of credit scores
        """
        default_prob = self.predict_proba(X)

        prob_clipped = np.clip(default_prob, 0.001, 0.999)

        log_odds = np.log(prob_clipped / (1 - prob_clipped))

        normalized = (log_odds + 7) / 14
        normalized = np.clip(normalized, 0, 1)

        scores = self.score_max - normalized * (self.score_max - self.score_min)

        return scores.astype(int)

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Full prediction with probability and credit score.

        Args:
            X: Feature DataFrame

        Returns:
            DataFrame with default_probability and credit_score columns
        """
        results = pd.DataFrame({
            "default_probability": self.predict_proba(X),
            "credit_score": self.predict_score(X)
        })

        results["risk_category"] = pd.cut(
            results["credit_score"],
            bins=[0, 579, 669, 739, 799, 850],
            labels=["Very Poor", "Fair", "Good", "Very Good", "Excellent"]
        )

        return results

    def save(self, path: str):
        """Save model."""
        self.model.booster_.save_model(path)
        print(f"  ✓ Saved LightGBM model to {path}")

    def load(self, path: str):
        """Load model."""
        self.model = lgb.Booster(model_file=path)
        self.fitted = True
        print(f"  ✓ Loaded LightGBM model from {path}")

class HybridRiskModel:
    """
    End-to-end hybrid credit risk model.

    Combines:
    - LSTM for behavioral embedding extraction
    - LightGBM for final scoring
    """

    def __init__(
        self,
        lstm_hidden: int = 64,
        lstm_layers: int = 2,
        lstm_epochs: int = 20,
        lgbm_n_estimators: int = 500,
        lgbm_max_depth: int = 6
    ):
        self.embedder = BehavioralEmbedder(
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            epochs=lstm_epochs
        )

        self.scorer = CreditScorer(
            n_estimators=lgbm_n_estimators,
            max_depth=lgbm_max_depth
        )

        self.feature_columns: List[str] = []

    def fit(
        self,
        customers_train: pd.DataFrame,
        transactions_train: pd.DataFrame,
        customers_val: Optional[pd.DataFrame] = None,
        transactions_val: Optional[pd.DataFrame] = None,
        static_features: Optional[List[str]] = None,
        target_col: str = "default_flag",
        customer_id_col: str = "customer_id"
    ):
        """
        Fit the complete hybrid model.

        Args:
            customers_train: Training customer data (with features and target)
            transactions_train: Training transaction data
            customers_val: Validation customer data
            transactions_val: Validation transaction data
            static_features: List of static feature columns to use
            target_col: Target column name
            customer_id_col: Customer ID column name
        """
        print("\n" + "=" * 60)
        print("TRAINING HYBRID RISK MODEL")
        print("=" * 60)

        if static_features is None:
            static_features = [
                col for col in customers_train.columns
                if col not in [customer_id_col, target_col]
                and customers_train[col].dtype in [np.float64, np.int64, np.float32, np.int32]
            ]

        print(f"\n  Static features: {len(static_features)}")

        self.embedder.fit(transactions_train, customers_train)

        train_embeddings = self.embedder.extract_embeddings(
            transactions_train, customers_train
        )

        train_features = customers_train[[customer_id_col] + static_features + [target_col]].merge(
            train_embeddings, on=customer_id_col
        )

        embedding_cols = [c for c in train_embeddings.columns if c.startswith("behav_emb_")]
        all_features = static_features + embedding_cols
        self.feature_columns = all_features

        X_train = train_features[all_features]
        y_train = train_features[target_col]

        X_val, y_val = None, None
        if customers_val is not None and transactions_val is not None:
            val_embeddings = self.embedder.extract_embeddings(
                transactions_val, customers_val
            )
            val_features = customers_val[[customer_id_col] + static_features + [target_col]].merge(
                val_embeddings, on=customer_id_col
            )
            X_val = val_features[all_features]
            y_val = val_features[target_col]

        self.scorer.fit(X_train, y_train, X_val, y_val)

        print("\n" + "=" * 60)
        print("HYBRID MODEL TRAINING COMPLETE")
        print("=" * 60)
        print(f"  Total features: {len(all_features)}")
        print(f"    - Static: {len(static_features)}")
        print(f"    - Behavioral embeddings: {len(embedding_cols)}")

    def predict(
        self,
        customers: pd.DataFrame,
        transactions: pd.DataFrame,
        customer_id_col: str = "customer_id"
    ) -> pd.DataFrame:
        """
        Predict credit scores for new customers.

        Args:
            customers: Customer data with static features
            transactions: Transaction data
            customer_id_col: Customer ID column name

        Returns:
            Predictions DataFrame with probability, score, and risk category
        """
        embeddings = self.embedder.extract_embeddings(transactions, customers)

        static_features = [
            col for col in self.feature_columns
            if not col.startswith("behav_emb_")
        ]

        features = customers[[customer_id_col] + static_features].merge(
            embeddings, on=customer_id_col
        )

        X = features[self.feature_columns]

        predictions = self.scorer.predict(X)
        predictions[customer_id_col] = features[customer_id_col].values

        predictions = predictions[[customer_id_col, "default_probability", "credit_score", "risk_category"]]

        return predictions

    def save(self, model_dir: str):
        """Save both models."""
        os.makedirs(model_dir, exist_ok=True)
        self.embedder.save(os.path.join(model_dir, "lstm_model.pt"))
        self.scorer.save(os.path.join(model_dir, "lightgbm_model.txt"))

        with open(os.path.join(model_dir, "feature_columns.pkl"), "wb") as f:
            pickle.dump(self.feature_columns, f)

        print(f"\n  ✓ Saved hybrid model to {model_dir}/")

    def load(self, model_dir: str):
        """Load both models."""
        self.embedder.load(os.path.join(model_dir, "lstm_model.pt"))
        self.scorer.load(os.path.join(model_dir, "lightgbm_model.txt"))

        with open(os.path.join(model_dir, "feature_columns.pkl"), "rb") as f:
            self.feature_columns = pickle.load(f)

        print(f"\n  ✓ Loaded hybrid model from {model_dir}/")

def main():
    """Demonstrate the hybrid model training and inference."""

    print("=" * 60)
    print("BNPL-RISK-ENGINE: Hybrid Model Demo")
    print("=" * 60)

    if not LIGHTGBM_AVAILABLE:
        print("ERROR: LightGBM not installed. Run: uv add lightgbm")
        return

    data_dir = "data"
    customers = pd.read_csv(os.path.join(data_dir, "customers.csv"))
    transactions = pd.read_csv(os.path.join(data_dir, "transactions.csv"))

    print(f"\nLoaded data:")
    print(f"  → Customers: {len(customers):,}")
    print(f"  → Transactions: {len(transactions):,}")

    processed_dir = os.path.join(data_dir, "processed")
    train_df = pd.read_csv(os.path.join(processed_dir, "train.csv"))
    test_df = pd.read_csv(os.path.join(processed_dir, "test.csv"))

    train_ids = set(train_df["customer_id"])
    test_ids = set(test_df["customer_id"])

    train_txns = transactions[transactions["customer_id"].isin(train_ids)]
    test_txns = transactions[transactions["customer_id"].isin(test_ids)]

    print(f"\nSplit data:")
    print(f"  → Train customers: {len(train_df):,}")
    print(f"  → Test customers: {len(test_df):,}")

    static_features = [
        col for col in train_df.columns
        if col not in ["customer_id", "default_flag", "employment_status"]
        and train_df[col].dtype in [np.float64, np.int64, np.float32, np.int32]
    ]

    print(f"  → Static features: {len(static_features)}")

    hybrid_model = HybridRiskModel(
        lstm_hidden=64,
        lstm_layers=2,
        lstm_epochs=15,
        lgbm_n_estimators=300,
        lgbm_max_depth=6
    )

    hybrid_model.fit(
        customers_train=train_df,
        transactions_train=train_txns,
        customers_val=test_df,
        transactions_val=test_txns,
        static_features=static_features,
        target_col="default_flag",
        customer_id_col="customer_id"
    )

    print("\n" + "=" * 60)
    print("PREDICTIONS ON TEST SET")
    print("=" * 60)

    predictions = hybrid_model.predict(
        customers=test_df,
        transactions=test_txns,
        customer_id_col="customer_id"
    )

    print("\nSample predictions:")
    print(predictions.head(10).to_string(index=False))

    print("\nCredit Score Distribution:")
    print(predictions["risk_category"].value_counts().to_string())

    from sklearn.metrics import roc_auc_score

    eval_df = predictions.merge(
        test_df[["customer_id", "default_flag"]],
        on="customer_id"
    )

    auc = roc_auc_score(eval_df["default_flag"], eval_df["default_probability"])

    print(f"\n  Test AUC: {auc:.4f}")

    model_dir = "models"
    hybrid_model.save(model_dir)

    return hybrid_model, predictions

if __name__ == "__main__":
    model, predictions = main()
