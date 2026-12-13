"""Matching model training and inference using histogram gradient boosting."""
import time
import pickle
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

from src.features.feature_schema import get_feature_column_names


class EntityMatchingModelTrainer:
    """
    Trains, validates, and serializes Gradient Boosted Decision Tree models
    for pairwise entity resolution.
    """
    def __init__(
        self,
        learning_rate: float = 0.08,
        max_iter: int = 200,
        max_leaf_nodes: int = 31,
        min_samples_leaf: int = 50,
        class_weight: Optional[Dict[int, float]] = None,
        random_state: int = 42
    ):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.class_weight = class_weight
        self.random_state = random_state
        self.feature_names = get_feature_column_names()
        
        self.model = HistGradientBoostingClassifier(
            learning_rate=learning_rate,
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            class_weight=class_weight,
            early_stopping=True,
            n_iter_no_change=15,
            validation_fraction=0.10,
            random_state=random_state
        )

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """Fit the GBDT classifier and record diagnostics."""
        start_time = time.time()
        self.model.fit(X_train, y_train)
        train_time = time.time() - start_time

        train_preds = self.model.predict_proba(X_train)[:, 1]
        train_auc = roc_auc_score(y_train, train_preds)
        train_ap = average_precision_score(y_train, train_preds)

        val_auc = 0.0
        val_ap = 0.0
        if X_val is not None and y_val is not None:
            val_preds = self.model.predict_proba(X_val)[:, 1]
            val_auc = roc_auc_score(y_val, val_preds)
            val_ap = average_precision_score(y_val, val_preds)

        return {
            "train_time_seconds": round(train_time, 2),
            "n_iter_completed": self.model.n_iter_,
            "train_roc_auc": round(train_auc, 5),
            "train_pr_auc": round(train_ap, 5),
            "val_roc_auc": round(val_auc, 5),
            "val_pr_auc": round(val_ap, 5)
        }

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict match probabilities."""
        return self.model.predict_proba(X)[:, 1]

    def save(self, filepath: Path) -> None:
        """Save trained model to disk."""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump(self.model, f)

    @classmethod
    def load(cls, filepath: Path) -> "EntityMatchingModelTrainer":
        """Load trained model from disk."""
        with open(filepath, "rb") as f:
            model = pickle.load(f)
        trainer = cls()
        trainer.model = model
        return trainer
