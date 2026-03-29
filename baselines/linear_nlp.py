"""
Baseline 2: Linear NLP Pipeline
=================================
TF-IDF features with logistic regression.
Paper §IV-C: "applies TF-IDF features with logistic regression without
graph construction or agent coordination."

No entity graph, no anomaly detection, no uncertainty estimation.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from mapoa.config import EVAL_CONFIG, PFA_CONFIG
from mapoa.utils import clean_text


class LinearNLPBaseline:
    """
    Linear NLP Baseline: TF-IDF + Logistic Regression.

    Replicates the classic bag-of-words approach for fake-news / threat
    detection without any multi-agent coordination.
    """

    def __init__(self):
        self._pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=PFA_CONFIG["tfidf_max_features"],
                ngram_range=PFA_CONFIG["tfidf_ngram_range"],
                sublinear_tf=True,
                min_df=1,
            )),
            ("clf", LogisticRegression(
                max_iter=1000, C=1.0, solver="lbfgs",
                class_weight="balanced", random_state=42,
            )),
        ])

    def fit_predict(
        self,
        df: pd.DataFrame,
        test_size: float = EVAL_CONFIG["test_size"],
        random_state: int = EVAL_CONFIG["random_state"],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit on training split, score test split.

        Returns
        -------
        scores : np.ndarray   predicted probabilities ∈ [0,1]
        labels : np.ndarray   ground-truth binary labels
        """
        train_df, test_df = train_test_split(
            df, test_size=test_size, random_state=random_state, stratify=df["label"]
        )
        train_df = train_df.reset_index(drop=True)
        test_df  = test_df.reset_index(drop=True)

        X_train = train_df["text"].apply(clean_text)
        X_test  = test_df["text"].apply(clean_text)
        y_train = train_df["label"].values.astype(int)

        self._pipeline.fit(X_train, y_train)
        scores = self._pipeline.predict_proba(X_test)[:, 1]
        labels = test_df["label"].values.astype(int)
        return scores, labels

    def predict_proba(self, texts) -> np.ndarray:
        cleaned = [clean_text(t) for t in texts]
        return self._pipeline.predict_proba(cleaned)[:, 1]
