"""
Baseline 4: Risk-Only
======================
Applies the RSA without uncertainty modelling or agentic verification.

Paper §IV-C: "applies the RSA without uncertainty modeling or verification."
Paper §IV-E: Risk-only baseline: F1=71.0%, FAR=0.101.

This is the ablation of the Verifier Agent — raw risk scores are used
directly to make binary decisions without any confidence gating.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

from mapoa.config import EVAL_CONFIG, PFA_CONFIG
from mapoa.utils import clean_text, keyword_score, safe_zscore
from mapoa.config import SAA_CONFIG

THREAT_KEYWORDS = SAA_CONFIG["threat_keywords"]


class RiskOnlyBaseline:
    """
    Risk-Only Baseline (no uncertainty, no verification).

    Assembles a hand-crafted risk score from TF-IDF + keyword + engagement
    signals via logistic regression, then applies a fixed threshold with
    no uncertainty gating or Verifier Agent.
    """

    def __init__(self):
        self.tfidf = TfidfVectorizer(
            max_features=PFA_CONFIG["tfidf_max_features"],
            ngram_range=PFA_CONFIG["tfidf_ngram_range"],
            sublinear_tf=True, min_df=1,
        )
        self.clf = LogisticRegression(
            max_iter=1000, C=1.0, solver="lbfgs",
            class_weight="balanced", random_state=42,
        )
        self.scaler = MinMaxScaler()

    def fit_predict(
        self,
        df: pd.DataFrame,
        test_size: float = EVAL_CONFIG["test_size"],
        random_state: int = EVAL_CONFIG["random_state"],
    ) -> Tuple[np.ndarray, np.ndarray]:
        train_df, test_df = train_test_split(
            df, test_size=test_size, random_state=random_state, stratify=df["label"]
        )
        train_df = train_df.reset_index(drop=True)
        test_df  = test_df.reset_index(drop=True)

        X_train = self._features(train_df, fit=True)
        self.clf.fit(X_train, train_df["label"].values.astype(int))

        X_test = self._features(test_df, fit=False)
        # No uncertainty gating — raw scores used directly
        scores = self.clf.predict_proba(X_test)[:, 1]
        labels = test_df["label"].values.astype(int)
        return scores, labels

    # ── Internal ──────────────────────────────────────────────────────────────

    def _features(self, df: pd.DataFrame, fit: bool) -> np.ndarray:
        cleaned = df["text"].apply(clean_text)

        if fit:
            tfidf_dense = np.asarray(self.tfidf.fit_transform(cleaned).todense())
        else:
            tfidf_dense = np.asarray(self.tfidf.transform(cleaned).todense())

        # Hand-crafted risk signals
        kw = cleaned.apply(lambda t: keyword_score(t, THREAT_KEYWORDS)).values.reshape(-1, 1)
        txt_len = safe_zscore(cleaned.str.len().values.astype(float)).reshape(-1, 1)

        retweet = np.zeros((len(df), 1))
        favorite = np.zeros((len(df), 1))
        if "retweet_count" in df.columns:
            retweet = pd.to_numeric(df["retweet_count"], errors="coerce").fillna(0).values.reshape(-1, 1)
        if "favorite_count" in df.columns:
            favorite = pd.to_numeric(df["favorite_count"], errors="coerce").fillna(0).values.reshape(-1, 1)

        # Concatenate: [tfidf | kw | txt_len | retweet | favorite]
        X = np.hstack([tfidf_dense, kw, txt_len, retweet, favorite])
        if fit:
            X = self.scaler.fit_transform(X)
        else:
            X = self.scaler.transform(X)
        return X
