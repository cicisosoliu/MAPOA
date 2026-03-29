"""
Baseline 3: Graph Baseline
============================
Entity resolution + anomaly detection without supervisor coordination
or uncertainty estimation.

Paper §IV-C: "performs entity resolution and anomaly detection but without
supervisor coordination or uncertainty estimation."

This baseline builds the identity graph and computes degree centrality
as the risk score, but skips the Verifier Agent and uncertainty modelling.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from mapoa.config import ERA_CONFIG, EVAL_CONFIG, PFA_CONFIG
from mapoa.utils import clean_text, keyword_score, safe_zscore
from mapoa.config import SAA_CONFIG

THREAT_KEYWORDS = SAA_CONFIG["threat_keywords"]


class GraphBaseline:
    """
    Non-Supervised Graph Baseline.

    Pipeline:
      TF-IDF → Entity Graph (cosine edge threshold) →
      Degree Centrality + Anomaly Z-score → Logistic Regression scorer
    No Verifier, no uncertainty, no supervisor coordination.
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
        self._fitted = False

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

        # Fit on train
        X_train_feat = self._build_features(train_df, fit=True)
        y_train = train_df["label"].values.astype(int)
        self.clf.fit(X_train_feat, y_train)
        self._fitted = True

        # Score test
        X_test_feat = self._build_features(test_df, fit=False)
        scores = self.clf.predict_proba(X_test_feat)[:, 1]
        labels = test_df["label"].values.astype(int)
        return scores, labels

    # ── Internal ──────────────────────────────────────────────────────────────

    def _build_features(self, df: pd.DataFrame, fit: bool) -> np.ndarray:
        cleaned = df["text"].apply(clean_text)

        # TF-IDF
        if fit:
            tfidf_mat = self.tfidf.fit_transform(cleaned)
        else:
            tfidf_mat = self.tfidf.transform(cleaned)

        tfidf_dense = np.asarray(tfidf_mat.todense())

        # Graph centrality
        centrality = self._graph_centrality(tfidf_dense)

        # Anomaly z-score (text length proxy)
        text_lengths = cleaned.str.len().values.astype(float)
        z_scores = np.abs(safe_zscore(text_lengths))

        # Keyword scores
        kw_scores = cleaned.apply(lambda t: keyword_score(t, THREAT_KEYWORDS)).values

        # Feature matrix: [centrality, z_score, kw_score]
        X = np.column_stack([centrality, z_scores, kw_scores])
        if fit:
            X = self.scaler.fit_transform(X)
        else:
            X = self.scaler.transform(X)
        return X

    @staticmethod
    def _graph_centrality(tfidf_dense: np.ndarray) -> np.ndarray:
        """Build cosine-similarity graph and return degree centrality per record."""
        tau = ERA_CONFIG["edge_threshold"]
        n = tfidf_dense.shape[0]

        # For large n, sample to avoid O(n^2) cost
        if n > 200:
            sim = cosine_similarity(tfidf_dense[:200])
            centrality_200 = np.array(
                list(nx.degree_centrality(
                    nx.from_numpy_array((sim > tau).astype(float) - np.eye(200))
                ).values())
            )
            # Pad with mean for remaining records
            return np.concatenate([
                centrality_200,
                np.full(n - 200, centrality_200.mean())
            ])

        sim = cosine_similarity(tfidf_dense)
        adj = (sim > tau).astype(float)
        np.fill_diagonal(adj, 0)
        G = nx.from_numpy_array(adj)
        cent_dict = nx.degree_centrality(G)
        return np.array([cent_dict[i] for i in range(n)])
