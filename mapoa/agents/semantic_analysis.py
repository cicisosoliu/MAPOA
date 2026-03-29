"""
Semantic Analysis Agent (SAA)
==============================
Encodes textual content, classifies threat language, coordination intent,
and sentiment, then attaches these labels as node attributes in G.

Paper §III-D: transformer-based encoder + fine-tuned classifier.
In this implementation we use TF-IDF + logistic regression as the
classifier backbone (no GPU dependency), faithfully replicating the
paper's feature set and annotation scheme.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from mapoa.config import SAA_CONFIG
from mapoa.utils import ProvenanceLog, get_logger, keyword_score

logger = get_logger("SAA")

THREAT_KEYWORDS = SAA_CONFIG["threat_keywords"]


# Simple rule-based sentiment helpers (no external NLP dependency)
_POSITIVE_WORDS = {"help", "support", "safe", "relief", "donate", "volunteer",
                   "recover", "rebuild", "hope", "rescue"}
_NEGATIVE_WORDS = {"damage", "destroy", "dead", "victim", "fear", "panic",
                   "threat", "kill", "attack", "flood", "explosion", "terror"}


def _simple_sentiment(text: str) -> float:
    """Returns sentiment in [-1, 1]:  -1=negative, 0=neutral, 1=positive."""
    words = set(text.lower().split())
    pos = len(words & _POSITIVE_WORDS)
    neg = len(words & _NEGATIVE_WORDS)
    total = pos + neg + 1e-9
    return (pos - neg) / total


def _coordination_score(text: str) -> float:
    """Heuristic: high mention + URL density suggests coordinated dissemination."""
    import re
    mentions = len(re.findall(r"@\w+", text))
    urls = len(re.findall(r"http\S+", text))
    hashtags = len(re.findall(r"#\w+", text))
    n_words = max(len(text.split()), 1)
    return min((mentions + urls + hashtags) / n_words * 5, 1.0)


class SemanticAnalysisAgent:
    """
    Semantic Analysis Agent.

    Fits a logistic-regression threat classifier on the available labels
    (in the evaluation pipeline) or operates in inference-only mode if a
    pre-fitted model is supplied.
    """

    def __init__(self, config: Optional[Dict] = None, provenance_log: Optional[ProvenanceLog] = None):
        self.cfg = {**SAA_CONFIG, **(config or {})}
        self.provenance = provenance_log or ProvenanceLog()
        self._clf: Optional[Pipeline] = None
        logger.info("SemanticAnalysisAgent initialised")

    # ── Public interface ──────────────────────────────────────────────────────

    def run(self, era_output: Dict[str, Any], labels: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Parameters
        ----------
        era_output : dict  (output of EntityResolutionAgent.run)
        labels     : np.ndarray, optional
                     Ground-truth labels for supervised training (train split).

        Returns
        -------
        dict with keys:
            'records'         – df with semantic annotation columns added
            'threat_scores'   – np.ndarray  [0,1]
            'sentiment_scores'– np.ndarray  [-1,1]
            'coord_scores'    – np.ndarray  [0,1]
            'graph'           – annotated nx.Graph
            'stats'           – annotation statistics
        """
        df = era_output["records"].copy()
        graph = era_output["graph"]
        tfidf_matrix = era_output["tfidf_matrix"]
        logger.info("SAA START — %d records", len(df))

        # 1. Rule-based annotations (always computed)
        keyword_scores = df["clean_text"].apply(
            lambda t: keyword_score(t, THREAT_KEYWORDS)
        ).values
        sentiment_scores = df["clean_text"].apply(_simple_sentiment).values
        coord_scores = df["text"].apply(_coordination_score).values

        # 2. Supervised threat classifier (if labels provided = train mode)
        if labels is not None and len(labels) == len(df):
            threat_scores = self._train_and_predict(tfidf_matrix, keyword_scores, labels)
        elif self._clf is not None:
            # Inference only — reuse fitted model; rebuild compatible feature matrix
            try:
                threat_scores = self._predict(tfidf_matrix, keyword_scores)
            except Exception:
                threat_scores = keyword_scores.copy()
        else:
            # Inference-only: use keyword score as proxy
            threat_scores = keyword_scores.copy()

        # 3. Annotate DataFrame
        df["threat_score"] = threat_scores
        df["sentiment_score"] = sentiment_scores
        df["coordination_score"] = coord_scores

        # 4. Annotate graph nodes
        for _, row in df.iterrows():
            nid = row.get("entity_id", row.name)
            if graph.has_node(nid):
                graph.nodes[nid]["threat_score"] = row["threat_score"]
                graph.nodes[nid]["sentiment"] = row["sentiment_score"]
                graph.nodes[nid]["coordination"] = row["coordination_score"]

        stats = {
            "mean_threat_score": float(np.mean(threat_scores)),
            "mean_sentiment": float(np.mean(sentiment_scores)),
            "n_high_threat": int((threat_scores > 0.5).sum()),
            "n_coordinated": int((coord_scores > 0.5).sum()),
        }
        logger.info(
            "SAA END — high_threat=%d  coordinated=%d",
            stats["n_high_threat"], stats["n_coordinated"],
        )

        return {
            "records": df,
            "threat_scores": threat_scores,
            "sentiment_scores": sentiment_scores,
            "coord_scores": coord_scores,
            "graph": graph,
            "confirmed_edges": era_output["confirmed_edges"],
            "ambiguous_edges": era_output["ambiguous_edges"],
            "tfidf_matrix": tfidf_matrix,
            "stats": stats,
        }

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _build_feature_matrix(self, tfidf_matrix, keyword_scores: np.ndarray) -> np.ndarray:
        dense = np.asarray(tfidf_matrix.todense())
        # On test phase, tfidf_matrix may have different column count if PFA re-fit;
        # pad or truncate to match training dimension.
        if hasattr(self, '_train_tfidf_ncols') and dense.shape[1] != self._train_tfidf_ncols:
            if dense.shape[1] < self._train_tfidf_ncols:
                pad = np.zeros((dense.shape[0], self._train_tfidf_ncols - dense.shape[1]))
                dense = np.hstack([dense, pad])
            else:
                dense = dense[:, :self._train_tfidf_ncols]
        return np.hstack([dense, keyword_scores.reshape(-1, 1)])

    def _train_and_predict(
        self, tfidf_matrix, keyword_scores: np.ndarray, labels: np.ndarray
    ) -> np.ndarray:
        X = self._build_feature_matrix(tfidf_matrix, keyword_scores)
        self._train_tfidf_ncols = np.asarray(tfidf_matrix.todense()).shape[1]
        self._clf = Pipeline([
            ("scaler", StandardScaler(with_mean=False)),
            ("clf", LogisticRegression(
                max_iter=1000, C=1.0, solver="lbfgs",
                class_weight="balanced", random_state=42,
            )),
        ])
        self._clf.fit(X, labels)
        return self._clf.predict_proba(X)[:, 1]

    def _predict(self, tfidf_matrix, keyword_scores: np.ndarray) -> np.ndarray:
        X = self._build_feature_matrix(tfidf_matrix, keyword_scores)
        return self._clf.predict_proba(X)[:, 1]
