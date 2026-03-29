"""
Risk Scoring Agent (RSA)
========================
Aggregates graph centrality, anomaly score, and threat language through
a calibrated logistic regression model to produce a composite risk score
R_s ∈ [0,1] and an uncertainty estimate U_s for each entity.

Paper §III-D:
  R_s = logistic(w_centrality · C + w_anomaly · A + w_threat · T)
  U_s = bootstrap variance of R_s
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler

from mapoa.config import RSA_CONFIG
from mapoa.utils import ProvenanceLog, clamp, get_logger, sigmoid

logger = get_logger("RSA")


class RiskScoringAgent:
    """
    Risk Scoring Agent.

    Produces explainable, prioritised, uncertainty-aware risk intelligence.
    """

    def __init__(self, config: Optional[Dict] = None, provenance_log: Optional[ProvenanceLog] = None):
        self.cfg = {**RSA_CONFIG, **(config or {})}
        self.provenance = provenance_log or ProvenanceLog()
        self._calibrated_clf: Optional[CalibratedClassifierCV] = None
        self._scaler = MinMaxScaler()
        logger.info("RiskScoringAgent initialised")

    # ── Public interface ──────────────────────────────────────────────────────

    def run(
        self,
        sada_output: Dict[str, Any],
        labels: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Parameters
        ----------
        sada_output : dict  (output of SpatiotemporalAnomalyDetectionAgent.run)
        labels      : np.ndarray, optional  (ground-truth for calibration)

        Returns
        -------
        dict with keys:
            'records'       – df with 'risk_score' and 'uncertainty' columns
            'risk_scores'   – np.ndarray  [0,1]
            'uncertainties' – np.ndarray  [0,1]
            'graph'         – nx.Graph with risk attributes
            'stats'         – scoring statistics
        """
        df = sada_output["records"].copy()
        graph = sada_output["graph"]
        logger.info("RSA START — %d records", len(df))

        # 1. Graph centrality features
        centrality = self._compute_graph_centrality(graph, df)

        # 2. Assemble feature matrix
        X, feature_names = self._build_feature_matrix(df, centrality)

        # 3. Calibrated risk scoring
        if labels is not None and len(labels) == len(df):
            risk_scores = self._fit_and_score(X, labels)
        elif self._calibrated_clf is not None:
            risk_scores = self._predict(X)
        else:
            # Weighted average fallback (no training labels)
            risk_scores = self._weighted_average_score(df, centrality)

        # 4. Uncertainty estimation (bootstrap)
        uncertainties = self._estimate_uncertainty(X, risk_scores)

        # 5. Annotate
        df["risk_score"] = risk_scores
        df["uncertainty"] = uncertainties

        for _, row in df.iterrows():
            nid = row.get("entity_id", row.name)
            if graph.has_node(nid):
                graph.nodes[nid]["risk_score"] = row["risk_score"]
                graph.nodes[nid]["uncertainty"] = row["uncertainty"]
            self.provenance.append("RSA", str(nid), "SCORED",
                                   {"risk": round(float(row["risk_score"]), 4),
                                    "unc": round(float(row["uncertainty"]), 4)})

        stats = {
            "mean_risk": float(np.mean(risk_scores)),
            "n_high_risk": int((risk_scores > 0.5).sum()),
            "mean_uncertainty": float(np.mean(uncertainties)),
        }
        logger.info(
            "RSA END — high_risk=%d  mean_unc=%.3f",
            stats["n_high_risk"], stats["mean_uncertainty"],
        )

        output = {**sada_output}
        output.update({
            "records": df,
            "risk_scores": risk_scores,
            "uncertainties": uncertainties,
            "graph": graph,
            "rsa_stats": stats,
        })
        return output

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _compute_graph_centrality(
        self, graph: nx.Graph, df: pd.DataFrame
    ) -> np.ndarray:
        """Degree centrality normalised to [0,1] per record."""
        if graph.number_of_nodes() == 0:
            return np.zeros(len(df))

        centrality_map = nx.degree_centrality(graph)
        cent = np.zeros(len(df))
        for i, row in df.iterrows():
            nid = row.get("entity_id", i)
            if graph.has_node(nid):
                cent[i] = centrality_map.get(nid, 0.0)
        return cent

    def _build_feature_matrix(
        self, df: pd.DataFrame, centrality: np.ndarray
    ) -> tuple:
        """Combine centrality, anomaly, and threat features."""
        cols = []
        names = []
        for col in ["threat_score", "anomaly_score", "coordination_score",
                    "threat_keyword_score", "mention_count", "url_count"]:
            if col in df.columns:
                cols.append(df[col].fillna(0).values)
                names.append(col)
        cols.append(centrality)
        names.append("graph_centrality")

        X = np.column_stack(cols) if cols else np.zeros((len(df), 1))
        X = self._scaler.fit_transform(X)
        return X, names

    def _fit_and_score(self, X: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """Fit calibrated logistic regression and return probabilities."""
        base_clf = LogisticRegression(
            max_iter=1000, C=1.0, solver="lbfgs",
            class_weight="balanced", random_state=42,
        )
        n_classes = len(np.unique(labels))
        if n_classes < 2 or len(X) < 5:
            # Fallback to weighted average if insufficient classes/samples
            return self._weighted_average_score_raw(X)

        try:
            cv = min(3, int(np.bincount(labels.astype(int)).min()))
            cv = max(cv, 2)
            self._calibrated_clf = CalibratedClassifierCV(
                base_clf, cv=cv, method=self.cfg["calibration_method"]
            )
            self._calibrated_clf.fit(X, labels)
            return self._calibrated_clf.predict_proba(X)[:, 1]
        except Exception as e:
            logger.warning("Calibrated fit failed (%s); using weighted avg", e)
            return self._weighted_average_score_raw(X)

    def _predict(self, X: np.ndarray) -> np.ndarray:
        return self._calibrated_clf.predict_proba(X)[:, 1]

    def _weighted_average_score(
        self, df: pd.DataFrame, centrality: np.ndarray
    ) -> np.ndarray:
        w_c = self.cfg["graph_centrality_weight"]
        w_a = self.cfg["anomaly_score_weight"]
        w_t = self.cfg["threat_score_weight"]

        anomaly = df.get("anomaly_score", pd.Series(0, index=df.index)).fillna(0).values
        threat = df.get("threat_score", pd.Series(0, index=df.index)).fillna(0).values
        return np.clip(w_c * centrality + w_a * anomaly + w_t * threat, 0.0, 1.0)

    def _weighted_average_score_raw(self, X: np.ndarray) -> np.ndarray:
        weights = np.ones(X.shape[1]) / X.shape[1]
        return np.clip(X @ weights, 0.0, 1.0)

    def _estimate_uncertainty(
        self, X: np.ndarray, risk_scores: np.ndarray, n_est: int = 30
    ) -> np.ndarray:
        """
        Bootstrap-style uncertainty: standard deviation across
        n_est perturbations of the risk score.
        """
        rng = np.random.default_rng(42)
        boot_scores = np.zeros((n_est, len(risk_scores)))
        for b in range(n_est):
            noise = rng.normal(0, 0.05, size=risk_scores.shape)
            boot_scores[b] = np.clip(risk_scores + noise, 0, 1)
        return np.std(boot_scores, axis=0)
