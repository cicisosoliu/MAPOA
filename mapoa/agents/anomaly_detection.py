"""
Spatiotemporal Anomaly Detection Agent (SADA)
==============================================
Maintains historical activity baselines and computes per-cell z-score
burst statistics to detect coordinated or anomalous posting bursts.

Paper §III-D:
  z_{l,t} = (c_{l,t} - μ_l) / σ_l
  with exponential smoothing for non-stationary drift.

Components:
  - Baseline Estimator – maintains historical means and variances
  - Burst Detector     – computes per-cell z-scores
  - Adaptive Updater   – exponential smoothing
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from mapoa.config import SADA_CONFIG
from mapoa.utils import ProvenanceLog, get_logger

logger = get_logger("SADA")


class SpatiotemporalAnomalyDetectionAgent:
    """
    Spatiotemporal Anomaly Detection Agent.

    Operates over (location × time_window) cells and detects burst events.
    """

    def __init__(self, config: Optional[Dict] = None, provenance_log: Optional[ProvenanceLog] = None):
        self.cfg = {**SADA_CONFIG, **(config or {})}
        self.provenance = provenance_log or ProvenanceLog()
        # Exponential moving baseline: {cell_key: (mu, sigma)}
        self._baselines: Dict[str, Tuple[float, float]] = {}
        logger.info("SpatiotemporalAnomalyDetectionAgent initialised (alpha=%.2f)",
                    self.cfg["exponential_alpha"])

    # ── Public interface ──────────────────────────────────────────────────────

    def run(self, saa_output: Dict[str, Any]) -> Dict[str, Any]:
        """
        Parameters
        ----------
        saa_output : dict  (output of SemanticAnalysisAgent.run)

        Returns
        -------
        dict with keys:
            'records'       – df with 'anomaly_score' and 'burst_zscore' columns
            'anomaly_scores'– np.ndarray  [0,1]
            'burst_zscores' – np.ndarray  (raw z-scores per record)
            'burst_cells'   – list of (cell_key, z_score) for flagged bursts
            'graph'         – nx.Graph with anomaly_score node attributes
            'stats'         – anomaly detection statistics
        """
        df = saa_output["records"].copy()
        graph = saa_output["graph"]
        logger.info("SADA START — %d records", len(df))

        # 1. Build (location, time_window) cells
        df = self._assign_cells(df)

        # 2. Count activity per cell
        cell_counts = df.groupby("cell_key").size().to_dict()

        # 3. Compute z-scores per record
        burst_zscores = self._compute_burst_zscores(df, cell_counts)
        df["burst_zscore"] = burst_zscores

        # 4. Adaptive baseline update
        self._update_baselines(cell_counts)

        # 5. Convert z-scores to [0,1] anomaly scores (sigmoid-ish)
        anomaly_scores = self._zscore_to_score(burst_zscores)
        df["anomaly_score"] = anomaly_scores

        # 6. Flag burst cells
        threshold = self.cfg["burst_zscore_threshold"]
        burst_cells = [
            (key, float(z))
            for key, z in zip(df["cell_key"].values, burst_zscores)
            if z > threshold
        ]

        # 7. Annotate graph nodes
        for _, row in df.iterrows():
            nid = row.get("entity_id", row.name)
            if graph.has_node(nid):
                graph.nodes[nid]["anomaly_score"] = row["anomaly_score"]

        stats = {
            "n_cells": int(df["cell_key"].nunique()),
            "n_burst_records": int((burst_zscores > threshold).sum()),
            "mean_anomaly_score": float(np.mean(anomaly_scores)),
            "max_burst_zscore": float(np.max(np.abs(burst_zscores))),
        }
        logger.info(
            "SADA END — cells=%d  burst_records=%d  max_z=%.2f",
            stats["n_cells"], stats["n_burst_records"], stats["max_burst_zscore"],
        )

        # Combine SAA + SADA outputs
        output = {**saa_output}
        output.update({
            "records": df,
            "anomaly_scores": anomaly_scores,
            "burst_zscores": burst_zscores,
            "burst_cells": burst_cells,
            "graph": graph,
            "sada_stats": stats,
        })
        return output

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _assign_cells(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create a (location × time_window) cell key for each record."""
        if "user_location" in df.columns:
            loc = df["user_location"].fillna("UNKNOWN").astype(str).str[:20]
        else:
            loc = pd.Series(["UNKNOWN"] * len(df), index=df.index)

        tw = df.get("time_window", pd.Series(0, index=df.index)).astype(str)
        df["cell_key"] = loc + "|" + tw
        return df

    def _compute_burst_zscores(
        self, df: pd.DataFrame, cell_counts: Dict[str, int]
    ) -> np.ndarray:
        """
        For each record, look up its cell count and normalise against the
        baseline (mu, sigma) for that cell.
        """
        alpha = self.cfg["exponential_alpha"]
        zscores = np.zeros(len(df))
        for i, (_, row) in enumerate(df.iterrows()):
            cell = row["cell_key"]
            count = float(cell_counts.get(cell, 1))
            if cell in self._baselines:
                mu, sigma = self._baselines[cell]
            else:
                # No prior → use simple global stats
                all_counts = list(cell_counts.values())
                mu = float(np.mean(all_counts))
                sigma = float(np.std(all_counts)) + 1e-9
            zscores[i] = (count - mu) / sigma
        return zscores

    def _update_baselines(self, cell_counts: Dict[str, int]):
        """Exponential smoothing update of per-cell baselines."""
        alpha = self.cfg["exponential_alpha"]
        for cell, count in cell_counts.items():
            if cell not in self._baselines:
                self._baselines[cell] = (float(count), 1.0)
            else:
                mu, sigma = self._baselines[cell]
                new_mu = alpha * count + (1 - alpha) * mu
                new_sigma = alpha * abs(count - new_mu) + (1 - alpha) * sigma + 1e-9
                self._baselines[cell] = (new_mu, new_sigma)

    @staticmethod
    def _zscore_to_score(zscores: np.ndarray) -> np.ndarray:
        """Map z-scores to [0,1] using a clamped normalisation."""
        abs_z = np.abs(zscores)
        return np.clip(abs_z / (abs_z.max() + 1e-9), 0.0, 1.0)
