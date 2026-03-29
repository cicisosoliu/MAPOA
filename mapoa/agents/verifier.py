"""
Verifier Agent (VA)
====================
Enforces a pre-decision validation layer over candidate alerts.
Prunes low-confidence candidates, propagates structured feedback
upstream, and forwards only verified alerts to analysts.

Paper §III-E:
  Comparator → Threshold Checker → Decision Engine → Feedback Notifier
  States: ACCEPT | REJECT | DEFER
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from mapoa.config import VA_CONFIG
from mapoa.utils import ProvenanceLog, get_logger

logger = get_logger("VA")


class VerifierAgent:
    """
    Verifier Agent.

    Decision Engine maps each candidate alert to one of:
      ACCEPT  – forwarded to analyst
      REJECT  – suppressed (false-alert prevention)
      DEFER   – returned for recollection / recalibration
    """

    def __init__(self, config: Optional[Dict] = None, provenance_log: Optional[ProvenanceLog] = None):
        self.cfg = {**VA_CONFIG, **(config or {})}
        self.provenance = provenance_log or ProvenanceLog()
        self._historical_prior: float = 0.5     # empirical prior updated online
        self._feedback_buffer: List[Dict] = []  # structured feedback for upstream agents
        logger.info(
            "VerifierAgent initialised (conf_thresh=%.2f, unc_thresh=%.2f)",
            self.cfg["confidence_threshold"],
            self.cfg["uncertainty_threshold"],
        )

    # ── Public interface ──────────────────────────────────────────────────────

    def run(self, rsa_output: Dict[str, Any]) -> Dict[str, Any]:
        """
        Parameters
        ----------
        rsa_output : dict  (output of RiskScoringAgent.run)

        Returns
        -------
        dict with keys:
            'records'           – df with 'verification_decision' column
            'accepted_alerts'   – pd.DataFrame  (a+)
            'rejected_alerts'   – pd.DataFrame  (a-)
            'deferred_alerts'   – pd.DataFrame
            'feedback'          – list of structured feedback dicts
            'stats'             – verification statistics
        """
        df = rsa_output["records"].copy()
        risk_scores = rsa_output["risk_scores"]
        uncertainties = rsa_output["uncertainties"]
        logger.info("VA START — %d candidate alerts", len(df))

        decisions = []
        for i in range(len(df)):
            rs = float(risk_scores[i])
            us = float(uncertainties[i])
            decision = self._decision_engine(rs, us, i)
            decisions.append(decision)

        df["verification_decision"] = decisions
        df["risk_score"] = risk_scores
        df["uncertainty"] = uncertainties

        accepted = df[df["verification_decision"] == self.cfg["accept_label"]].copy()
        rejected = df[df["verification_decision"] == self.cfg["reject_label"]].copy()
        deferred = df[df["verification_decision"] == self.cfg["defer_label"]].copy()

        # Update historical prior online
        if len(df) > 0:
            alpha = self.cfg["historical_prior_alpha"]
            self._historical_prior = (
                (1 - alpha) * self._historical_prior
                + alpha * (len(accepted) / len(df))
            )

        # Build feedback for upstream recalibration
        self._build_feedback(rejected, deferred)

        stats = {
            "n_candidates": len(df),
            "n_accepted": len(accepted),
            "n_rejected": len(rejected),
            "n_deferred": len(deferred),
            "accept_rate": len(accepted) / max(len(df), 1),
            "false_alert_suppression_rate": len(rejected) / max(len(df), 1),
            "historical_prior": self._historical_prior,
        }
        logger.info(
            "VA END — accept=%d  reject=%d  defer=%d",
            len(accepted), len(rejected), len(deferred),
        )

        output = {**rsa_output}
        output.update({
            "records": df,
            "accepted_alerts": accepted,
            "rejected_alerts": rejected,
            "deferred_alerts": deferred,
            "feedback": self._feedback_buffer,
            "va_stats": stats,
        })
        return output

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _decision_engine(self, risk_score: float, uncertainty: float, idx: int) -> str:
        """
        Map (risk_score, uncertainty) to ACCEPT | REJECT | DEFER.

        Logic mirrors the paper's three-component VA pipeline:
          1. Comparator: deviation from historical prior
          2. Threshold Checker: confidence + uncertainty bounds
          3. Decision Engine: final state assignment
        """
        conf_thresh = self.cfg["confidence_threshold"]
        unc_thresh = self.cfg["uncertainty_threshold"]

        # Comparator: deviation from historical prior
        deviation = abs(risk_score - self._historical_prior)

        # Insufficient evidential support  →  DEFER
        if uncertainty > unc_thresh and risk_score < conf_thresh:
            self.provenance.append("VA", str(idx), "DEFER",
                                   {"rs": round(risk_score, 3), "us": round(uncertainty, 3)})
            return self.cfg["defer_label"]

        # High risk + acceptable uncertainty  →  ACCEPT
        if risk_score >= conf_thresh and uncertainty <= unc_thresh:
            self.provenance.append("VA", str(idx), "ACCEPT",
                                   {"rs": round(risk_score, 3)})
            return self.cfg["accept_label"]

        # Low risk + consistent with prior  →  REJECT
        if risk_score < conf_thresh and deviation < 0.3:
            self.provenance.append("VA", str(idx), "REJECT",
                                   {"rs": round(risk_score, 3)})
            return self.cfg["reject_label"]

        # High uncertainty but high risk  →  DEFER for human review
        if uncertainty > unc_thresh and risk_score >= conf_thresh:
            return self.cfg["defer_label"]

        # Default: reject low-confidence
        return self.cfg["reject_label"]

    def _build_feedback(
        self, rejected: pd.DataFrame, deferred: pd.DataFrame
    ):
        """Create structured feedback signals for upstream recalibration."""
        self._feedback_buffer = []
        for _, row in rejected.iterrows():
            self._feedback_buffer.append({
                "type": "REJECTED",
                "record_id": row.get("provenance_id", row.name),
                "risk_score": row.get("risk_score", 0.0),
                "uncertainty": row.get("uncertainty", 0.0),
                "signal": "LOWER_RISK_THRESHOLD_CANDIDATE",
            })
        for _, row in deferred.iterrows():
            self._feedback_buffer.append({
                "type": "DEFERRED",
                "record_id": row.get("provenance_id", row.name),
                "risk_score": row.get("risk_score", 0.0),
                "uncertainty": row.get("uncertainty", 0.0),
                "signal": "RECOLLECT_OR_RECALIBRATE",
            })
